import asyncio
import argparse
import random
import time
import json
import logging
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fal_client
import pandas as pd
from PIL import Image, ImageOps, ImageFile
from pillow_heif import register_heif_opener
ImageFile.LOAD_TRUNCATED_IMAGES = True


# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

register_heif_opener()

_RESAMPLE = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


# Simple persistent cache for uploaded image URLs to avoid re-uploading
_UPLOAD_CACHE_PATH = "upload_cache.json"
_uploaded_url_cache: Dict[str, str] = {}
_upload_cache_lock = asyncio.Lock()

def _load_upload_cache() -> None:
    global _uploaded_url_cache
    try:
        with open(_UPLOAD_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                # keys: file paths (possibly relative or absolute), values: URLs
                _uploaded_url_cache.update({str(k): str(v) for k, v in data.items()})
                logger.info("Loaded %d cached upload URLs", len(_uploaded_url_cache))
    except FileNotFoundError:
        pass
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Failed to load upload cache: %s", exc)

async def _persist_upload_cache() -> None:
    # Persist atomically to reduce chance of corruption on crashes
    tmp_path = _UPLOAD_CACHE_PATH + ".tmp"
    try:
        async with _upload_cache_lock:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(_uploaded_url_cache, f, ensure_ascii=False, indent=2)
            Path(tmp_path).replace(_UPLOAD_CACHE_PATH)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Failed to persist upload cache: %s", exc)


async def _with_retries(coro_factory, retries: int = 3, base_delay: float = 0.5, max_delay: float = 6.0):
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:  # pylint: disable=broad-except
            last_exc = exc
            if attempt == retries:
                break
            backoff = min(max_delay, base_delay * (2 ** attempt))
            # Add jitter to reduce thundering herd
            sleep_s = backoff * (0.5 + random.random())
            await asyncio.sleep(sleep_s)
    raise last_exc  # type: ignore[misc]


def prepare_image_for_upload(original_path: str, max_side: int = 1536) -> Tuple[Image.Image, str]:
    """Load an image, normalize orientation, downscale, and determine format."""

    with Image.open(original_path) as img:
        img = ImageOps.exif_transpose(img)
        img.load()

        width, height = img.size
        longest_side = max(width, height)
        alpha_present = "A" in img.getbands() or (img.mode == "P" and "transparency" in img.info)

        if longest_side > max_side:
            scale = max_side / float(longest_side)
            new_size = (max(int(width * scale), 1), max(int(height * scale), 1))
            processed = img.resize(new_size, _RESAMPLE)
            logger.debug(
                "Downscaled %s (%sx%s) -> %sx%s",
                original_path,
                width,
                height,
                processed.size[0],
                processed.size[1],
            )
        else:
            processed = img.copy()

        # Normalize transparency
        if alpha_present:
            img_rgba = processed.convert("RGBA")
            bg = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
            processed = Image.alpha_composite(bg, img_rgba).convert("RGB")
        elif processed.mode != "RGB":
            processed = processed.convert("RGB")

        format_hint = (Path(original_path).suffix or ".jpg").lstrip(".").lower()
        if not format_hint:
            format_hint = "jpeg"
        if format_hint == "jpg":
            format_hint = "jpeg"

        return processed, format_hint


def load_half_manifest(manifest_dir: str) -> pd.DataFrame:
    """Read the first manifest parquet file in the directory."""

    manifest_path = Path(manifest_dir)
    manifest_files = sorted(manifest_path.glob("manifest-*.parquet"))
    if not manifest_files:
        raise FileNotFoundError(f"No manifest files found in {manifest_dir}")

    first_manifest = manifest_files[0]
    df = pd.read_parquet(first_manifest, columns=["id", "image_path"])  # type: ignore[arg-type]
    logger.info("Loaded %s with %d rows", first_manifest.name, len(df))
    return df


def group_images_by_id(df: pd.DataFrame) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for _, row in df.iterrows():
        groups[row["id"]].append(row["image_path"])

    logger.info(
        "Prepared %d ID groups from %d images", len(groups), len(df)
    )
    return groups


def generate_ordered_pairs(groups: Dict[str, List[str]]) -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    for id_value, images in groups.items():
        if len(images) < 2:
            continue
        for first_image, second_image in combinations(images, 2):
            pairs.append((id_value, first_image, second_image))

    logger.info("Generated %d ordered pairs across %d IDs", len(pairs), len(groups))
    return pairs


def extract_caption(payload: Any) -> str:
    """Best-effort extraction of a text caption from varied model responses."""

    if payload is None:
        return ""

    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, dict):
        for key in ("caption", "text", "output_text", "response", "result"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if value:
                extracted = extract_caption(value)
                if extracted:
                    return extracted

        for key in ("output", "message", "content", "data"):
            if key in payload:
                extracted = extract_caption(payload[key])
                if extracted:
                    return extracted

        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                extracted = extract_caption(choice)
                if extracted:
                    return extracted

    if isinstance(payload, (list, tuple)):
        for item in payload:
            extracted = extract_caption(item)
            if extracted:
                return extracted

    return str(payload).strip()


def simplify_caption(text: str) -> str:
    """Trim boilerplate and return only the instruction portion."""

    if not text:
        return text

    cleaned = text.strip()

    intro_markers = [
        "edit instruction:",
        "the edit instruction is:",
        "here is the detailed edit instruction:",
        "edit:",
        "to transform the first image into the second, follow these steps:",
        "to transform the first image into the second, follow these actionable edits:",
        "to transform the first image into the second,"
    ]

    lowered_casefold = cleaned.casefold()
    for marker in intro_markers:
        idx = lowered_casefold.find(marker)
        # Only trim if the marker appears at the very start to avoid cutting inside words like "Credit:"
        if idx == 0:
            start = idx + len(marker)
            cleaned = cleaned[start:]
            break

    cleaned = cleaned.strip()

    lead_ins = [
        "the edit instruction is",
        "here is the detailed edit instruction",
        "here is the edit instruction",
        "the edit instruction",
        "here is what you should do",
        "of course.",
        "sure.",
        "of course",
        "sure",
        "to transform the first image into the second, follow these steps",
        "to transform the first image into the second",
    ]

    lowered_casefold = cleaned.casefold()
    for lead in lead_ins:
        if lowered_casefold.startswith(lead):
            cleaned = cleaned[len(lead) :].strip()
            break

    cleaned = cleaned.lstrip(':').strip()

    sample_snippets = [
        "Replace the overcast city backdrop with a twilight rooftop skyline full of neon signage, relax the subject's shoulders, tilt his chin slightly up, switch the navy suit for a charcoal tuxedo with a satin lapel, and warm the lighting so it casts a soft orange highlight along the left side of his face.",
        "Change her expression from focused to a wide, genuine smile, rotate her torso three-quarters to the right while lifting the left hand to rest on her hip, swap the casual denim jacket for a crimson silk blouse with subtle gold embroidery, straighten the hair into a sleek side-parted style, and blur the background into a pastel gradient of lavender and teal studio lights.",
        "Convert the moody bar interior into a sunlit beach boardwalk with palm shadows, adjust the pose so the subject leans on the railing with the right arm extended, recolor the hair from chestnut brown to sun-bleached blonde with windswept texture, replace the dark sweater with a white linen shirt rolled to the elbows, add aviator sunglasses tucked into the neckline, and brighten the scene with golden hour highlights across the shoulders and face.",
    ]

    for snippet in sample_snippets:
        cleaned = cleaned.replace(snippet, "").strip()

    paragraph_splits = ["\n\n", "\r\n\r\n"]
    for splitter in paragraph_splits:
        if splitter in cleaned:
            cleaned = cleaned.split(splitter, 1)[0].strip()
            break

    cleaned = cleaned.strip()
    # If simplification made the caption suspiciously short, fall back to original text
    if len(cleaned) < 10:
        return text.strip()
    return cleaned


async def caption_pair(
    id_value: str,
    first_path: str,
    second_path: str,
    base_image_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload a pair of images and request a caption describing the edit."""

    try:
        resolved_paths = []
        for path in (first_path, second_path):
            if base_image_dir is not None:
                p = Path(path)
                if not p.is_absolute():
                    path = str(Path(base_image_dir) / p)
            resolved_paths.append(path)

        uploads: List[str] = []
        for resolved in resolved_paths:
            # Cache lookup
            cached = _uploaded_url_cache.get(resolved)
            if cached:
                uploads.append(cached)
                continue

            prepared: Optional[Image.Image] = None
            try:
                prepared, fmt = prepare_image_for_upload(resolved)
                async def _do_upload():
                    # Force upload as JPEG to avoid HEIC/other unsupported encodings downstream
                    return await fal_client.upload_image_async(prepared, format="jpeg")

                url = await _with_retries(_do_upload)
                uploads.append(url)

                # Update cache and persist occasionally
                async with _upload_cache_lock:
                    _uploaded_url_cache[resolved] = url
                # Lazy periodic persist
                if time.time() - getattr(caption_pair, "_last_cache_persist", 0.0) > 60.0:
                    await _persist_upload_cache()
                    caption_pair._last_cache_persist = time.time()  # type: ignore[attr-defined]
            finally:
                if prepared is not None:
                    prepared.close()

        if len(uploads) != 2:
            raise RuntimeError("Failed to upload both images")

        async def _do_submit():
            return await fal_client.submit_async(
                "fal-ai/any-llm/vision",
                arguments={
                    "system_prompt": "You are a photo editing expert comparing two images of the same subject.",
                    "prompt": (
                        "You are a photo editing expert. Below are two images provided in order: the first is the source image, "
                        "and the second is the target image. Create a clear and very detailed edit instruction that transforms the first "
                        "image into the second. Focus only on actionable edits like pose, expression, clothing, background, lighting, "
                        "hair, makeup, accessories etc. and omit any introductory phrases, bullet points, or standalone descriptions of each "
                        "image. Respond with a single paragraph of detailed, imperative sentences, and avoid phrases like 'To transform "
                        "the first image...' or 'Follow these steps'. Use the following examples only as style references—do not repeat them "
                        "verbatim and do not mention that they are examples:\n"
                        "Example: Replace the overcast city backdrop with a twilight rooftop skyline full of neon signage, relax the "
                        "subject's shoulders, tilt his chin slightly up, switch the navy suit for a charcoal tuxedo with a satin lapel, "
                        "and warm the lighting so it casts a soft orange highlight along the left side of his face.\n"
                        "Example: Change her expression from focused to a wide, genuine smile, rotate her torso three-quarters to the right "
                        "while lifting the left hand to rest on her hip, swap the casual denim jacket for a crimson silk blouse with subtle "
                        "gold embroidery, straighten the hair into a sleek side-parted style, and blur the background into a pastel gradient "
                        "of lavender and teal studio lights.\n"
                        "Example: Convert the moody bar interior into a sunlit beach boardwalk with palm shadows, adjust the pose so the "
                        "subject leans on the railing with the right arm extended, recolor the hair from chestnut brown to sun-bleached "
                        "blonde with windswept texture, replace the dark sweater with a white linen shirt rolled to the elbows, add aviator "
                        "sunglasses tucked into the neckline, and brighten the scene with golden hour highlights across the shoulders and face.\n"
                    ),
                    "priority": "latency",
                    "model": "google/gemini-2.5-flash",
                    "reasoning_effort": "low",
                    "image_urls": uploads,
                },
            )

        handler = await _with_retries(_do_submit)

        async def _do_get():
            return await handler.get()

        result = await _with_retries(_do_get)

        return {
            "id": id_value,
            "status": "success",
            "first_image": first_path,
            "second_image": second_path,
            "upload_urls": uploads,
            "result": result,
        }

    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Error processing pair for ID %s: %s", id_value, exc)
        return {
            "id": id_value,
            "status": "error",
            "error": str(exc),
            "first_image": first_path,
            "second_image": second_path,
        }

async def process_pairs(
    manifest_dir: str,
    base_image_dir: Optional[str] = None,
    max_concurrent: int = 10,
    limit_ids: Optional[int] = None,
    skip_pairs: Optional[set] = None,
) -> List[Dict[str, Any]]:
    df = load_half_manifest(manifest_dir)
    if df.empty:
        logger.warning("No data available for processing")
        return []

    groups = group_images_by_id(df)

    if limit_ids is not None and limit_ids > 0:
        limited_keys = list(groups.keys())[:limit_ids]
        groups = {key: groups[key] for key in limited_keys}
        logger.info("Limiting processing to first %d IDs", len(groups))

    pairs = generate_ordered_pairs(groups)
    if not pairs:
        logger.warning("No valid image pairs found")
        return []

    # Use a queue + worker model for better backpressure handling at scale
    queue: asyncio.Queue[Tuple[str, str, str]] = asyncio.Queue()

    # Optionally filter already-done pairs
    if skip_pairs:
        original_count = len(pairs)
        pairs = [p for p in pairs if p not in skip_pairs]
        logger.info("Skipping %d existing pairs; %d remaining", original_count - len(pairs), len(pairs))

    for pair in pairs:
        queue.put_nowait(pair)

    results: List[Dict[str, Any]] = []
    results_lock = asyncio.Lock()

    async def worker(worker_idx: int) -> None:
        while True:
            try:
                pair = await queue.get()
            except asyncio.CancelledError:
                break
            try:
                res = await caption_pair(*pair, base_image_dir=base_image_dir)
                async with results_lock:
                    results.append(res)
            except Exception as exc:  # pylint: disable=broad-except
                logger.error("Worker %d failed on %s: %s", worker_idx, pair, exc)
                async with results_lock:
                    results.append({
                        "id": pair[0],
                        "status": "exception",
                        "error": str(exc),
                        "first_image": pair[1],
                        "second_image": pair[2],
                    })
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker(i)) for i in range(max(1, max_concurrent))]
    await queue.join()
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

    return results


def save_captions_to_json(
    results: List[Dict[str, Any]],
    output_path: str,
    existing_data: Optional[Dict[str, List[Dict[str, str]]]] = None,
) -> None:
    """Save captioning results grouped by ID as source-target-caption; merge if existing_data provided."""
    
    # Build new grouped results
    new_grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for result in results:
        if result.get("status") != "success":
            continue
        id_value = result["id"]
        caption = simplify_caption(extract_caption(result.get("result")))
        pair_data = {
            "source": result["first_image"],
            "target": result["second_image"],
            "caption": caption or "",
        }
        new_grouped[id_value].append(pair_data)

    # Merge with existing if provided
    if existing_data is not None:
        merged: Dict[str, List[Dict[str, str]]] = {}
        # start with existing
        for k, v in existing_data.items():
            merged[k] = list(v)
        # add new, dedupe by (source,target)
        for id_value, pairs in new_grouped.items():
            existing_list = merged.setdefault(id_value, [])
            seen = {(p.get("source"), p.get("target")) for p in existing_list}
            for p in pairs:
                key = (p.get("source"), p.get("target"))
                if key not in seen:
                    existing_list.append(p)
                    seen.add(key)
        output_data = merged
    else:
        output_data = dict(new_grouped)

    # Ensure parent directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    logger.info("Saved captioning results to %s", output_path)
    logger.info("Total IDs with captions: %d", len(output_data))
    
    total_pairs = sum(len(pairs) for pairs in output_data.values())
    print(f"\n=== Captioning Results Saved ===")
    print(f"Output file: {output_path}")
    print(f"Total IDs: {len(output_data)}")
    print(f"Total pairs: {total_pairs}")


async def main() -> List[Dict[str, Any]]:
    parser = argparse.ArgumentParser(description="Batch caption paired images via FAL")
    parser.add_argument("--manifest-dir", type=str, default="half_manifest", help="Directory containing manifest-*.parquet")
    parser.add_argument("--base-image-dir", type=str, default="/storage/dataset_output/id", help="Base directory for image paths")
    parser.add_argument("--max-concurrent", type=int, default=64, help="Max concurrent workers")
    parser.add_argument("--limit-ids", type=int, default=0, help="Limit to first N IDs (0 = no limit)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path (default: <manifest-dir>/captioning_results.json)")
    parser.add_argument("--resume", action="store_true", help="Resume: read existing JSON and skip already captioned pairs")
    parser.add_argument("--max-side", type=int, default=1536, help="Max image side length for upload")
    args = parser.parse_args()

    # Load cache once at startup
    _load_upload_cache()

    # Override global max side for preprocessing if provided
    # We pass via closure by rebinding the function if different
    if args.max_side != 1536:
        original_prepare = prepare_image_for_upload
        def _prepare_with_size(path: str, max_side: int = args.max_side):
            return original_prepare(path, max_side=max_side)
        globals()["prepare_image_for_upload"] = _prepare_with_size  # type: ignore[assignment]

    # Resolve output path relative to manifest dir when not absolute or not provided
    manifest_dir_path = Path(args.manifest_dir)
    manifest_dir_path.mkdir(parents=True, exist_ok=True)
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = manifest_dir_path / output_path
    else:
        output_path = manifest_dir_path / "captioning_results.json"

    # Build skip set from existing results when resume is enabled
    skip_pairs: Optional[set] = None
    existing_data: Optional[Dict[str, List[Dict[str, str]]]] = None
    if args.resume and output_path.exists():
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            skip_pairs = set()
            for id_value, pairs in existing_data.items():
                for p in pairs:
                    skip_pairs.add((id_value, p.get('source'), p.get('target')))
            logger.info("Resume enabled: %d existing pairs will be skipped", len(skip_pairs))
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Failed to load existing output for resume: %s", exc)

    results = await process_pairs(
        manifest_dir=args.manifest_dir,
        base_image_dir=args.base_image_dir,
        max_concurrent=args.max_concurrent,
        limit_ids=(args.limit_ids if args.limit_ids and args.limit_ids > 0 else None),
        skip_pairs=skip_pairs,
    )

    successes = [r for r in results if r.get("status") == "success"]
    failures = [r for r in results if r.get("status") != "success"]

    logger.info("Pair captioning complete: %d successes, %d failures", len(successes), len(failures))

    print("\n=== Pair Captioning Results ===")
    print(f"Total pairs processed: {len(results)}")
    print(f"Successful: {len(successes)}")
    print(f"Failed: {len(failures)}")

    # Skip verbose per-pair printing to reduce console noise on large runs

    if failures:
        print("\nFailed pairs:")
        for failure in failures[:5]:
            print(
                f"ID: {failure['id']} | First: {failure.get('first_image')} | "
                f"Second: {failure.get('second_image')} | Error: {failure.get('error')}"
            )

    # Save results to JSON file
    save_captions_to_json(results, str(output_path), existing_data=existing_data)

    return results

if __name__ == "__main__":
    asyncio.run(main())
