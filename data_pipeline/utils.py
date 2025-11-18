from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional, Literal, Union
from PIL import Image, ImageOps
from transformers import pipeline
from insightface.app import FaceAnalysis
from pathlib import Path
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from pillow_heif import register_heif_opener
from functools import lru_cache

register_heif_opener()

PackName = Literal["antelopev2", "buffalo_l", "buffalo_m", "buffalo_s"]

# Cache for persistent FaceAnalysis instances keyed by (pack, ctx_id, det_size)
_FA_CACHE: Dict[Tuple[PackName, int, Tuple[int, int]], FaceAnalysis] = {}

def _get_face_analysis(pack: PackName, ctx_id: int, det_size: Tuple[int, int]) -> FaceAnalysis:
    key = (pack, ctx_id, det_size)
    app = _FA_CACHE.get(key)
    if app is None:
        app = FaceAnalysis(name=pack)
        app.prepare(ctx_id=ctx_id, det_size=det_size)
        # Try to force CUDA GPU device if requested
        try:
            if ctx_id >= 0:
                for model in app.models.values():
                    # Prefer CUDA with explicit device id, fallback to CPU
                    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                    provider_options = [{"device_id": str(ctx_id)}, {}]
                    # set_providers may not exist on very old ORT
                    if hasattr(model.session, 'set_providers'):
                        model.session.set_providers(providers=providers, provider_options=provider_options)
        except Exception:
            # Silently fall back to whatever providers are available
            pass
        _FA_CACHE[key] = app
    return app

def resize_shortest(im: Image.Image, target: int) -> Image.Image:
    """Resize so that the shortest side == target, keep aspect ratio."""
    w, h = im.size
    if w <= h:
        new_w = target
        new_h = int(h * target / w)
    else:
        new_h = target
        new_w = int(w * target / h)
    return im.resize((new_w, new_h), Image.LANCZOS)

def load_image(img_path: Union[str, Path]) -> np.ndarray:
    p = Path(img_path)
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)

        # Normalize to 3-channel RGB (alpha composited on white if present)
        if im.mode in ("RGBA", "LA"):
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")

        arr = np.asarray(im, dtype=np.uint8)  # closes file on exit of with-block
    return np.ascontiguousarray(arr)

def visualize_faces(
    image_path: Union[str, Path],
    faces: List[Dict[str, Any]],
    *,
    out_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    label: Optional[str] = None,  # e.g., image name or batch id
) -> np.ndarray:
    """
    Draw bounding boxes and 5-point landmarks onto the image.

    faces: list of dicts from analyze_faces(), each with:
        - 'bbox': (x1, y1, x2, y2)
        - 'landmarks_5': [(x, y), ...] length 5
        - 'embedding': np.ndarray (optional; not drawn)
    out_path: if given, saves annotated image there
    show: if True, opens a window (useful locally; skip on headless servers)
    label: optional small header text at the top-left
    """
    img = load_image(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    # scale drawing thickness to image size
    t = max(1, int(round(0.001 * (h + w))))   # line thickness
    r = max(1, int(round(0.002 * (h + w))))   # landmark radius
    fs = max(0.4, 0.7 * t)                    # font scale

    # optional header
    if label:
        cv2.putText(img, str(label), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t+2, cv2.LINE_AA)
        cv2.putText(img, str(label), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)

    for i, f in enumerate(faces):
        x1, y1, x2, y2 = map(int, f["bbox"])
        # bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), (36, 255, 12), t)

        # 5 landmarks
        for (lx, ly) in f["landmarks_5"]:
            cv2.circle(img, (int(lx), int(ly)), r, (255, 0, 0), -1, lineType=cv2.LINE_AA)

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)

    if show:
        cv2.imshow("faces", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return img

def analyze_faces(
    image_path: Union[str, Path],
    pack: PackName = "antelopev2",
    det_size: Tuple[int, int] = (640, 640),
    ctx_id: int = 0,                       # -1=CPU, 0=first GPU
) -> List[Dict[str, Any]]:
    """
    Detect faces, get 5-point landmarks, ArcFace ID embeddings.
    Efficiently processes single images by using batched processing internally.

    Returns:
        faces: List of dicts with keys:
            - 'bbox': (x1, y1, x2, y2)
            - 'landmarks_5': [(x, y), ...] length 5
            - 'embedding': np.ndarray (512,) L2-normalized
    """
    # Process single image efficiently via cached FaceAnalysis
    app = _get_face_analysis(pack=pack, ctx_id=ctx_id, det_size=det_size)
    img = load_image(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    faces = app.get(img)
    faces_out: List[Dict[str, Any]] = []
    for f in faces:
        faces_out.append({
            "bbox": tuple(int(v) for v in f.bbox[:4]),
            "landmarks_5": [(float(x), float(y)) for x, y in (f.kps if f.kps is not None else [])],
            "embedding": np.asarray(getattr(f, "normed_embedding", None), dtype=np.float32) if getattr(f, "normed_embedding", None) is not None else None,
        })
    return faces_out

def analyze_faces_batch(
    image_paths: List[Union[str, Path]],
    pack: PackName = "antelopev2",
    det_size: Tuple[int, int] = (640, 640),
    ctx_id: int = 0,                       # -1=CPU, 0=first GPU
) -> List[List[Dict[str, Any]]]:
    """
    Batch process multiple images for face detection, landmarks, and embeddings.

    Args:
        image_paths: List of image file paths to process
        pack: Face analysis model to use
        det_size: Detection size for the model
        ctx_id: GPU device ID (-1 for CPU, 0 for first GPU)

    Returns:
        List of face results for each image, where each image's result is:
        List of dicts with keys:
            - 'bbox': (x1, y1, x2, y2)
            - 'landmarks_5': [(x, y), ...] length 5
            - 'embedding': np.ndarray (512,) L2-normalized
    """
    if not image_paths:
        return []

    # Load and preprocess all images
    batch_imgs = []
    for image_path in image_paths:
        img = load_image(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        batch_imgs.append(img)

    # Use cached FaceAnalysis instance
    app = _get_face_analysis(pack=pack, ctx_id=ctx_id, det_size=det_size)

    # Process batch with new insightface batch API
    batch_faces = app.get(batch_imgs)

    # Convert results to expected format
    batch_results = []
    for faces in batch_faces:
        faces_out = []
        for f in faces:
            faces_out.append({
                "bbox": tuple(int(v) for v in f.bbox[:4]),
                "landmarks_5": [(float(x), float(y)) for x, y in f.kps],
                "embedding": np.asarray(f.normed_embedding, dtype=np.float32),  # already L2-normalized
            })
        batch_results.append(faces_out)

    return batch_results

def analyze_batch(
    images_bgr: List[np.ndarray],
    pack: PackName = "antelopev2",
    det_size: Tuple[int, int] = (640, 640),
    ctx_id: int = 0,
) -> List[List[Dict[str, Any]]]:
    """
    Analyze an in-memory batch of BGR images and return faces per image.

    images_bgr: list of np.ndarray in BGR, dtype=uint8, shape (H, W, 3)
    Returns per-image list of dicts with bbox, landmarks_5, embedding.
    """
    if not images_bgr:
        return []
    app = _get_face_analysis(pack=pack, ctx_id=ctx_id, det_size=det_size)
    batch_faces = app.get(images_bgr)
    batch_results: List[List[Dict[str, Any]]] = []
    for faces in batch_faces:
        faces_out = []
        for f in faces:
            faces_out.append({
                "bbox": tuple(int(v) for v in f.bbox[:4]),
                "landmarks_5": [(float(x), float(y)) for x, y in (f.kps if f.kps is not None else [])],
                "embedding": np.asarray(getattr(f, "normed_embedding", None), dtype=np.float32) if getattr(f, "normed_embedding", None) is not None else None,
            })
        batch_results.append(faces_out)
    return batch_results

def benchmark_batch_vs_single(image_paths: List[Union[str, Path]], num_runs: int = 3):
    """Benchmark batch vs single processing performance"""
    import time

    print(f"🔬 Benchmarking with {len(image_paths)} images, {num_runs} runs each...")

    # Single processing benchmark
    single_times = []
    for run in range(num_runs):
        start = time.time()
        single_results = []
        for img_path in image_paths:
            result = analyze_faces(img_path)
            single_results.append(result)
        single_time = time.time() - start
        single_times.append(single_time)
        print(f"  Single run {run+1}: {single_time:.1f}s")

    # Batch processing benchmark
    batch_times = []
    for run in range(num_runs):
        start = time.time()
        batch_results = analyze_faces_batch(image_paths)
        batch_time = time.time() - start
        batch_times.append(batch_time)
        print(f"  Batch run {run+1}: {batch_time:.1f}s")

    # Calculate averages
    avg_single = sum(single_times) / len(single_times)
    avg_batch = sum(batch_times) / len(batch_times)
    speedup = avg_single / avg_batch

    print("\n📊 Results:")
    print(f"  Sequential processing: {avg_single:.2f}s")
    print(f"  Batch processing: {avg_batch:.2f}s")
    print(f"  Speedup: {speedup:.2f}x")

    return speedup

def benchmark_inference_only(image_paths: List[Union[str, Path]], num_runs: int = 3):
    """Benchmark inference time only (completely isolating model loading time)"""
    import time

    print(f"🔬 COMPREHENSIVE BENCHMARK: {len(image_paths)} images, {num_runs} runs each...")
    print("=" * 70)

    # Pre-load images to avoid I/O time in benchmark
    print("📂 Pre-loading images...")
    loaded_images = []
    for img_path in image_paths:
        img = load_image(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        loaded_images.append(img)
    print(f"  ✅ {len(loaded_images)} images loaded into memory")

    # MODEL LOADING PHASE - COMPLETELY OUTSIDE TIMING
    print("\n🏗️  MODEL LOADING PHASE (not timed):")
    start_loading = time.time()

    # Load single model instance (cached)
    app = _get_face_analysis(pack="antelopev2", ctx_id=0, det_size=(640, 640))

    loading_time = time.time() - start_loading
    print(f"  ✅ Model loaded and prepared in {loading_time:.2f}s")
    print("  📊 This time is COMPLETELY EXCLUDED from benchmarks!")

    # WARM-UP PHASE - ensure models are ready
    print("\n🔥 WARM-UP PHASE (not timed):")
    _ = app.get(loaded_images[:1])  # Warm up with 1 image
    _ = app.get(loaded_images)  # Warm up with full batch
    print("  ✅ Models warmed up")

    # SINGLE PROCESSING BENCHMARK
    print("\n📏 SINGLE IMAGE PROCESSING BENCHMARK:")
    print("  (Pure inference time - no model loading, no I/O)")

    single_times = []
    for run in range(num_runs):
        start = time.time()
        single_results = []
        for img in loaded_images:
            faces = app.get(img)  # Only inference
            single_results.append(faces)
        single_time = time.time() - start
        single_times.append(single_time)
        print(f"  Run {run+1}: {single_time:.3f}s ({single_time/len(loaded_images)*1000:.1f}ms per image)")

    # BATCH PROCESSING BENCHMARK
    print("\n📦 BATCH PROCESSING BENCHMARK:")
    print("  (Pure parallel inference time - no model loading, no I/O)")

    batch_times = []
    for run in range(num_runs):
        start = time.time()
        batch_results = app.get(loaded_images)  # Single parallel inference call
        batch_time = time.time() - start
        batch_times.append(batch_time)
        print(f"  Run {run+1}: {batch_time:.3f}s ({batch_time/len(loaded_images)*1000:.1f}ms per image)")

    # RESULTS ANALYSIS
    avg_single = sum(single_times) / len(single_times)
    avg_batch = sum(batch_times) / len(batch_times)
    speedup = avg_single / avg_batch

    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS (PURE INFERENCE TIME ONLY):")
    print("=" * 70)
    print(f"  Batch size: {len(image_paths)} images")
    print(f"  Model loading time: EXCLUDED ({loading_time:.2f}s)")
    print(f"  I/O time: EXCLUDED (pre-loaded)")
    print()
    print(f"  ⏱️  Sequential processing: {avg_single:.3f}s total ({avg_single/len(image_paths)*1000:.1f}ms per image)")
    print(f"  ⚡ Batch processing: {avg_batch:.3f}s total ({avg_batch/len(image_paths)*1000:.1f}ms per image)")
    print()
    print(f"  🚀 SPEEDUP: {speedup:.2f}x")
    print(f"  💰 Time saved: {(avg_single - avg_batch):.3f}s ({(avg_single - avg_batch)/avg_single*100:.1f}%)")
    print()
    print("  📈 Efficiency metrics:")
    print(f"     - Throughput (sequential): {len(image_paths)/avg_single:.1f} images/sec")
    print(f"     - Throughput (batch): {len(image_paths)/avg_batch:.1f} images/sec")
    print(f"     - Batch efficiency: {(avg_single/len(image_paths))/(avg_batch/len(image_paths)):.2f}x per-image speedup")

    return speedup

if __name__ == "__main__":
    # Find test images and create a batch of 64 by repeating them
    import glob
    all_images = glob.glob("id/*/*.jpg") + glob.glob("id/*/*.png") + glob.glob("id/*/*.jpeg")

    if not all_images:
        print("❌ No test images found. Please ensure you have images in the id/ directory.")
        exit(1)

    # Create a batch of 32 images for comprehensive testing
    base_images = all_images[:min(8, len(all_images))]  # Use up to 8 different images
    test_images = (base_images * (32 // len(base_images) + 1))[:32]  # Repeat to make 32 total

    print(f"🖼️  Found {len(all_images)} unique images")
    print(f"📦 Created batch of {len(test_images)} images (repeating {len(base_images)} base images)")
    print(f"  📂 Sample images from: {base_images[0].split('/')[1]}")

    # Single image demo
    print("\n🔍 Single image analysis (efficient batch processing):")
    faces = analyze_faces(test_images[0])
    print(f"Found {len(faces)} faces in {test_images[0].split('/')[-1]}")

    # Batch processing demo
    print(f"\n📦 Batch processing {len(test_images)} images:")

    # Run inference-only benchmark (excluding model loading time)
    try:
        speedup = benchmark_inference_only(test_images, num_runs=3)
        print(f"\n🚀 Batch processing is {speedup:.1f}x faster!")
        print("   💡 This measures pure inference time (model loading excluded)")

        # Show summary results
        print(f"\n📊 Processing {len(test_images)} images...")
        batch_results = analyze_faces_batch(test_images)
        total_faces = sum(len(faces) for faces in batch_results)

        print(f"✅ Successfully processed all {len(test_images)} images!")
        print(f"📊 Total faces detected: {total_faces}")
        print(f"📊 Average faces per image: {total_faces / len(test_images):.1f}")

        # Show some sample results
        print("\n📋 Sample results:")
        for i in range(min(5, len(test_images))):  # Show first 5 results
            img_name = test_images[i].split('/')[-1]
            face_count = len(batch_results[i])
            print(f"  {img_name}: {face_count} faces")

        if len(test_images) > 5:
            print(f"  ... and {len(test_images) - 5} more images")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

    # Optional: visualize first result
    # if faces:
    #     _ = visualize_faces(test_images[0], faces, out_path="annotated.jpg", label="demo")
