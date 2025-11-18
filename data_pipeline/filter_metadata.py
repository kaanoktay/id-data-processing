#!/usr/bin/env python3
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import random
from pathlib import Path
from typing import Callable, Tuple, List, Optional, Dict, Any
from collections import defaultdict
import json


def filter_manifests(manifest_dir: Path,
                     output_dir: Path,
                     row_filter: Callable[[pd.DataFrame], pd.DataFrame],
                     shard_size: int = 100000) -> Tuple[int, int, int, int]:
    """Generic manifest filtering and re-sharding.

    Returns (num_manifests, total_original_rows, total_filtered_rows, num_shards).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    print(f"Found {len(manifest_files)} manifest files")

    all_filtered_data: List[pd.DataFrame] = []
    total_original_rows = 0
    total_filtered_rows = 0

    for i, manifest_file in enumerate(manifest_files):
        if i % 10 == 0:
            print(f"Processing {manifest_file.name}... ({i+1}/{len(manifest_files)})")
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            total_original_rows += len(df)

            filtered_df = row_filter(df)
            total_filtered_rows += len(filtered_df)
            if len(filtered_df) > 0:
                all_filtered_data.append(filtered_df)
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    print(f"Total original rows: {total_original_rows}")
    print(f"Total filtered rows: {total_filtered_rows}")
    print(f"Rows removed: {total_original_rows - total_filtered_rows}")

    num_shards = 0
    if all_filtered_data:
        print("Combining filtered data...")
        combined_df = pd.concat(all_filtered_data, ignore_index=True)
        # Use schema from first manifest
        first_table = pq.read_table(manifest_files[0])
        schema = first_table.schema

        total_rows = len(combined_df)
        num_shards = (total_rows + shard_size - 1) // shard_size
        print(f"Creating {num_shards} new manifest files...")

        for shard_idx in range(num_shards):
            start_idx = shard_idx * shard_size
            end_idx = min((shard_idx + 1) * shard_size, total_rows)
            shard_df = combined_df.iloc[start_idx:end_idx]
            output_file = output_dir / f"manifest-{shard_idx:03d}.parquet"
            table = pa.Table.from_pandas(shard_df, schema=schema)
            pq.write_table(table, output_file.as_posix(), compression="snappy", row_group_size=10000)
            if shard_idx % 10 == 0 or shard_idx == num_shards - 1:
                print(f"Created {output_file.name} with {len(shard_df)} rows")

        print(f"\nCompleted!")
        print(f"Created {num_shards} manifest files in {output_dir}")
        print(f"Total rows: {total_rows}")
        print(f"Last shard rows: {total_rows - (num_shards - 1) * shard_size}")
    else:
        print("No data remaining after filtering!")

    return len(manifest_files), total_original_rows, total_filtered_rows, num_shards


def filter_metadata_by_sfw_and_min_per_id(id_summary_path: Path,
                                          manifest_dir: Path,
                                          output_dir: Path,
                                          min_sfw_per_id: int = 2) -> None:
    """Filter manifests to SFW rows and drop IDs with too few SFW images.

    Writes new manifests to output_dir and a filtered id_summary.parquet.
    """
    print("Reading ID summary...")
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()

    ids_to_filter = set(id_summary_df[id_summary_df['n_sfw'] < min_sfw_per_id]['id'].tolist())
    print(f"Total IDs: {len(id_summary_df)}")
    print(f"IDs with n_sfw >= {min_sfw_per_id}: {len(id_summary_df[id_summary_df['n_sfw'] >= min_sfw_per_id])}")
    print(f"IDs to filter out (n_sfw < {min_sfw_per_id}): {len(ids_to_filter)}")

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        sfw_only_df = df[df['ok'] & (df['nsfw_score'] < 0.9)]
        return sfw_only_df[~sfw_only_df['id'].isin(ids_to_filter)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write filtered ID summary preserving all existing columns
    print("\nCreating filtered ID summary...")
    filtered_id_summary = id_summary_df[id_summary_df['n_sfw'] >= min_sfw_per_id].copy()
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(filtered_id_summary, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(filtered_id_summary)} IDs")


def filter_metadata_by_faces_and_min_per_id(id_summary_path: Path,
                                            manifest_dir: Path,
                                            output_dir: Path,
                                            min_faces_per_id: int = 2) -> None:
    """Filter manifests to rows with faces and drop IDs with too few with-faces images.

    Keeps rows where ok == True and num_faces >= 1, and removes IDs with
    n_with_faces < min_faces_per_id. Writes new manifests and a filtered id_summary.
    """
    print("Reading ID summary...")
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()

    if 'n_with_faces' not in id_summary_df.columns:
        raise ValueError("id_summary is missing 'n_with_faces' column")

    ids_to_filter = set(id_summary_df[id_summary_df['n_with_faces'] < min_faces_per_id]['id'].tolist())
    print(f"Total IDs: {len(id_summary_df)}")
    print(f"IDs with n_with_faces >= {min_faces_per_id}: {len(id_summary_df[id_summary_df['n_with_faces'] >= min_faces_per_id])}")
    print(f"IDs to filter out (n_with_faces < {min_faces_per_id}): {len(ids_to_filter)}")

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        with_faces_df = df[df['ok'] & (df['num_faces'] >= 1)]
        return with_faces_df[~with_faces_df['id'].isin(ids_to_filter)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write filtered ID summary preserving all existing columns
    print("\nCreating filtered ID summary (faces)...")
    filtered_id_summary = id_summary_df[id_summary_df['n_with_faces'] >= min_faces_per_id].copy()
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(filtered_id_summary, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(filtered_id_summary)} IDs")


def filter_metadata_by_single_face_and_min_per_id(id_summary_path: Path,
                                                  manifest_dir: Path,
                                                  output_dir: Path,
                                                  min_single_face_per_id: int = 2) -> None:
    """Keep rows with ok == True and num_faces == 1, then drop IDs that have < min_single_face_per_id
    single-face images across all manifests. Writes new manifests and a filtered id_summary.
    """
    print("Reading ID summary...")
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()

    print("Scanning manifests to count single-face images per ID...")
    counts = defaultdict(int)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    for i, manifest_file in enumerate(manifest_files):
        if i % 10 == 0:
            print(f"Counting in {manifest_file.name}... ({i+1}/{len(manifest_files)})")
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            df = df[df['ok'] & (df['num_faces'] == 1)]
            if len(df) == 0:
                continue
            vc = df['id'].value_counts()
            for _id, c in vc.items():
                counts[_id] += int(c)
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    ids_to_keep = {i for i, c in counts.items() if c >= min_single_face_per_id}
    print(f"IDs with >= {min_single_face_per_id} single-face images: {len(ids_to_keep)}")
    print(f"IDs to filter out (< {min_single_face_per_id} single-face images): {sum(1 for c in counts.values() if c < min_single_face_per_id)}")

    # Add n_single_face column to id_summary_df
    id_summary_df['n_single_face'] = id_summary_df['id'].map(counts).fillna(0).astype(int)

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        single_face = df[df['ok'] & (df['num_faces'] == 1)]
        if len(ids_to_keep) == 0:
            return single_face.iloc[0:0]
        return single_face[single_face['id'].isin(ids_to_keep)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write filtered ID summary preserving all existing columns
    print("\nCreating filtered ID summary (single-face >= min)...")
    filtered_id_summary = id_summary_df[id_summary_df['id'].isin(ids_to_keep)].copy()
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(filtered_id_summary, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(filtered_id_summary)} IDs")

# to create manifests in safe_metadata/
def filter_single_face_sfw_by_nsfw_and_id_count(manifest_dir: Path,
                                                output_dir: Path,
                                                nsfw_threshold: float = 0.8,
                                                min_images_per_id: int = 2,
                                                max_images_per_id: int = 100) -> None:
    """Filter manifests in single_face_sfw metadata by nsfw and per-ID image counts.

    Steps:
    1) Keep rows where nsfw_score <= nsfw_threshold
    2) Count images per id after (1) across all manifests
    3) Keep only ids with min_images_per_id <= n_images <= max_images_per_id
    4) Write filtered manifests to output_dir and create id_summary.parquet with columns
       ['id', 'n_images'] reflecting counts after filtering
    """
    print("Scanning manifests to count images per ID after NSFW filtering...")
    counts = defaultdict(int)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    if len(manifest_files) == 0:
        print(f"No manifest files found in {manifest_dir}")
    for i, manifest_file in enumerate(manifest_files):
        if i % 10 == 0:
            print(f"Counting in {manifest_file.name}... ({i+1}/{len(manifest_files)})")
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            if 'nsfw_score' not in df.columns:
                raise ValueError("manifest is missing 'nsfw_score' column")
            if 'id' not in df.columns:
                raise ValueError("manifest is missing 'id' column")
            df = df[df['nsfw_score'] <= nsfw_threshold]
            if len(df) == 0:
                continue
            vc = df['id'].value_counts()
            for _id, c in vc.items():
                counts[_id] += int(c)
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    ids_to_keep = {i for i, c in counts.items() if (c >= min_images_per_id and c <= max_images_per_id)}
    num_below = sum(1 for c in counts.values() if c < min_images_per_id)
    num_above = sum(1 for c in counts.values() if c > max_images_per_id)
    print(f"IDs to keep (between {min_images_per_id} and {max_images_per_id} images): {len(ids_to_keep)}")
    print(f"IDs filtered out (< {min_images_per_id} images): {num_below}")
    print(f"IDs filtered out (> {max_images_per_id} images): {num_above}")

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[df['nsfw_score'] <= nsfw_threshold]
        if len(ids_to_keep) == 0:
            return filtered.iloc[0:0]
        return filtered[filtered['id'].isin(ids_to_keep)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write simplified ID summary with only id and n_images
    print("\nCreating simplified ID summary (id, n_images)...")
    if len(ids_to_keep) == 0:
        id_summary_df = pd.DataFrame({
            'id': pd.Series(dtype='str'),
            'n_images': pd.Series(dtype='int64')
        })
    else:
        id_summary_df = pd.DataFrame([
            {'id': _id, 'n_images': counts[_id]} for _id in ids_to_keep
        ])
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(id_summary_df, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(id_summary_df)} IDs")

# safe_metadata_2
def filter_metadata_by_dedup_and_min_per_id(manifest_dir: Path,
                                            output_dir: Path,
                                            min_images_per_id: int = 2) -> None:
    """Globally deduplicate rows, then drop IDs below min_images_per_id.

    Global duplicate definition across all manifests and IDs:
      1) First remove duplicates with identical sha256
      2) Then remove duplicates with identical phash among remaining rows

    Writes new manifests to output_dir and a simplified id_summary.parquet with
    columns ['id', 'n_images'] reflecting counts after dedup + filtering.
    """
    print("Scanning manifests to globally deduplicate (sha256 → phash) and count images per ID...")
    counts = defaultdict(int)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    if len(manifest_files) == 0:
        print(f"No manifest files found in {manifest_dir}")

    # First pass: simulate dedup to compute counts
    seen_sha256 = set()  # set[str]
    seen_phash = set()   # set[str]

    def normalize_str(x: Optional[object]) -> Optional[str]:
        if x is None:
            return None
        try:
            s = str(x)
            if len(s) == 0 or s.lower() in {"nan", "none", "null"}:
                return None
            return s
        except Exception:
            return None

    def consider_row_for_counts(id_val: str, sha_val: Optional[str], phash_val: Optional[str]) -> bool:
        """Return True if row should be kept after staged GLOBAL dedup, and record it.

        Stage 1: dedup by sha256 (if present)
        Stage 2: dedup by phash (if present)
        Only record keys for rows that are actually kept.
        """
        # Stage 1: sha256 (global)
        if sha_val is not None:
            if sha_val in seen_sha256:
                return False
        # Stage 2: phash (global)
        if phash_val is not None:
            if phash_val in seen_phash:
                return False
        # Keep: now record keys
        if sha_val is not None:
            seen_sha256.add(sha_val)
        if phash_val is not None:
            seen_phash.add(phash_val)
        return True

    for i, manifest_file in enumerate(manifest_files):
        if i % 10 == 0:
            print(f"Counting in {manifest_file.name}... ({i+1}/{len(manifest_files)})")
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            if 'id' not in df.columns:
                raise ValueError("manifest is missing 'id' column")

            has_phash_col = 'phash' in df.columns
            has_sha_col = 'sha256' in df.columns
            df = df.copy()
            df['phash'] = df['phash'].map(normalize_str) if has_phash_col else None
            df['sha256'] = df['sha256'].map(normalize_str) if has_sha_col else None

            for _, row in df.iterrows():
                _id = row['id']
                sh = row['sha256'] if has_sha_col else None
                ph = row['phash'] if has_phash_col else None
                if consider_row_for_counts(_id, sh, ph):
                    counts[_id] += 1
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    ids_to_keep = {i for i, c in counts.items() if c >= min_images_per_id}
    num_below = sum(1 for c in counts.values() if c < min_images_per_id)
    print(f"IDs to keep (>= {min_images_per_id} images after dedup): {len(ids_to_keep)}")
    print(f"IDs filtered out (< {min_images_per_id} images after dedup): {num_below}")

    # Second pass: apply the same GLOBAL dedup logic and then filter to ids_to_keep
    seen_sha256_2 = set()
    seen_phash_2 = set()

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return df
        local = df.copy()
        if 'id' not in local.columns:
            return local.iloc[0:0]
        if 'phash' not in local.columns:
            local['phash'] = None
        else:
            local['phash'] = local['phash'].map(normalize_str)
        if 'sha256' not in local.columns:
            local['sha256'] = None
        else:
            local['sha256'] = local['sha256'].map(normalize_str)

        # Cross-manifest staged GLOBAL dedup (sha256 → phash), then filter ids_to_keep
        keep_mask = []
        for _, row in local.iterrows():
            _id = row['id']
            sh = row['sha256']
            ph = row['phash']
            duplicate = False
            # Stage 1: sha256 (global)
            if sh is not None:
                if sh in seen_sha256_2:
                    duplicate = True
            # Stage 2: phash (global)
            if not duplicate and ph is not None:
                if ph in seen_phash_2:
                    duplicate = True

            if duplicate:
                keep_mask.append(False)
                continue

            # Record hashes before deciding if the ID itself is retained so
            # future rows with the same hash are treated as duplicates.
            if sh is not None:
                seen_sha256_2.add(sh)
            if ph is not None:
                seen_phash_2.add(ph)

            keep_mask.append(_id in ids_to_keep)

        return local[pd.Series(keep_mask, index=local.index)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write simplified ID summary with only id and n_images
    print("\nCreating simplified ID summary (id, n_images) after dedup...")
    if len(ids_to_keep) == 0:
        id_summary_df = pd.DataFrame({
            'id': pd.Series(dtype='str'),
            'n_images': pd.Series(dtype='int64')
        })
    else:
        id_summary_df = pd.DataFrame([
            {'id': _id, 'n_images': counts[_id]} for _id in ids_to_keep
        ])
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(id_summary_df, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(id_summary_df)} IDs")
    print(f"Total images in filtered ID summary: {id_summary_df['n_images'].sum()}")

# safe_metadata_3
def filter_metadata_by_face_score_and_min_per_id(manifest_dir: Path,
                                                 output_dir: Path,
                                                 face_score_threshold: float = 0.7,
                                                 min_images_per_id: int = 2) -> None:
    """Filter rows where all detected faces have score >= face_score_threshold,
    then drop IDs with fewer than min_images_per_id images after filtering.

    Writes new manifests to output_dir and a simplified id_summary.parquet with
    columns ['id', 'n_images'] reflecting counts after filtering.
    """
    print("Scanning manifests to count images per ID after face-score filtering...")
    counts = defaultdict(int)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    if len(manifest_files) == 0:
        print(f"No manifest files found in {manifest_dir}")

    def faces_ok(faces_val) -> bool:
        """Return True if faces_val describes one or more faces and ALL have score >= threshold.

        Handles multiple encodings:
        - list/tuple of dicts with 'score'
        - dict with key 'faces' containing such a list
        - JSON string representing either of the above
        - Iterables from Arrow types convertible to list
        """
        try:
            # Normalize None/NaN
            if faces_val is None or (isinstance(faces_val, float) and pd.isna(faces_val)):
                return False

            # If string, try to parse JSON
            if isinstance(faces_val, str):
                try:
                    faces_val = json.loads(faces_val)
                except Exception:
                    return False

            # If dict with 'faces' list
            if isinstance(faces_val, dict) and 'faces' in faces_val:
                faces_list = faces_val.get('faces')
            else:
                faces_list = faces_val

            # Ensure list-like
            if not isinstance(faces_list, (list, tuple)):
                try:
                    faces_list = list(faces_list)
                except Exception:
                    return False

            if len(faces_list) == 0:
                return False

            for f in faces_list:
                score = None
                if isinstance(f, dict):
                    score = f.get('score')
                else:
                    # Try common attribute or mapping access patterns
                    try:
                        score = getattr(f, 'score') if hasattr(f, 'score') else None
                    except Exception:
                        score = None
                    if score is None:
                        try:
                            score = f['score']  # type: ignore[index]
                        except Exception:
                            score = None

                if score is None:
                    return False
                try:
                    if float(score) < face_score_threshold:
                        return False
                except Exception:
                    return False
            return True
        except Exception:
            return False

    for i, manifest_file in enumerate(manifest_files):
        if i % 10 == 0:
            print(f"Counting in {manifest_file.name}... ({i+1}/{len(manifest_files)})")
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            if 'faces' not in df.columns:
                raise ValueError("manifest is missing 'faces' column")
            if 'id' not in df.columns:
                raise ValueError("manifest is missing 'id' column")

            df = df[df['faces'].apply(faces_ok)]
            if len(df) == 0:
                continue
            vc = df['id'].value_counts()
            for _id, c in vc.items():
                counts[_id] += int(c)
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    ids_to_keep = {i for i, c in counts.items() if c >= min_images_per_id}
    num_below = sum(1 for c in counts.values() if c < min_images_per_id)
    print(f"IDs to keep (>= {min_images_per_id} images): {len(ids_to_keep)}")
    print(f"IDs filtered out (< {min_images_per_id} images): {num_below}")

    def row_filter(df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[df['faces'].apply(faces_ok)]
        if len(ids_to_keep) == 0:
            return filtered.iloc[0:0]
        return filtered[filtered['id'].isin(ids_to_keep)]

    filter_manifests(manifest_dir=manifest_dir, output_dir=output_dir, row_filter=row_filter)

    # Write simplified ID summary with only id and n_images
    print("\nCreating simplified ID summary (id, n_images)...")
    if len(ids_to_keep) == 0:
        id_summary_df = pd.DataFrame({
            'id': pd.Series(dtype='str'),
            'n_images': pd.Series(dtype='int64')
        })
    else:
        id_summary_df = pd.DataFrame([
            {'id': _id, 'n_images': counts[_id]} for _id in ids_to_keep
        ])
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(id_summary_df, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(f"Created filtered ID summary: {id_summary_output}")
    print(f"Filtered ID summary contains {len(id_summary_df)} IDs")
    print(f"Total images in filtered ID summary: {id_summary_df['n_images'].sum()}")

# high_quality_metadata
def filter_metadata_select_random_per_id_min_side(
    manifest_dir: Path,
    output_dir: Path,
    sample_size: int = 5,
    min_short_side: int = 1024,
    min_images_per_id: int = 6,
    max_images_per_id: int = 20,
    shard_size: int = 100000,
    seed: int = 42,
) -> None:
    """Filter by minimum image side, then sample ``sample_size`` rows per eligible ID.

    The pipeline:
      1. Drop rows where ``min(width, height) < min_short_side`` (non-numeric values
         are treated as missing and filtered out).
      2. Count remaining rows per ``id`` across all manifests.
      3. Keep IDs with ``min_images_per_id <= count <= max_images_per_id``.
      4. Sample ``sample_size`` rows per kept ID via reservoir sampling and write
         new manifests plus an ``id_summary.parquet`` indicating sampled counts.
    """

    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if min_images_per_id < sample_size:
        raise ValueError("min_images_per_id must be >= sample_size")
    if max_images_per_id < min_images_per_id:
        raise ValueError("max_images_per_id must be >= min_images_per_id")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    if not manifest_files:
        print(f"No manifest files found in {manifest_dir}")
        return

    rng = random.Random(seed)
    counts = defaultdict(int)
    reservoirs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    schema = pq.read_table(manifest_files[0]).schema
    schema_columns = list(schema.names)

    print(
        "Filtering by minimum side >= "
        f"{min_short_side} and sampling {sample_size} images for IDs between "
        f"{min_images_per_id}-{max_images_per_id} images"
    )

    required_columns = {"id", "width", "height"}

    for idx, manifest_file in enumerate(manifest_files):
        if idx % 10 == 0:
            print(f"Scanning {manifest_file.name} ({idx + 1}/{len(manifest_files)})")
        table = pq.read_table(manifest_file)
        df = table.to_pandas()

        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"Manifest {manifest_file} is missing required columns: {sorted(missing_columns)}"
            )

        width_series = pd.to_numeric(df["width"], errors="coerce")
        height_series = pd.to_numeric(df["height"], errors="coerce")
        valid_mask = width_series.ge(min_short_side) & height_series.ge(min_short_side)
        filtered_df = df[valid_mask]

        if filtered_df.empty:
            continue

        for _, row in filtered_df.iterrows():
            id_val = row["id"]
            counts[id_val] += 1
            entry = row.to_dict()

            reservoir = reservoirs[id_val]
            current_total = counts[id_val]
            if len(reservoir) < sample_size:
                reservoir.append(entry)
            else:
                j = rng.randint(1, current_total)
                if j <= sample_size:
                    reservoir[j - 1] = entry

    eligible_ids = {
        id_val
        for id_val, total in counts.items()
        if min_images_per_id <= total <= max_images_per_id
    }

    if not eligible_ids:
        print("No IDs met the image-count criteria after filtering; nothing to write.")
        return

    sampled_rows: List[Dict[str, Any]] = []
    for id_val in eligible_ids:
        reservoir = reservoirs.get(id_val, [])
        if len(reservoir) < sample_size:
            continue
        sampled_rows.extend(reservoir[:sample_size])

    if not sampled_rows:
        print("Sampling produced no rows; aborting.")
        return

    sampled_df = pd.DataFrame(sampled_rows)
    sampled_df = sampled_df.reindex(columns=schema_columns)
    sampled_df.reset_index(drop=True, inplace=True)

    total_rows = len(sampled_df)
    num_shards = (total_rows + shard_size - 1) // shard_size
    print(f"Writing sampled manifests to {output_dir} ({num_shards} shards, {total_rows} rows)...")

    for shard_idx in range(num_shards):
        start = shard_idx * shard_size
        end = min((shard_idx + 1) * shard_size, total_rows)
        shard_df = sampled_df.iloc[start:end]
        output_file = output_dir / f"manifest-{shard_idx:03d}.parquet"
        table = pa.Table.from_pandas(shard_df, schema=schema, preserve_index=False)
        pq.write_table(table, output_file.as_posix(), compression="snappy", row_group_size=10000)
        if shard_idx % 10 == 0 or shard_idx == num_shards - 1:
            print(f"  Wrote {output_file.name} with {len(shard_df)} rows")

    id_summary_df = pd.DataFrame(
        {
            "id": list(eligible_ids),
            "n_images": [sample_size] * len(eligible_ids),
        }
    )
    id_summary_output = output_dir / "id_summary.parquet"
    id_summary_table = pa.Table.from_pandas(id_summary_df, preserve_index=False)
    pq.write_table(id_summary_table, id_summary_output.as_posix(), compression="snappy", row_group_size=10000)
    print(
        "Wrote filtered & sampled ID summary with "
        f"{len(id_summary_df)} IDs to {id_summary_output}"
    )

def main():
    manifest_dir = Path("/home/ubuntu/data_pipeline/safe_metadata_3")
    output_dir = Path("/home/ubuntu/data_pipeline/safe_metadata_4")
    #filter_metadata_by_dedup_and_min_per_id(manifest_dir, output_dir)
    #filter_metadata_by_face_score_and_min_per_id(manifest_dir, output_dir)
    filter_metadata_select_random_per_id_min_side(manifest_dir, output_dir)

if __name__ == "__main__":
    main()
