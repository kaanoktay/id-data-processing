#!/usr/bin/env python3
import argparse
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
from typing import Iterable, Tuple
from collections import defaultdict

def check_face_sfw_metadata_correctness(id_summary_path: Path, manifest_dir: Path):
    """Check if the id_summary.parquet is correct."""
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()

    total_rows = 0
    total_faces_images = 0
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    for manifest_file in manifest_files:
        table = pq.read_table(manifest_file)
        df = table.to_pandas()
        ok_df = df[df['ok'] & (df['num_faces'] > 0)]
        total_rows += len(df)
        total_faces_images += len(ok_df)
    
    total_faces_images_in_summary = id_summary_df['n_with_faces'].sum()

    return total_rows, total_faces_images, total_faces_images_in_summary

def add_sfw_column_to_id_summary(manifest_dir: Path, id_summary_path: Path, output_path: Path):
    """Add n_sfw column to existing ID summary by reading Parquet files."""
    
    # Read existing ID summary
    print(f"Reading existing ID summary: {id_summary_path}")
    existing_table = pq.read_table(id_summary_path)
    existing_df = existing_table.to_pandas()
    
    # Initialize SFW counts
    id_n_sfw = defaultdict(int)
    
    # Process all manifest files
    print("Computing SFW counts from Parquet files...")
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    
    for _, manifest_file in enumerate(manifest_files):
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            
            # Filter for OK images with SFW scores (nsfw_score < 0.9)
            # Handle NaN by treating them as non-SFW (conservative approach)
            sfw_df = df[df['ok'] & (df['nsfw_score'] < 0.9)]
            
            # Count SFW images per ID using the 'id' column directly
            for id in sfw_df['id']:
                id_n_sfw[id] += 1
                    
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue
    
    # Add n_sfw column to existing DataFrame
    existing_df['n_sfw'] = existing_df['id'].map(lambda x: id_n_sfw.get(x, 0))
    
    # Write updated summary (preserve all existing columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(existing_df, preserve_index=False)
    pq.write_table(table, output_path.as_posix(), compression="snappy")
    
    print(f"Updated ID summary written to: {output_path}")
    print(f"Total IDs: {len(existing_df)}")
    print(f"IDs with SFW images: {(existing_df['n_sfw'] > 0).sum()}")
    print(f"Total SFW images: {existing_df['n_sfw'].sum()}")


def add_faces_column_to_id_summary(manifest_dir: Path, id_summary_path: Path, output_path: Path):
    """Add n_with_faces column to existing ID summary by reading Parquet files."""
    # Read existing ID summary
    print(f"Reading existing ID summary: {id_summary_path}")
    existing_table = pq.read_table(id_summary_path)
    existing_df = existing_table.to_pandas()

    # Initialize with-faces counts
    id_n_with_faces = defaultdict(int)

    # Process all manifest files
    print("Computing with-faces counts from Parquet files...")
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))

    for _, manifest_file in enumerate(manifest_files):
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()

            # Count images per ID that are ok and have detected faces
            with_faces_df = df[df['ok'] & (df['num_faces'] > 0)]

            for id in with_faces_df['id']:
                id_n_with_faces[id] += 1

        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue

    # Add n_with_faces column to existing DataFrame
    existing_df['n_with_faces'] = existing_df['id'].map(lambda x: id_n_with_faces.get(x, 0))

    # Write updated summary (preserve all existing columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(existing_df, preserve_index=False)
    pq.write_table(table, output_path.as_posix(), compression="snappy")

    print(f"Updated ID summary written to: {output_path}")
    print(f"Total IDs: {len(existing_df)}")
    print(f"IDs with faces: {(existing_df['n_with_faces'] > 0).sum()}")
    print(f"Total images with faces: {existing_df['n_with_faces'].sum()}")


def walk_id_dirs(metadata_dir: Path) -> Iterable[str]:
    "Yield manifest files under metadata directory."
    for entry in sorted(metadata_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith('manifest-'):
            yield entry

def inspect_parquet(parquet_path: str) -> int:
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    return df

def inspect_id_summary(parquet_path: str) -> Tuple[int, int]:
    print(f"=== ID Summary: {parquet_path} ===")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    #print(df['n_sfw'].sum(), df['n_with_faces'].sum())
    return df

def inspect_manifests(manifest_dir: Path) -> Tuple[int, int]:
    print(f"=== Manifests: {manifest_dir} ===")
    #total_rows_num_faces_1 = 0
    #for manifest_file in walk_id_dirs(manifest_dir):
    #    table = pq.read_table(manifest_file)
    #    df = table.to_pandas()
    #    df = df[df['num_faces'] == 1]
    #    total_rows_num_faces_1 += len(df)
    #print(list(df))
    #print(f"Total rows with num_faces == 1: {total_rows_num_faces_1}")
    return

def count_not_ok_in_manifests(manifest_dir: Path) -> Tuple[int, int, int]:
    """Return (num_files, total_rows, not_ok_rows) across manifest-*.parquet in a directory."""
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    total_rows = 0
    not_ok_rows = 0
    for manifest_file in manifest_files:
        try:
            table = pq.read_table(manifest_file)
            df = table.to_pandas()
            total_rows += len(df)
            if 'ok' in df.columns:
                not_ok_rows += (df['ok'] == False).sum()
            else:
                print(f"Warning: 'ok' column missing in {manifest_file}")
        except Exception as e:
            print(f"Warning: Could not process {manifest_file}: {e}")
            continue
    return len(manifest_files), total_rows, not_ok_rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add n_sfw column to ID summary")
    parser.add_argument("--manifest-dir", help="Directory containing manifest-*.parquet files")
    parser.add_argument("--id-summary", help="Existing id_summary.parquet file")
    parser.add_argument("--count-not-ok", action="store_true", help="Count rows with ok == False across manifests and exit")
    parser.add_argument("--add-n-with-faces", action="store_true", help="Add n_with_faces column to id summary by scanning manifests")
    parser.add_argument("--output", help="Path to write updated id_summary.parquet (defaults to <manifest-dir>/id_summary.parquet)")
    parser.add_argument("--check-face-sfw-metadata-correctness", action="store_true", help="Check if the face_sfw_metadata is correct")
    args = parser.parse_args()
    
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else None
    id_summary_path = Path(args.id_summary) if args.id_summary else None
    output_path = Path(args.output) if getattr(args, "output", None) else (manifest_dir / "id_summary.parquet" if manifest_dir else id_summary_path)

    if args.count_not_ok:
        if not manifest_dir:
            print("Error: --manifest-dir is required when using --count-not-ok")
            raise SystemExit(2)
        num_files, total_rows, not_ok_rows = count_not_ok_in_manifests(manifest_dir)
        print(f"Manifest files: {num_files}")
        print(f"Total rows: {total_rows}")
        print(f"ok == False rows: {not_ok_rows}")
        raise SystemExit(0)

    if args.add_n_with_faces:
        if not manifest_dir or not id_summary_path:
            print("Error: --manifest-dir and --id-summary are required when using --add-n-with-faces")
            raise SystemExit(2)
        add_faces_column_to_id_summary(manifest_dir, id_summary_path, output_path)
        raise SystemExit(0)

    if args.check_face_sfw_metadata_correctness:
        total_rows, total_faces_images, total_faces_images_in_summary = check_face_sfw_metadata_correctness(id_summary_path, manifest_dir)
        print(f"Total rows: {total_rows}")
        print(f"Total faces images: {total_faces_images}")
        print(f"Total faces images in summary: {total_faces_images_in_summary}")
        raise SystemExit(0)

    #total_ids, sfw_ids, sfw_images = inspect_updated_id_summary(id_summary_path)
#
    #print(f"Total IDs: {total_ids}")
    #print(f"IDs with > 1 SFW images: {sfw_ids}")
    #print(f"Total SFW images in IDs with > 1 SFW images: {sfw_images}")
#
    #total_imgs = 0
    #for manifest_file in walk_id_dirs(manifest_dir):
    #    df = inspect_parquet(manifest_file)
    #    total_imgs += len(df)
#
    #print(f"Total images: {total_imgs}")
    
    #add_sfw_column_to_id_summary(manifest_dir, id_summary_path, output_path)


    if id_summary_path:
        print(inspect_id_summary(id_summary_path))
    else:
        print(f"ID summary file not found: {id_summary_path}")

    if manifest_dir:
        inspect_manifests(manifest_dir)
    else:
        print(f"Manifest directory not found: {manifest_dir}")