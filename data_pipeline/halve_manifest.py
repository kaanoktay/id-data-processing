"""Extract the first half of a manifest parquet into a separate file."""

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save the first half of manifest-<idx>.parquet to a new file",
    )
    parser.add_argument(
        "--idx",
        type=int,
        default=2,
        help="Manifest index (e.g., 0 for manifest-000.parquet)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("half_manifest/"),
        help="Directory where the half manifest will be written",
    )
    return parser.parse_args()


def manifest_path(manifest_dir: Path, idx: int) -> Path:
    return manifest_dir / f"manifest-{idx:03d}.parquet"


def main() -> None:
    manifest_dir = Path("/home/ubuntu/data_pipeline/high_quality_metadata")
    args = parse_args()
    src = manifest_path(manifest_dir, args.idx)
    if not src.exists():
        raise FileNotFoundError(f"Manifest file not found: {src}")

    df = pd.read_parquet(src)
    half = len(df) // 2
    dst_dir = args.output_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{src.stem}-half.parquet"

    df.iloc[:half].to_parquet(dst, index=False, row_group_size=10000)
    print(f"Wrote {half} rows to {dst}")


if __name__ == "__main__":
    main()
