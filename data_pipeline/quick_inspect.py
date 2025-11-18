import pyarrow.parquet as pq
from pathlib import Path
import numpy as np

def check_single_face_sfw_metadata_correctness(id_summary_path: Path, manifest_dir: Path):
    """Check if the id_summary.parquet is correct."""
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()

    total_rows = 0
    total_single_face_images = 0
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    for manifest_file in manifest_files:
        table = pq.read_table(manifest_file)
        df = table.to_pandas()
        ok_df = df[df['ok'] & (df['num_faces'] == 1)]
        total_rows += len(df)
        total_single_face_images += len(ok_df)
    
    total_single_face_images_in_summary = id_summary_df['n_single_face'].sum()
    total_single_face_ids_in_summary = len(id_summary_df[id_summary_df['n_single_face'] > 1])
    total_ids_in_summary = len(id_summary_df)

    return total_rows, total_single_face_images, total_single_face_images_in_summary, total_single_face_ids_in_summary, total_ids_in_summary

def check_ids_with_medium_number_of_faces(id_summary_path: Path):
    """Check if the id_summary.parquet is correct."""
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()
    # The original code is wrong because the & operator has higher precedence than comparison operators,
    # so the expression is parsed incorrectly. In pandas, you must use parentheses around each comparison:
    filtered = id_summary_df[(id_summary_df['n_single_face'] > 5) & (id_summary_df['n_single_face'] < 101)]
    print(filtered['n_single_face'].sum())
    print(len(filtered))

def order_ids_by_n_single_face(id_summary_path: Path):
    """Order ids by n_single_face."""
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()
    id_summary_df = id_summary_df.sort_values(by='n_single_face', ascending=False)
    print(id_summary_df.head(30))

def check_nsfw_scores(manifest_dir: Path, id_summary_path: Path):
    """Check if the nsfw scores are correct."""
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    num_nsfw_images = 0
    for manifest_file in manifest_files:
        table = pq.read_table(manifest_file)
        df = table.to_pandas()
        df = df[df['nsfw_score'] <= 0.8]
        num_nsfw_images += len(df)
    print(f"Number of sfw images: {num_nsfw_images}")

    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()
    print(id_summary_df['n_images'].sum())
    filtered = id_summary_df[id_summary_df['n_images'] > 1]
    print(filtered['n_images'].sum())

def check_manifest_faces(manifest_dir: Path):
    """Check if the manifest is healthy."""
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    manifest_file = manifest_files[0]
    table = pq.read_table(manifest_file)
    df = table.to_pandas()
    print(df['faces'][0])

def check_faces_with_detection_score(manifest_dir: Path, threshold: float = 0.7, score_key: str = "detection_score"):
    """Count faces across manifests that have a detection score above the given threshold.

    Parameters
    ----------
    manifest_dir: Path
        Directory containing manifest-*.parquet files.
    threshold: float
        Score threshold to compare against (default 0.7).
    score_key: str
        Primary key to look up in each face dict for the detection score (default 'detection_score').

    Returns
    -------
    above_threshold: int
        Number of faces with a numeric score strictly greater than the threshold.
    total_with_score: int
        Number of faces where a numeric score was found.
    missing_score: int
        Number of faces where a numeric score could not be found.
    """
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    above_threshold = 0
    total_with_score = 0
    missing_score = 0

    alternative_score_keys = (
        "score",
        "confidence",
        "conf",
        "prob",
        "probability",
        "det_score",
    )

    for manifest_file in manifest_files:
        table = pq.read_table(manifest_file)
        df = table.to_pandas()
        if 'faces' not in df.columns:
            continue
        for faces in df['faces']:
            if faces is None:
                continue
            # Normalize container to a Python list
            if isinstance(faces, np.ndarray):
                iterable = faces.tolist()
            elif isinstance(faces, list):
                iterable = faces
            else:
                continue
            for face in iterable:
                score = None
                # Expect face to be a dict with a score field
                if isinstance(face, dict):
                    if score_key in face and isinstance(face[score_key], (int, float)):
                        score = face[score_key]
                    else:
                        # Try common alternative keys (observed manifests use 'score')
                        for alt_key in alternative_score_keys:
                            if alt_key in face and isinstance(face[alt_key], (int, float)):
                                score = face[alt_key]
                                break
                        # Try nested objects like face['det'] or face['detection']
                        if score is None:
                            for container_key in ("det", "detection"):
                                nested = face.get(container_key)
                                if isinstance(nested, dict):
                                    if score_key in nested and isinstance(nested[score_key], (int, float)):
                                        score = nested[score_key]
                                        break
                                    for alt_key in alternative_score_keys:
                                        if alt_key in nested and isinstance(nested[alt_key], (int, float)):
                                            score = nested[alt_key]
                                            break
                                if score is not None:
                                    break

                if score is None:
                    missing_score += 1
                    continue

                total_with_score += 1
                if score > threshold:
                    above_threshold += 1

    percent = (above_threshold / total_with_score * 100.0) if total_with_score else 0.0
    print(
        f"Faces with detection score > {threshold}: {above_threshold} / {total_with_score} "
        f"({percent:.2f}%). Missing score on {missing_score} faces."
    )
    return above_threshold, total_with_score, missing_score

def check_num_images(manifest_dir: Path, id_summary_path: Path):
    """Check if the number of images is correct."""
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    total_images = 0
    for manifest_file in manifest_files:
        table = pq.read_table(manifest_file)
        df = table.to_pandas()
        total_images += len(df)
        print(f"Total images in {manifest_file.name}: {len(df)}")
    print(f"Total images: {total_images}")
    table = pq.read_table(id_summary_path)
    id_summary_df = table.to_pandas()
    print(f"Total images in summary: {id_summary_df['n_images'].sum()}")
    print(f"Total ids in summary: {len(id_summary_df)}")

def check_sample_from_manifest(manifest_dir: Path):
    """Check if the sample from manifest is correct."""
    manifest_files = sorted(manifest_dir.glob("manifest-*.parquet"))
    manifest_file = manifest_files[0]
    table = pq.read_table(manifest_file)
    df = table.to_pandas()
    df = df[["image_path", "height", "width"]]
    print(df.head(10))

if __name__ == "__main__":
    id_summary_path = Path("/home/ubuntu/data_pipeline/high_quality_metadata/id_summary.parquet")
    manifest_dir = Path("/home/ubuntu/data_pipeline/high_quality_metadata")
    #total_rows, total_single_face_images, total_single_face_images_in_summary, total_single_face_ids_in_summary, total_ids_in_summary = check_single_face_sfw_metadata_correctness(id_summary_path, manifest_dir)
    #print(f"Total rows: {total_rows}")
    #print(f"Total single face images: {total_single_face_images}")
    #print(f"Total single face images in summary: {total_single_face_images_in_summary}")
    #print(f"Total single face IDs in summary: {total_single_face_ids_in_summary}")
    #print(f"Total IDs in summary: {total_ids_in_summary}")
    #check_ids_with_medium_number_of_faces(id_summary_path)
    #check_nsfw_scores(manifest_dir, id_summary_path)
    #check_faces_with_detection_score(manifest_dir, threshold=0.5)
    #check_num_images(manifest_dir, id_summary_path)
    #check_manifest_faces(manifest_dir)
    check_sample_from_manifest(manifest_dir)
    #order_ids_by_n_single_face(id_summary_path)