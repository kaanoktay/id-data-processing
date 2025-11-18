#!/usr/bin/env python3
from __future__ import annotations
import argparse, time, sqlite3, os, io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
import numpy as np
import cv2
import pyarrow as pa
import pyarrow.parquet as pq
import threading
from PIL import Image, ImageOps, ImageFile
from insightface.app import FaceAnalysis
from pillow_heif import register_heif_opener

ImageFile.LOAD_TRUNCATED_IMAGES = True
# Disable ORT CUDA graphs to avoid stream capture issues
os.environ.setdefault("ORT_DISABLE_CUDA_GRAPHS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
register_heif_opener()

MAX_SIDE = 640
_init_lock = threading.Lock()

# ============================== SQLite RESUME DB ===============================
def db_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path.as_posix(), timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS processed (
        path TEXT PRIMARY KEY,
        size INTEGER NOT NULL,
        mtime INTEGER NOT NULL,
        sha256 TEXT,
        ok INTEGER NOT NULL,
        num_faces INTEGER DEFAULT 0,
        updated_at INTEGER NOT NULL
    );
    """)
    # migration: add num_faces if missing
    try:
        conn.execute("ALTER TABLE processed ADD COLUMN num_faces INTEGER DEFAULT 0;")
    except sqlite3.OperationalError:
        pass
    return conn

def db_upsert_result(conn: sqlite3.Connection, path: Path, size: int, mtime: int,
                     ok: bool, num_faces: int = 0):
    # Preserve old sha256 if present
    cur = conn.execute("SELECT sha256 FROM processed WHERE path = ?;", (path.as_posix(),))
    row = cur.fetchone()
    sha256_val = row[0] if row and row[0] else ""

    conn.execute("""
    INSERT INTO processed(path, size, mtime, sha256, ok, updated_at, num_faces)
    VALUES(?,?,?,?,?,?,?)
    ON CONFLICT(path) DO UPDATE SET
        size=excluded.size,
        mtime=excluded.mtime,
        sha256=excluded.sha256,
        ok=excluded.ok,
        updated_at=excluded.updated_at,
        num_faces=excluded.num_faces;
    """, (path.as_posix(),
          size,
          mtime,
          sha256_val,
          1 if ok else 0,
          int(time.time()),    # updated_at
          num_faces))          # num_faces

def db_get_processed(conn: Optional[sqlite3.Connection], path: Path, size: int, mtime: int) -> bool:
    """Return True if DB has ok==1 for this path with matching size/mtime."""
    if conn is None:
        return False
    try:
        cur = conn.execute("SELECT size, mtime, ok FROM processed WHERE path = ?;", (path.as_posix(),))
        row = cur.fetchone()
        if not row:
            return False
        sz, mt, ok = row
        return (int(sz) == int(size)) and (int(mt) == int(mtime)) and (int(ok) == 1)
    except Exception:
        return False

# ============================== UTILITIES =====================================
def decode_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode bytes to BGR uint8 ndarray with EXIF orientation, alpha-to-white, and resize."""
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)

        # Normalize to 3-channel RGB (alpha -> white)
        if ("A" in im.getbands()) or (im.mode == "P" and "transparency" in im.info):
            im_rgba = im.convert("RGBA")
            bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im_rgba).convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")

        # Limit size
        im = resize_shortest(im, MAX_SIDE)

        # Fully decode and convert to BGR ndarray
        im.load()
        rgb = np.asarray(im, dtype=np.uint8)
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)

    return bgr

def resize_shortest(im: Image.Image, target: int) -> Image.Image:
    """Resize so that the shortest side == target, keep aspect ratio."""
    w, h = im.size
    if w <= h:
        new_w = target
        new_h = round(h * target / w)
    else:
        new_h = target
        new_w = round(w * target / h)
    return im.resize((new_w, new_h), Image.BILINEAR)

# ============================== GPU MODELS ====================================
def load_face_app(device: int, det_size: Tuple[int, int] = (640, 640), pack: str = "antelopev2") -> FaceAnalysis:
    """
    Create a FaceAnalysis app with CUDA provider options that avoid concurrent
    cuDNN exhaustive search and serialize initialization + warm-up to prevent
    CUDA stream-capture errors under parallel session startup.
    """
    if device >= 0:
        cuda_opts = {
            "device_id": device,
            # Back to the fastest choice; init is serialized so it's safe:
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": 1,
            "enable_cuda_graph": 0,
            # Unified stream off for perf in single-app runs:
            "use_ep_level_unified_stream": 0,
            # keep max workspace for fastest convs:
            "cudnn_conv_use_max_workspace": 1,
        }

        providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        ctx_id = device
    else:
        providers = ["CPUExecutionProvider"]
        ctx_id = -1
    # Serialize session creation + first warm-up to avoid concurrent init across threads
    with _init_lock:
        app = FaceAnalysis(name=pack, providers=providers)
        app.prepare(ctx_id=ctx_id, det_size=det_size)
        # Warm-up once to trigger kernels/algorithms outside of worker threads
        dummy = np.zeros((det_size[1], det_size[0], 3), dtype=np.uint8)
        _ = app.get(dummy)
    return app

def faces_pa_type() -> pa.DataType:
    return pa.list_(pa.struct([
        pa.field("x1", pa.int32()),
        pa.field("y1", pa.int32()),
        pa.field("x2", pa.int32()),
        pa.field("y2", pa.int32()),
        pa.field("landmarks_5", pa.list_(pa.struct([
            pa.field("x", pa.float32()),
            pa.field("y", pa.float32()),
        ]))),
        pa.field("embedding", pa.list_(pa.float32()), nullable=True),
        pa.field("score", pa.float32()),
    ]))

# ============================== SUMMARY =======================================
def write_id_summary_from_db(conn: sqlite3.Connection, root: Path, out_path: Path,
                             check_exists: bool = False):
    root = root.resolve()
    id_n_images: Dict[str, int] = {}
    id_n_ok: Dict[str, int] = {}
    id_n_with_faces: Dict[str, int] = {}

    cur = conn.cursor()
    cur.execute("SELECT path, ok, num_faces FROM processed;")
    BATCH = 100_000
    while True:
        rows = cur.fetchmany(BATCH)
        if not rows:
            break
        for p_str, ok, num_faces in rows:
            abs_path = Path(p_str)
            try:
                rel = abs_path.resolve().relative_to(root)
            except Exception:
                continue
            if not rel.parts:
                continue
            if check_exists and not abs_path.exists():
                continue

            id_str = rel.parts[0]
            id_n_images[id_str] = id_n_images.get(id_str, 0) + 1
            if ok:
                id_n_ok[id_str] = id_n_ok.get(id_str, 0) + 1
            if num_faces and num_faces > 0:
                id_n_with_faces[id_str] = id_n_with_faces.get(id_str, 0) + 1

    rows_py = [{
        "id": i,
        "n_images": int(id_n_images.get(i, 0)),
        "n_ok": int(id_n_ok.get(i, 0)),
        "n_with_faces": int(id_n_with_faces.get(i, 0)),
    } for i in sorted(id_n_images.keys())]

    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("n_images", pa.int32()),
        pa.field("n_ok", pa.int32()),
        pa.field("n_with_faces", pa.int32()),
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows_py, schema=schema), out_path.as_posix(), compression="snappy")
    print(f"Wrote ID summary → {out_path} ({len(rows_py)} ids)")

# ============================== ENRICH (per shard, GPU) ========================
def enrich_shard(shard: Path, dataset_root: Path, conn: Optional[sqlite3.Connection],
                 device: int = 0,
                 det_size: Tuple[int, int] = (640, 640),
                 out_dir: Optional[Path] = None,
                 num_apps: int = 8,):
    shard = shard.resolve()
    dataset_root = dataset_root.resolve()
    pf = pq.ParquetFile(shard.as_posix())
    print(f"[enrich] {shard.name} — starting", flush=True)
    t_start = time.time()
    report_every = 1000  # rows between progress prints
    processed_ok = 0
    skipped = 0      # resume-hit skips (matches log_dataset semantics)
    failed = 0       # decode/inference failures
    last_report = 0

    existing = set(pf.schema_arrow.names)
    new_cols = {"faces", "num_faces"}

    # Resolve output destination when requested
    dest_dir: Optional[Path] = None
    dest_path: Optional[Path] = None
    if out_dir is not None:
        dest_dir = (out_dir if out_dir.is_absolute() else (dataset_root / out_dir)).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (dest_dir / shard.name)
        # If destination already enriched, skip
        if dest_path.exists():
            try:
                dest_pf = pq.ParquetFile(dest_path.as_posix())
                if set(dest_pf.schema_arrow.names) >= new_cols:
                    print(f"[skip] already present in out_dir: {dest_path.name}")
                    return
            except Exception:
                pass
        # If source already enriched, just copy to out_dir
        if new_cols.issubset(existing):
            shutil.copy2(shard.as_posix(), dest_path.as_posix())
            print(f"[copy] {shard.name} → {dest_path}")
            return
    else:
        if new_cols.issubset(existing):
            print(f"[skip] already enriched: {shard.name}")
            return

    # Choose temporary output file location (out_dir or in-place)
    if dest_path is not None:
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
    else:
        tmp = shard.with_suffix(shard.suffix + ".tmp")
    if tmp.exists():
        try: tmp.unlink()
        except Exception: pass

    # Build extended schema dynamically. If 'error' doesn't exist, add it.
    schema_fields = list(pf.schema_arrow)
    if "error" not in existing:
        schema_fields.append(pa.field("error", pa.string()))
    if "ok" not in existing:
        schema_fields.append(pa.field("ok", pa.bool_()))
    schema_fields.extend([
        pa.field("faces", faces_pa_type(), nullable=True),
        pa.field("num_faces", pa.int32()),
    ])
    extended_schema = pa.schema(schema_fields)
    writer = pq.ParquetWriter(tmp.as_posix(), schema=extended_schema, compression="snappy")

    # Initialize thread-local FaceAnalysis app per worker thread
    if num_apps is None or num_apps < 1:
        num_apps = 1
    thread_local = threading.local()
    def get_thread_app() -> FaceAnalysis:
        app = getattr(thread_local, "app", None)
        if app is None:
            thread_local.app = load_face_app(device, det_size=det_size)
            app = thread_local.app
        return app
    
    # Pre-initialize and warm-up once on the main thread to reduce contention
    # when worker threads lazily create their own thread-local instances.
    _ = get_thread_app()


    table = pf.read()
    n = len(table)
    limit = n

    img_paths = table.column("image_path").to_pylist()
    faces_col:   List[Optional[List[Dict[str, Any]]]] = [None] * n
    num_faces:   List[int] = [0] * n

    # --- NEW: pull/prepare 'error' column (will overwrite on skip) ---
    had_error_col = ("error" in existing)
    errors: List[Optional[str]] = (table.column("error").to_pylist() if had_error_col else [None] * n)
    # -----------------------------------------------------------------

    # Prepare 'ok' values: start from existing if present; otherwise presume True
    had_ok_col = ("ok" in existing)
    if had_ok_col:
        ok_initial_py = table.column("ok").to_pylist()
        ok_vals: List[bool] = [bool(x) if x is not None else False for x in ok_initial_py]
    else:
        ok_vals: List[bool] = [True] * n

    # Precompute file stats only when DB is used
    size_vals: List[int] = [0] * n
    mtime_vals: List[int] = [0] * n
    if conn is not None:
        for i in range(limit):
            p = (dataset_root / img_paths[i])
            try:
                st = p.stat()
                size_vals[i] = int(st.st_size)
                mtime_vals[i] = int(st.st_mtime)
            except Exception:
                pass

    # Worker that decodes and runs detection using a specific app index
    def process_index(i: int) -> Tuple[int, Optional[List[Dict[str, Any]]], Optional[str]]:
        p = (dataset_root / img_paths[i])
        try:
            with p.open("rb") as f:
                bgr_im = decode_image_from_bytes(f.read())
        except Exception as e:
            return i, None, f"decode_failed:{type(e).__name__}"
        try:
            app = get_thread_app()
            faces_raw = app.get(bgr_im)
            faces: List[Dict[str, Any]] = []
            for f in faces_raw:
                x1, y1, x2, y2 = [int(v) for v in f.bbox]
                kps = np.asarray(f.kps)
                lmk = [{"x": float(x), "y": float(y)} for (x, y) in kps]
                emb = getattr(f, "normed_embedding", None)
                emb_list = emb.tolist() if emb is not None else None
                score = float(getattr(f, "det_score", 1.0))
                faces.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "landmarks_5": lmk,
                    "embedding": emb_list,
                    "score": score,
                })
            return i, faces, None
        except Exception as e:
            return i, None, f"face analysis failed: {type(e).__name__}"

    max_inflight = max(4, num_apps * 4)
    with ThreadPoolExecutor(max_workers=num_apps) as ex:
        futures: List = []
        def submit_i(i: int):
            futures.append(ex.submit(process_index, i))

        # Precompute resume-skip mask using DB (when available)
        resume_skip: List[bool] = [False] * n
        if conn is not None:
            for i in range(limit):
                p = (dataset_root / img_paths[i])
                if size_vals[i] and mtime_vals[i]:
                    if db_get_processed(conn, p, size_vals[i], mtime_vals[i]):
                        resume_skip[i] = True

        for i in range(limit):
            if resume_skip[i]:
                skipped += 1
                continue
            submit_i(i)
            if len(futures) >= max_inflight:
                done = futures.pop(0)
                idx, faces, err = done.result()
                p = (dataset_root / img_paths[idx])
                if faces is None:
                    failed += 1
                    errors[idx] = err
                    ok_vals[idx] = False
                    if conn is not None:
                        try:
                            db_upsert_result(conn, p, size=size_vals[idx], mtime=mtime_vals[idx], ok=False, num_faces=0)
                        except Exception:
                            pass
                else:
                    errors[idx] = None
                    nf = len(faces)
                    num_faces[idx] = nf
                    faces_col[idx] = faces if nf > 0 else []
                    ok_vals[idx] = True
                    if conn is not None:
                        try:
                            db_upsert_result(conn, p, size=size_vals[idx], mtime=mtime_vals[idx], ok=True, num_faces=nf)
                        except Exception:
                            pass
                    processed_ok += 1
                    if processed_ok - last_report >= report_every:
                        elapsed = time.time() - t_start
                        rate = processed_ok / max(elapsed, 1e-6)
                        print(f"[enrich] {shard.name}: Processed {processed_ok} | Skipped {skipped} | Failed {failed}  ({rate:.1f} img/s)", flush=True)
                        last_report = processed_ok

        # Drain remaining futures
        for fut in futures:
            idx, faces, err = fut.result()
            p = (dataset_root / img_paths[idx])
            if faces is None:
                failed += 1
                errors[idx] = err
                ok_vals[idx] = False
                if conn is not None:
                    try:
                        db_upsert_result(conn, p, size=size_vals[idx], mtime=mtime_vals[idx], ok=False, num_faces=0)
                    except Exception:
                        pass
            else:
                errors[idx] = None
                nf = len(faces)
                num_faces[idx] = nf
                faces_col[idx] = faces if nf > 0 else []
                ok_vals[idx] = True
                if conn is not None:
                    try:
                        db_upsert_result(conn, p, size=size_vals[idx], mtime=mtime_vals[idx], ok=True, num_faces=nf)
                    except Exception:
                        pass
                processed_ok += 1
                if processed_ok - last_report >= report_every:
                    elapsed = time.time() - t_start
                    rate = processed_ok / max(elapsed, 1e-6)
                    print(f"[enrich] {shard.name}: Processed {processed_ok} | Skipped {skipped} | Failed {failed}  ({rate:.1f} img/s)", flush=True)
                    last_report = processed_ok


    faces_arr  = pa.array(faces_col, type=faces_pa_type())
    nfaces_arr = pa.array(num_faces, type=pa.int32())
    error_arr  = pa.array(errors, type=pa.string())  # <-- NEW
    # Build ok array (boolean)
    ok_arr = pa.array(ok_vals, type=pa.bool_())

    # --- NEW: replace/append 'error' BEFORE adding new GPU columns ---
    base = table
    if had_error_col:
        err_idx = base.schema.get_field_index("error")
        base = base.set_column(err_idx, "error", error_arr)
    else:
        base = base.append_column("error", error_arr)
    # ----------------------------------------------------------------

    # Replace/append 'ok' with updated values
    if had_ok_col:
        ok_idx2 = base.schema.get_field_index("ok")
        base = base.set_column(ok_idx2, "ok", ok_arr)
    else:
        base = base.append_column("ok", ok_arr)

    enriched   = (base
                  .append_column("faces", faces_arr)
                  .append_column("num_faces", nfaces_arr))

    writer.write_table(enriched, row_group_size=10_000)
    writer.close()
    # Move tmp into place (dest or in-place)
    if dest_path is not None:
        tmp.replace(dest_path)
    else:
        tmp.replace(shard)
    elapsed = time.time() - t_start
    rate = processed_ok / max(elapsed, 1e-6)
    print(f"[enrich] {shard.name} — done: Processed {processed_ok} | Skipped {skipped} | Failed {failed} in {elapsed:.1f}s  ({rate:.1f} img/s)", flush=True)


# ============================== CLI ===========================================
def main():
    ap = argparse.ArgumentParser(description="Enrich one shard with NSFW + faces + num_faces and update DB + summary.")
    ap.add_argument("--shard", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--resume-db", default=None, help="Path to resume DB (optional).")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--det-size", type=int, nargs=2, default=(640,640))
    ap.add_argument("--num-apps", type=int, default=8, help="Number of FaceAnalysis apps for parallel inference")
    ap.add_argument("--summary-out", default=None, help="Override summary path; defaults to OUT_DIR/id_summary.parquet")
    ap.add_argument("--out-dir", default="face_sfw_metadata", help="Directory to write enriched shards and summary")
    ap.add_argument("--no-summary", action="store_true", help="Skip writing id_summary.parquet (default: write it).")

    args = ap.parse_args()

    conn: Optional[sqlite3.Connection] = None
    if args.resume_db:
        conn = db_connect(Path(args.resume_db))
    out_dir = Path(args.out_dir) if args.out_dir else None
    enrich_shard(Path(args.shard), Path(args.dataset_root), conn,
                 device=args.device,
                 det_size=(args.det_size[0], args.det_size[1]),
                 out_dir=out_dir,
                 num_apps=args.num_apps)
    if (not args.no_summary) and (conn is not None):
        summary_path = Path(args.summary_out) if args.summary_out else (out_dir / "id_summary.parquet" if out_dir else Path("id_summary.parquet"))
        write_id_summary_from_db(conn, Path(args.dataset_root), summary_path)

    if conn is not None:
        conn.close()

if __name__ == "__main__":
    main()
