from __future__ import annotations

# ----------------------- LIMIT CPU THREAD OVER-SUBSCRIPTION -------------------
# Set BEFORE importing numpy/torch/transformers to ensure the caps are respected
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# ------------------------------------------------------------------------------

import argparse
import hashlib
import io
import queue
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
import imagehash

import torch
from transformers import pipeline
from datasets import Dataset  # (kept; not used here but retained for parity)

# Torch CPU thread caps (also helps when tensors/copies use CPU)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

MIN_SIDE = 512
MAX_SIDE = 1024

ImageFile.LOAD_TRUNCATED_IMAGES = True
register_heif_opener()

# ============================== SQLite RESUME DB ===============================
def db_connect(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    parent = db_path.parent if db_path.parent.as_posix() not in ("", ".") else Path.cwd()
    parent.mkdir(parents=True, exist_ok=True)

    # check_same_thread=False so we may write from the GPU thread too (guarded by a lock)
    conn = sqlite3.connect(db_path.as_posix(), timeout=30, isolation_level=None, check_same_thread=False)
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
        updated_at INTEGER NOT NULL
    );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_processed_updated_at ON processed(updated_at);")
    return conn

def db_get_processed(conn: sqlite3.Connection, path: Path, size: int, mtime: int) -> Optional[Tuple]:
    cur = conn.execute("SELECT path, size, mtime, ok FROM processed WHERE path = ?;", (path.as_posix(),))
    row = cur.fetchone()
    if not row:
        return None
    _, sz, mt, ok = row
    if sz == size and mt == mtime and ok == 1:
        return row
    return None

class DBBulkUpserter:
    """Buffer upserts and commit them in batches to reduce fsyncs."""
    SQL = """
        INSERT INTO processed(path, size, mtime, sha256, ok, updated_at)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(path) DO UPDATE SET
            size=excluded.size,
            mtime=excluded.mtime,
            sha256=excluded.sha256,
            ok=excluded.ok,
            updated_at=excluded.updated_at;
    """
    def __init__(self, conn: sqlite3.Connection, batch_size: int = 1000):
        self.conn = conn
        self.batch_size = batch_size
        self.buf: List[Tuple[str, int, int, str, int, int]] = []
        self.lock = threading.Lock()

    def upsert(self, path: Path, size: int, mtime: int, sha256: str, ok: bool):
        with self.lock:
            self.buf.append((path.as_posix(), int(size), int(mtime), sha256, 1 if ok else 0, int(time.time())))
            if len(self.buf) >= self.batch_size:
                self._flush_locked()

    def flush(self):
        with self.lock:
            self._flush_locked()

    def _flush_locked(self):
        if not self.buf:
            return
        self.conn.execute("BEGIN;")
        self.conn.executemany(self.SQL, self.buf)
        self.conn.execute("COMMIT;")
        self.buf.clear()

# ============================== UTILITIES =====================================
def _natural_key(s: str):
    _num_re = re.compile(r'(\d+)')
    return [int(t) if t.isdigit() else t.lower() for t in _num_re.split(s)]

def walk_id_dirs(root: Path, exts=('.jpg', '.jpeg', '.png', '.gif', '.heic', '.heics', '.avif', '.avifs',
                                   '.heif', '.bmp', '.tiff', '.webp', '.svg')
                ) -> Iterable[Tuple[str, List[Path]]]:
    """Yield (id_name, sorted_image_paths) for each ID directory directly under --root."""
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        id_name = entry.name
        files = [p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        files.sort(key=lambda p: _natural_key(p.name))
        if files:
            yield id_name, files

def load_nsfw_pipe(device: int):
    # Keep constructor light; we pass batch_size at call-time
    return pipeline("image-classification", model="Falconsai/nsfw_image_detection", device=device)

def nsfw_scores_from_pipeline(nsfw_pipe, pil_images: List[Image.Image], batch_size: int) -> List[Optional[float]]:
    try:
        t0 = time.time()
        results = nsfw_pipe(pil_images, batch_size=batch_size)  # <-- correct place for batch_size
        print(f"[NSFW] Pipeline returned {len(results)} results in {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"[NSFW] Pipeline error: {e}")
        return [None] * len(pil_images)

    out: List[Optional[float]] = []
    for res in results:
        try:
            nsfw_item = next(item for item in res if item["label"].lower() == "nsfw")
            out.append(float(nsfw_item["score"]))
        except (StopIteration, TypeError, KeyError):
            out.append(None)
    return out

def decode_image_from_bytes(data: bytes) -> Tuple[Image.Image, str, Tuple[int, int]]:
    """Decode + normalize to RGB, exif-transpose, and bound max side."""
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format or ""
        orig_w, orig_h = im.size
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

        im.load()  # fully decode
    return im, fmt, (orig_w, orig_h)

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

def read_bytes_and_sha256(path: Path, chunk_size: int = 1 << 20) -> Tuple[bytes, str]:
    """Read file once: compute sha256 while buffering bytes."""
    h = hashlib.sha256()
    bufs: List[bytes] = []
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
            bufs.append(chunk)
    data = b"".join(bufs)
    return data, h.hexdigest()

# ============================== PARQUET WRITER ================================
def make_schema() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("image_index", pa.int32()),   # stable index within id
        pa.field("image_path", pa.string()),   # RELATIVE path like "123/img1.jpg"
        pa.field("format", pa.string()),
        pa.field("file_size", pa.int64()),
        pa.field("sha256", pa.string()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("aspect_ratio", pa.float32()),
        pa.field("phash", pa.string(), nullable=True),
        pa.field("nsfw_score", pa.float32(), nullable=True),
        pa.field("ok", pa.bool_()),
        pa.field("error", pa.string(), nullable=True),
    ])

class ParquetShardWriter:
    def __init__(self, out_dir: Path, shard_rows: int = 100_000, row_group_rows: int = 10_000,
                 compression: str = "snappy"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.schema = make_schema()
        self.shard_rows = shard_rows
        self.row_group_rows = row_group_rows
        self.compression = compression

        self.shard_idx = 0
        self.rows_in_shard = 0
        self.row_group_buf: List[Dict] = []
        self.writer: Optional[pq.ParquetWriter] = None
        self.tmp_path: Optional[Path] = None

        self._open_new_shard()
        self.lock = threading.Lock()  # guard for cross-thread writes

    def _open_new_shard(self):
        self.rows_in_shard = 0
        self.row_group_buf.clear()
        self.tmp_path = self.out_dir / f"manifest-{self.shard_idx:05d}.parquet.tmp"
        self.writer = pq.ParquetWriter(self.tmp_path.as_posix(), self.schema, compression=self.compression)

    def _write_row_group(self, rows: List[Dict]):
        table = pa.Table.from_pylist(rows, schema=self.schema)
        self.writer.write_table(table, row_group_size=len(rows))
        self.rows_in_shard += len(rows)

    def _finalize_current_shard(self, write_partial: bool):
        if write_partial and self.row_group_buf:
            self._write_row_group(self.row_group_buf)
            self.row_group_buf = []

        if self.writer is not None:
            self.writer.close()
            self.writer = None

        if self.tmp_path is not None:
            if self.rows_in_shard > 0:
                final_path = self.out_dir / f"manifest-{self.shard_idx:05d}.parquet"
                self.tmp_path.replace(final_path)
                print(f"[shard {self.shard_idx:05d}] wrote {self.rows_in_shard} rows → {final_path.name}")
                self.shard_idx += 1
            else:
                try:
                    self.tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.tmp_path = None
            self.rows_in_shard = 0

    def write_row(self, row: Dict):
        """Thread-safe: buffer → write group if full (rotate if needed) → rotate if exact."""
        with self.lock:
            self.row_group_buf.append(row)
            if len(self.row_group_buf) == self.row_group_rows:
                if self.rows_in_shard + self.row_group_rows > self.shard_rows:
                    self._finalize_current_shard(write_partial=False)
                    self._open_new_shard()
                self._write_row_group(self.row_group_buf)
                self.row_group_buf = []
                if self.rows_in_shard >= self.shard_rows:
                    self._finalize_current_shard(write_partial=False)
                    self._open_new_shard()

    def close(self):
        with self.lock:
            self._finalize_current_shard(write_partial=True)

# ============================== SUMMARY (RESUME-SAFE) =========================
def write_id_summary_from_db(conn: sqlite3.Connection, root: Path, out_path: Path, check_exists: bool = False):
    root = root.resolve()
    id_n_images: Dict[str, int] = {}
    id_n_ok: Dict[str, int] = {}

    cur = conn.cursor()
    cur.execute("SELECT path, ok FROM processed;")
    BATCH = 100_000
    while True:
        rows = cur.fetchmany(BATCH)
        if not rows:
            break
        for p_str, ok in rows:
            abs_path = Path(p_str)
            try:
                rel = abs_path.resolve().relative_to(root)
            except Exception:
                continue  # skip files not under root
            if not rel.parts:
                continue
            if check_exists and not abs_path.exists():
                continue
            id_str = rel.parts[0]
            id_n_images[id_str] = id_n_images.get(id_str, 0) + 1
            if ok:
                id_n_ok[id_str] = id_n_ok.get(id_str, 0) + 1

    rows_py = [{"id": i, "n_images": int(id_n_images.get(i, 0)), "n_ok": int(id_n_ok.get(i, 0))}
               for i in sorted(id_n_images.keys())]
    schema = pa.schema([pa.field("id", pa.string()),
                        pa.field("n_images", pa.int32()),
                        pa.field("n_ok", pa.int32())])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows_py, schema=schema), out_path.as_posix(), compression="snappy")
    print(f"Wrote ID summary → {out_path} ({len(rows_py)} ids)")

# ============================== IMAGE LOAD + METRICS (THREAD TASK) ============
def load_and_analyze_image(path: Path, min_side: int = MIN_SIDE) -> Tuple[Dict, Optional[Image.Image]]:
    """Single-pass read (sha256) → decode → validate → phash → return row + in-memory PIL image."""
    rec: Dict = {
        "id": "",  # to be filled by caller
        "image_index": 0,  # to be filled by caller
        "image_path": path,
        "format": "",
        "file_size": 0,
        "sha256": "",
        "width": 0,
        "height": 0,
        "aspect_ratio": 0.0,
        "phash": None,
        "nsfw_score": None,
        "ok": False,
        "error": None,
    }
    try:
        st = path.stat()
        rec["file_size"] = int(st.st_size)

        # Read once, compute sha256 while buffering
        data, digest = read_bytes_and_sha256(path)
        rec["sha256"] = digest

        # Decode & normalize
        im, fmt, (orig_w, orig_h) = decode_image_from_bytes(data)
        rec["format"] = fmt
        width, height = orig_w, orig_h
        rec["width"] = int(width)
        rec["height"] = int(height)
        rec["aspect_ratio"] = float(width / height) if height else 0.0

        # Size validation
        if min(width, height) < min_side:
            rec["ok"] = False
            rec["error"] = "image too small"
            return rec, None

        # Perceptual hash
        ph = str(imagehash.phash(im))
        rec["phash"] = ph
        rec["ok"] = True
        return rec, im

    except UnidentifiedImageError:
        rec["ok"] = False
        rec["error"] = "unidentified image"
        return rec, None
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"failed to load image: {type(e).__name__}"
        return rec, None

# ============================== ORCHESTRATION =================================
def run(root: Path, out_dir: Path, workers: int, shard_rows: int, row_group_rows: int,
        resume_db: Path, force_recheck: bool, max_ids: Optional[int],
        summary_out: Optional[Path], summary_check_exists: bool,
        nsfw: bool = False, nsfw_device: int = 0, nsfw_batch_size: int = 256,
        gpu_flush_interval_s: float = 0.25):
    """
    workers: number of image-decode threads (PIL releases GIL; 4-16 is usually best)
    nsfw_batch_size: per-call batch size for the Transformers pipeline
    """

    root = Path(root).resolve()
    out_dir = Path(out_dir)
    resume_db = Path(resume_db)
    if summary_out is None:
        summary_out = out_dir / "id_summary.parquet"

    # Clean stale temp files
    for f in out_dir.glob("*.parquet.tmp"):
        try:
            f.unlink()
            print(f"Removed stale temp file {f}")
        except Exception as e:
            print(f"Warning: could not remove {f}: {e}")

    # IO / output
    conn = db_connect(resume_db)
    db_upserter = DBBulkUpserter(conn, batch_size=2000)
    writer = ParquetShardWriter(out_dir, shard_rows=shard_rows, row_group_rows=row_group_rows, compression="snappy")

    # Counters
    submitted = 0
    completed = 0
    skipped = 0
    last_progress_print = 0
    t_start = time.time()

    # NSFW GPU pipeline + communication
    nsfw_pipe = load_nsfw_pipe(device=nsfw_device) if nsfw else None
    gpu_queue: "queue.Queue[Optional[Tuple[Dict, Image.Image]]]" = \
    queue.Queue(maxsize=max(4, nsfw_batch_size * 4))
    
    # CPU batch timing
    cpu_batch_start = None
    cpu_batch_count = 0

    def write_and_record(rec: Dict):
        """Thread-safe write to Parquet + buffered DB upsert."""
        nonlocal completed, last_progress_print
        abs_path = Path(rec["image_path"])
        rec_to_write = dict(rec)
        rec_to_write["image_path"] = abs_path.relative_to(root).as_posix()

        writer.write_row(rec_to_write)

        # Upsert resume info
        try:
            st = abs_path.stat()
            db_upserter.upsert(abs_path, st.st_size, int(st.st_mtime), rec.get("sha256", ""), bool(rec.get("ok", False)))
        except FileNotFoundError:
            db_upserter.upsert(abs_path, rec.get("file_size", 0), 0, rec.get("sha256", ""), bool(rec.get("ok", False)))
        completed += 1
        
        # Print progress every 5,000 completed images
        if completed - last_progress_print >= 5000:
            elapsed = time.time() - t_start
            rate = completed / elapsed if elapsed > 0 else 0
            print(f"[PROGRESS] Completed {completed:,} images in {elapsed:.1f}s ({rate:.1f} img/s)")
            last_progress_print = completed

    stop_gpu = threading.Event()

    def gpu_worker():
        """Fixed-size GPU batches: only flush on full batches; final tail on sentinel."""
        if not nsfw or nsfw_pipe is None:
            return

        batch_images: List[Image.Image] = []
        batch_records: List[Dict] = []
        batches = 0
        total = 0

        def flush():
            nonlocal batches, total, batch_images, batch_records
            if not batch_images:
                return
            scores = nsfw_scores_from_pipeline(nsfw_pipe, batch_images, nsfw_batch_size)
            for rec, score in zip(batch_records, scores):
                rec["nsfw_score"] = score
                if score is None and not rec.get("error"):
                    rec["error"] = "nsfw score cannot be calculated"
                write_and_record(rec)
            total += len(batch_images)
            batches += 1
            batch_images.clear()
            batch_records.clear()

        # Block for items; no time-based partial flushes.
        while True:
            item = gpu_queue.get()  # blocks until an item is available
            if item is None:
                # End-of-stream: process whatever is left (may be < nsfw_batch_size)
                flush()
                break

            rec, im = item
            batch_images.append(im) 
            batch_records.append(rec)

            if len(batch_images) == nsfw_batch_size:
                flush()

        print(f"[NSFW] Done. Processed {total} images in {batches} batches.")

    gpu_thread = None
    if nsfw and nsfw_pipe is not None:
        gpu_thread = threading.Thread(target=gpu_worker, name="gpu-worker", daemon=True)
        gpu_thread.start()

    # -------------------- MAIN PRODUCER (THREAD POOL FOR DECODE) ----------------
    inflight_limit = max(4, workers * 2)  # keep queues bounded; avoid over-stressing I/O
    tpool = ThreadPoolExecutor(max_workers=workers)
    inflight: Dict = {}

    def image_tasks():
        nonlocal skipped
        ids_seen = 0
        for id_name, files in walk_id_dirs(root):
            if max_ids is not None and ids_seen >= max_ids:
                break
            ids_seen += 1
            for image_index, p in enumerate(files):
                st = p.stat()
                if not force_recheck:
                    if db_get_processed(conn, p, st.st_size, int(st.st_mtime)) is not None:
                        skipped += 1
                        continue
                yield (p, id_name, image_index)

    tasks_iter = image_tasks()

    def submit_until_full():
        nonlocal submitted
        while len(inflight) < inflight_limit:
            try:
                p, id_name, image_index = next(tasks_iter)
            except StopIteration:
                break
            fut = tpool.submit(load_and_analyze_image, p)
            inflight[fut] = (p, id_name, image_index)
            submitted += 1

    submit_until_full()
    while inflight:
        done, _ = wait(list(inflight.keys()), return_when=FIRST_COMPLETED)
        for fut in done:
            p, id_name, image_index = inflight.pop(fut)
            rec, im = fut.result()
            rec["id"] = id_name
            rec["image_index"] = int(image_index)

            if rec.get("ok", False):
                if nsfw and nsfw_pipe is not None and im is not None:
                    # Track CPU batch timing for NSFW processing
                    if cpu_batch_start is None:
                        cpu_batch_start = time.time()
                        cpu_batch_count = 0
                    
                    cpu_batch_count += 1
                    
                    # Hand to GPU thread
                    im_224 = resize_shortest(im, 224)  # 224 is the input size for the NSFW pipeline
                    gpu_queue.put((rec, im_224))
                    
                    # Print timing when batch is ready
                    if cpu_batch_count >= nsfw_batch_size:
                        elapsed = time.time() - cpu_batch_start
                        rate = cpu_batch_count / elapsed if elapsed > 0 else 0
                        print(f"[CPU_BATCH] Prepared {cpu_batch_count} images for NSFW in {elapsed:.2f}s ({rate:.1f} img/s)")
                        cpu_batch_start = time.time()
                        cpu_batch_count = 0
                else:
                    # CPU-only path
                    write_and_record(rec)
            else:
                # Failed load / too small — record now
                write_and_record(rec)

        # Drain partial GPU results by time in gpu thread; just keep feeding producer
        submit_until_full()

    # No more items; tell GPU to finish, then wait
    if nsfw and nsfw_pipe is not None and gpu_thread is not None:
        stop_gpu.set()
        gpu_queue.put(None)  # sentinel
        gpu_thread.join()

    # Finalize outputs
    tpool.shutdown(wait=True)
    writer.close()
    db_upserter.flush()
    write_id_summary_from_db(conn, root, Path(summary_out), check_exists=summary_check_exists)
    conn.close()

    elapsed = time.time() - t_start
    print(f"\nDone. Processed {completed}, Skipped {skipped}, Submitted {submitted} in {elapsed:.1f}s.")

# ============================== CLI ===========================================
def parse_args():
    import os  # for cpu_count default
    ap = argparse.ArgumentParser(description="Fast CPU metrics + optional GPU NSFW scoring to Parquet with resumable SQLite.")
    ap.add_argument("--root", required=True, help="Root directory that contains ID folders (the '.../id/' directory).")
    ap.add_argument("--out", default="metadata", help="Output directory for Parquet shards.")
    # Use a conservative default; 8–16 threads usually best for NVMe
    ap.add_argument("--workers", type=int, default=min((os.cpu_count() or 8), 16),
                    help="Number of image-decode worker threads (default=min(CPU,16)).")
    ap.add_argument("--shard-rows", type=int, default=100_000, help="Rows per Parquet shard (default 100k).")
    ap.add_argument("--row-group-rows", type=int, default=10_000, help="Rows per row group (default 10k).")
    ap.add_argument("--resume-db", default=None, help="Path to SQLite DB for resumable progress (default: <out>/resume.db).")
    ap.add_argument("--force-recheck", action="store_true",
                    help="Ignore resume DB and reprocess everything (DB will be updated).")
    ap.add_argument("--max-ids", type=int, default=None,
                    help="Process at most this many ID folders.")
    ap.add_argument("--summary-out", default=None,
                    help="Path to write id_summary.parquet (default: <out>/id_summary.parquet)")
    ap.add_argument("--summary-check-exists", action="store_true",
                    help="When writing id_summary, ignore DB rows whose files no longer exist.")

    ap.add_argument("--nsfw", action="store_true", default=True,
                    help="Enable NSFW scoring using a GPU-backed HuggingFace pipeline.")
    ap.add_argument("--nsfw-device", type=int, default=0,
                    help="Device index for NSFW pipeline (-1 for CPU, 0 for CUDA:0, etc.).")
    # Right-sized default to balance latency/memory; pass per-call
    ap.add_argument("--nsfw-batch-size", type=int, default=512,
                    help="Batch size for NSFW pipeline call.")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # Set default resume_db path to be in the out directory
    if args.resume_db is None:
        args.resume_db = Path(args.out) / "resume.db"

    run(
        Path(args.root),
        Path(args.out),
        int(args.workers),
        int(args.shard_rows),
        int(args.row_group_rows),
        Path(args.resume_db),
        bool(args.force_recheck),
        args.max_ids,
        Path(args.summary_out) if args.summary_out else None,
        bool(args.summary_check_exists),
        bool(args.nsfw),
        int(args.nsfw_device),
        int(args.nsfw_batch_size),
    )
