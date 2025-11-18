#!/usr/bin/env bash
set -euo pipefail

# ---- Config ----
SRC="/data/github|110602490/data/flux_training_input"
DST="/storage/dataset_input"
CHUNK_DIR="${1:-$HOME/rsync_batches/chunks_001}"   # can override with arg
LOG_DIR="$CHUNK_DIR/logs"
PARTIAL_DIR="$DST/.rsync-partial"
# ----------------

mkdir -p "$LOG_DIR" "$PARTIAL_DIR"

echo "SRC       = [$SRC]"
echo "DST       = [$DST]"
echo "CHUNK_DIR = [$CHUNK_DIR]"
echo "LOG_DIR   = [$LOG_DIR]"
echo

i=1
shopt -s nullglob
for CHUNK in "$CHUNK_DIR"/chunk_*.files.list0; do
  COUNT=$(awk -v RS='\0' 'END{print NR}' "$CHUNK")
  base="$(basename "$CHUNK" .files.list0)"
  name="rsync_$(printf '%03d' "$i")_${base}"

  echo "Launching tmux session: $name  (entries: $COUNT)"
  tmux new-session -d -s "$name" bash -lc "
    echo '[$(date +%F_%T)] Starting $name';
    echo 'Chunk file: $CHUNK';
    echo 'Entries: $COUNT';
    sudo rsync -a --from0 --files-from='$CHUNK' \
      --info=FLIST2,NAME,STATS2,PROGRESS2 --human-readable \
      --partial --partial-dir='$PARTIAL_DIR' \
      --no-owner --no-group --chown=\"$(id -un):$(id -gn)\" \
      '$SRC/' '$DST/' \
      |& tee -a '$LOG_DIR/$name.log';
    status=\${PIPESTATUS[0]}
    echo '[$(date +%F_%T)] Done $name (rsync exit='\$status')';
    exit \$status
  "

  i=$((i+1))
done

if (( i == 1 )); then
  echo "No chunk files found in: $CHUNK_DIR (expected: chunk_*.files.list0)" >&2
  exit 2
fi

echo
echo "Launched $((i-1)) tmux sessions."
echo "Tips:"
echo "  tmux ls"
echo "  tmux attach -t rsync_001_chunk_...   # to watch one"
echo "  tail -f '$LOG_DIR'/rsync_*.log       # to follow logs"
