# ---------- config ----------
ROOT="${HOME}/rsync_batches/chunks_002"
SRC="/data/github|110602490/data/flux_training_input"
DST="/storage/dataset_input"
cd "$ROOT" || exit 1

# ---------- build *.files.list0 from *.list0 (NUL-delimited) ----------
for DIRS in "$ROOT"/*.list0; do
  [ -e "$DIRS" ] || { echo "No *.list0 files in $ROOT"; break; }
  base="$(basename "$DIRS" .list0)"
  FILES="$ROOT/${base}.files.list0"
  tmp="${FILES}.tmp"

  # Read NUL-delimited dirs, strip trailing slash, emit json+zip as NUL-delimited
  : > "$tmp"
  while IFS= read -r -d '' d; do
    d="${d%/}"                                # remove trailing '/'
    printf '%s\0%s\0' "$d/input.json" "$d/input.zip" >> "$tmp"
  done < "$DIRS"

  mv -f "$tmp" "$FILES"
  # quick count (NUL records)
  n_dirs=$(awk -v RS='\0' 'END{print NR}' "$DIRS")
  n_files=$(awk -v RS='\0' 'END{print NR}' "$FILES")
  echo "Built $(basename "$FILES"): ${n_dirs} dirs -> ${n_files} file entries"
done

# ---------- verify one file list looks right (print 10 entries one per line) ----------
SAMPLE="$ROOT/$(ls "$ROOT"/*.files.list0 | head -n1 | xargs -n1 basename)"
echo "Sample list: $SAMPLE"
head -z -n 10 "$ROOT/$SAMPLE" | tr '\0' '\n'

# Optional: show NULs in hex for sanity
hexdump -C -n 160 "$ROOT/$SAMPLE"

# ---------- sudo rsync dry-run for those 10 entries ----------
head -z -n 10 "$ROOT/$SAMPLE" > "$ROOT/${SAMPLE}.top10"
sudo rsync -an --from0 --files-from="$ROOT/${SAMPLE}.top10" \
  --info=FLIST2,NAME,STATS2,PROGRESS2 --human-readable \
  --partial --partial-dir="$DST/.rsync-partial" \
  "$SRC/" "$DST/"
