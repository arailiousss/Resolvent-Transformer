#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BDIR="$ROOT/eval_data/enwik8_bench"
mkdir -p "$BDIR"

if [ ! -f "$BDIR/enwik8" ]; then
  echo "[PREP] Downloading official Mahoney enwik8.zip (100,000,000 bytes)..."
  curl -L -o "$BDIR/enwik8.zip" "http://mattmahoney.net/dc/enwik8.zip"
  unzip -o "$BDIR/enwik8.zip" -d "$BDIR"
fi

echo "[PREP] Splitting exact Mahoney 90M / 5M / 5M..."
dd if="$BDIR/enwik8" of="$BDIR/train_90m.bin" bs=1000000 count=90 status=none
dd if="$BDIR/enwik8" of="$BDIR/val_5m.bin"   bs=1000000 skip=90 count=5 status=none
dd if="$BDIR/enwik8" of="$BDIR/test_5m.bin"  bs=1000000 skip=95 count=5 status=none

echo "[PREP] Building 16 train shards with disjoint val_5m.bin tails (test_5m.bin 100% untouched!)..."
SHARD_TR=5625000
TAIL_BYTES=4112
for s in $(seq 0 15); do
  OUT=$(printf "%s/shard_%02d.bin" "$BDIR" "$s")
  dd if="$BDIR/train_90m.bin" of="$OUT" bs=$SHARD_TR skip=$s count=1 status=none
  dd if="$BDIR/val_5m.bin"    of="$OUT" bs=$TAIL_BYTES skip=$s count=1 oflag=append conv=notrunc status=none
done

echo "[PREP] Generating enwik8_64_manifest.tsv (64 niches x 16 slices)..."
MANIFEST="$BDIR/enwik8_64_manifest.tsv"
printf "niche_id\tslice_idx\tdomain\tmodality\toffset\tlength\tpath\n" > "$MANIFEST"
for n in $(seq 0 63); do
  s=$(( n / 4 ))
  for sl in $(seq 0 15); do
    off=$(( sl * 320000 ))
    printf "%d\t%d\tenwik8_%02d\ttext\t%d\t532480\teval_data/enwik8_bench/shard_%02d.bin\n" \
      "$n" "$sl" "$n" "$off" "$s" >> "$MANIFEST"
  done
done

echo "[PREP] Initializing 512xL16 (11.21M) random baseline checkpoint (seed=42)..."
"$ROOT/zig-out/bin/resolvent-poly-fuse" --init-random 512 16 64 "$BDIR/rand_512l16_init.v6ckpt" --seed 42
echo "[PREP] Ready! Run: ./tools/run_rigorous_enwik8.sh"
