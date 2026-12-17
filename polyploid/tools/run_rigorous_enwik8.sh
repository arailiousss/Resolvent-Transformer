#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BDIR="$ROOT/eval_data/enwik8_bench"
MANIFEST="$BDIR/enwik8_64_manifest.tsv"
PDIR="$BDIR/poly_clean"
mkdir -p "$PDIR" "$PDIR/apex64"
cd "$ROOT"

echo "========================================================================"
echo "  RIGOROUS ZERO-LEAKAGE enwik8 GRANT BENCHMARK (val_5m.bin selection)"
echo "  test_5m.bin (4,999,968 B) is 100% UNTOUCHED during all training!"
echo "========================================================================"

echo ""
echo "[0] Compression Baselines on exact test_5m.bin (5,000,000 B):"
GZ_B=$(gzip -c "$BDIR/test_5m.bin" | wc -c)
BZ_B=$(bzip2 -c "$BDIR/test_5m.bin" | wc -c)
XZ_B=$(xz -c "$BDIR/test_5m.bin" | wc -c)
awk -v gz="$GZ_B" -v bz="$BZ_B" -v xz="$XZ_B" 'BEGIN {
  printf "  gzip  : %.4f BPB (%d B)\n  bzip2 : %.4f BPB (%d B)\n  xz    : %.4f BPB (%d B)\n",
    gz*8/5000000, gz, bz*8/5000000, bz, xz*8/5000000, xz
}'

# ------------------------------------------------------------------------
# PART 1: Clean Zero-Leakage Polyploid (64xL2 -> 128xL4 -> 256xL8 -> 512xL16)
# ------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "  PART 1: CLEAN POLYPLOID 512xL16 vs UNHANDICAPPED MONOLITHIC (2.2384)"
echo "========================================================================"

echo "  [1.1] 1,024-Embryo 64xL2 (39.7K) Arena on val_5m.bin shards..."
T_ARENA=$(date +%s)
./zig-out/bin/resolvent-gpu-arena \
  --evolve --waves 1 --max-steps 2500 \
  --manifest "$MANIFEST" \
  --out-dir "$PDIR/apex64" \
  2>&1 | tee "$PDIR/arena.log"
echo "  [1.1] Arena wall time: $(( $(date +%s) - T_ARENA ))s"

echo "  [1.2] Rung 1: 16 champions -> 8 x 128xL4 (209K) + 1,000 steps (--no-aging)..."
T_R1=$(date +%s)
for i in $(seq 0 7); do
  a_id=$(( i * 4 ))
  b_id=$(( 32 + i * 4 ))
  ./zig-out/bin/resolvent-poly-fuse --polyploid \
    "$(printf '%s/apex64/niche_%02d.v6ckpt' "$PDIR" "$a_id")" \
    "$(printf '%s/apex64/niche_%02d.v6ckpt' "$PDIR" "$b_id")" \
    "$(printf '%s/t1_%02d_init.v6ckpt' "$PDIR" "$i")" \
    --seed $((1000 + i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in  "$(printf '%s/t1_%02d_init.v6ckpt' "$PDIR" "$i")" \
    --out "$(printf '%s/t1_%02d_best.v6ckpt' "$PDIR" "$i")" \
    --manifest "$MANIFEST" --niches "${a_id},${b_id}" \
    --b 16 --c 128 --no-aging \
    --max-steps 1000 --eval-every 500 --patience 5 --mb-per-niche 5 \
    >/dev/null
done
echo "  [1.2] Rung 1 wall time: $(( $(date +%s) - T_R1 ))s"

echo "  [1.3] Rung 2: 8 x 128xL4 -> 4 x 256xL8 (1.46M) + 1,500 steps (--no-aging)..."
T_R2=$(date +%s)
for i in $(seq 0 3); do
  ./zig-out/bin/resolvent-poly-fuse --polyploid \
    "$(printf '%s/t1_%02d_best.v6ckpt' "$PDIR" "$i")" \
    "$(printf '%s/t1_%02d_best.v6ckpt' "$PDIR" "$((i + 4))")" \
    "$(printf '%s/t2_%02d_init.v6ckpt' "$PDIR" "$i")" \
    --seed $((2000 + i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in  "$(printf '%s/t2_%02d_init.v6ckpt' "$PDIR" "$i")" \
    --out "$(printf '%s/t2_%02d_best.v6ckpt' "$PDIR" "$i")" \
    --manifest "$MANIFEST" --niches all \
    --b 16 --c 256 --mxfp8 --no-aging \
    --max-steps 1500 --eval-every 750 --patience 5 --mb-per-niche 5 \
    >/dev/null
done
echo "  [1.3] Rung 2 wall time: $(( $(date +%s) - T_R2 ))s"

echo "  [1.4] Rung 3: 4 x 256xL8 -> 2 x 512xL16 -> Haploid 1 x 512xL16 (11.21M)..."
./zig-out/bin/resolvent-poly-fuse --polyploid \
  "$PDIR/t2_00_best.v6ckpt" "$PDIR/t2_01_best.v6ckpt" "$PDIR/t3_a_init.v6ckpt" --seed 3001
./zig-out/bin/resolvent-poly-fuse --polyploid \
  "$PDIR/t2_02_best.v6ckpt" "$PDIR/t2_03_best.v6ckpt" "$PDIR/t3_b_init.v6ckpt" --seed 3002
./zig-out/bin/resolvent-poly-fuse --haploid \
  "$PDIR/t3_a_init.v6ckpt" "$PDIR/t3_b_init.v6ckpt" "$PDIR/poly_512l16_s0.v6ckpt" --seed 3003

echo "  [1.5] Eval Polyploid step 0 on UNTOUCHED 5M test_5m.bin:"
./zig-out/bin/resolvent-gpu-climb \
  --in "$PDIR/poly_512l16_s0.v6ckpt" --eval-file "$BDIR/test_5m.bin" \
  --manifest "$MANIFEST" --niches 0 --b 1 --c 512 --mb-per-niche 1

echo "  [1.6] Polyploid 512xL16: 0 -> 5,000 steps (20.5 MB, --no-aging) + UNTOUCHED 5M eval:"
./zig-out/bin/resolvent-gpu-climb \
  --in "$PDIR/poly_512l16_s0.v6ckpt" --out "$PDIR/poly_512l16_5k.v6ckpt" \
  --manifest "$MANIFEST" --niches all --b 16 --c 256 --mxfp8 --no-aging \
  --max-steps 5000 --eval-every 1000 --patience 20 --mb-per-niche 5
./zig-out/bin/resolvent-gpu-climb \
  --in "$PDIR/poly_512l16_5k.v6ckpt" --eval-file "$BDIR/test_5m.bin" \
  --manifest "$MANIFEST" --niches 0 --b 1 --c 512 --mb-per-niche 1

echo "  [1.7] Polyploid 512xL16: 5,000 -> 22,000 steps (90.1 MB = 1 pass) + UNTOUCHED 5M eval:"
./zig-out/bin/resolvent-gpu-climb \
  --in "$PDIR/poly_512l16_5k.v6ckpt" --out "$PDIR/poly_512l16_1pass.v6ckpt" \
  --manifest "$MANIFEST" --niches all --b 16 --c 256 --mxfp8 --no-aging \
  --max-steps 17000 --eval-every 2000 --patience 20 --mb-per-niche 5
./zig-out/bin/resolvent-gpu-climb \
  --in "$PDIR/poly_512l16_1pass.v6ckpt" --eval-file "$BDIR/test_5m.bin" \
  --manifest "$MANIFEST" --niches 0 --b 1 --c 512 --mb-per-niche 1

# ------------------------------------------------------------------------
# PART 2: Multi-Pass Ceiling Check (3 total passes = 270 MB on 512xL16)
# ------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "  PART 2: 3-PASS CEILING CHECK (270 MB) ON UNHANDICAPPED 512xL16"
echo "========================================================================"
./zig-out/bin/resolvent-gpu-climb \
  --in "$BDIR/mono_noage_1pass.v6ckpt" --out "$BDIR/mono_noage_3pass.v6ckpt" \
  --manifest "$MANIFEST" --niches all --b 16 --c 256 --mxfp8 --no-aging \
  --max-steps 44000 --eval-every 4000 --patience 20 --mb-per-niche 5

echo "  [2.1] UNTOUCHED 5M test_5m.bin eval of 3-pass 512xL16:"
./zig-out/bin/resolvent-gpu-climb \
  --in "$BDIR/mono_noage_3pass.v6ckpt" --eval-file "$BDIR/test_5m.bin" \
  --manifest "$MANIFEST" --niches 0 --b 1 --c 512 --mb-per-niche 1

echo ""
echo "========================================================================"
echo "  ALL RIGOROUS BENCHMARKS COMPLETE!"
echo "========================================================================"
