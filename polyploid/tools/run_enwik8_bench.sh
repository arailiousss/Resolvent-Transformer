#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BDIR="$ROOT/eval_data/enwik8_bench"
MANIFEST="$BDIR/enwik8_64_manifest.tsv"
cd "$ROOT"

echo "========================================================================"
echo "  MAHONEY enwik8 (90M / 5M / 5M) APPLES-TO-APPLES GRANT BENCHMARK"
echo "  Zero-Leakage Test Tail: enwik8[95,000,000 .. 100,000,000]"
echo "========================================================================"

# ------------------------------------------------------------------------
# 0. Zero-Shot Eval of 706.35M Tier-5 Apex on enwik8[95M..100M] (cached!)
# ------------------------------------------------------------------------
if [ -f "$BDIR/t5_zeroshot.log" ] && grep -q "step0 VAL=" "$BDIR/t5_zeroshot.log"; then
  echo ""
  echo "[0/3] Zero-Shot Eval (cached): $(grep 'step0 VAL=' "$BDIR/t5_zeroshot.log")"
else
  echo ""
  echo "[0/3] Zero-Shot Eval: 706.35M t5_apex.v6ckpt on enwik8 test tail..."
  ./zig-out/bin/resolvent-gpu-climb \
    --in eval_data/tier5_2048l64/t5_apex.v6ckpt \
    --out "$BDIR/t5_enwik8_zs_discard.v6ckpt" \
    --manifest "$MANIFEST" --niches all \
    --b 4 --c 256 --mxfp8 --uoro \
    --max-steps 0 --eval-every 1 --patience 1 --mb-per-niche 1 \
    2>&1 | tee "$BDIR/t5_zeroshot.log" || true
  rm -f "$BDIR/t5_enwik8_zs_discard.v6ckpt"
fi

# ------------------------------------------------------------------------
# 1. Run A: Monolithic Random-Init 512xL16 (11.21M) — 15,000 steps (61.44 MB)
# ------------------------------------------------------------------------
echo ""
echo "[1/3] Run A: Monolithic Random-Init 512xL16 (11.21M) — 15,000 steps..."
T_MONO_START=$(date +%s)
./zig-out/bin/resolvent-gpu-climb \
  --in "$BDIR/rand_512l16_init.v6ckpt" \
  --out "$BDIR/mono_512l16_best.v6ckpt" \
  --manifest "$MANIFEST" --niches all \
  --b 16 --c 256 --mxfp8 --uoro --sleep \
  --max-steps 15000 --eval-every 1500 --patience 20 --mb-per-niche 5 \
  2>&1 | tee "$BDIR/mono_512l16.log"
T_MONO_SEC=$(( $(date +%s) - T_MONO_START ))
echo "  Run A (Monolithic 512xL16) wall time: ${T_MONO_SEC}s" | tee -a "$BDIR/summary.txt"

# ------------------------------------------------------------------------
# 2. Run B: Polyploid 64xL2 -> 128xL4 -> 256xL8 -> 512xL16 (11.21M)
# ------------------------------------------------------------------------
echo ""
echo "[2/3] Run B: Polyploid Climb (64xL2 Arena -> 128xL4 -> 256xL8 -> 512xL16)..."
T_POLY_START=$(date +%s)
mkdir -p "$BDIR/poly" "$BDIR/poly/apex64"

echo "  [B.1] 1,024-Embryo 64xL2 (39.7K) Arena — 1 wave x 2,500 steps..."
T_ARENA_START=$(date +%s)
./zig-out/bin/resolvent-gpu-arena \
  --evolve --waves 1 --max-steps 2500 \
  --manifest "$MANIFEST" \
  --out-dir "$BDIR/poly/apex64" \
  2>&1 | tee "$BDIR/poly/arena.log"
T_ARENA_SEC=$(( $(date +%s) - T_ARENA_START ))
echo "  [B.1] Arena wall time: ${T_ARENA_SEC}s" | tee -a "$BDIR/summary.txt"

echo "  [B.2] Rung 1: 16 champions -> 8 x 128xL4 (178K) + 1,000-step --sleep maturation..."
T_R1_START=$(date +%s)
for i in $(seq 0 7); do
  a_id=$(( i * 4 ))
  b_id=$(( 32 + i * 4 ))
  ./zig-out/bin/resolvent-poly-fuse --polyploid \
    "$(printf '%s/poly/apex64/niche_%02d.v6ckpt' "$BDIR" "$a_id")" \
    "$(printf '%s/poly/apex64/niche_%02d.v6ckpt' "$BDIR" "$b_id")" \
    "$(printf '%s/poly/t1_%02d_init.v6ckpt' "$BDIR" "$i")" \
    --seed $((1000 + i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in  "$(printf '%s/poly/t1_%02d_init.v6ckpt' "$BDIR" "$i")" \
    --out "$(printf '%s/poly/t1_%02d_best.v6ckpt' "$BDIR" "$i")" \
    --manifest "$MANIFEST" --niches "${a_id},${b_id}" \
    --b 16 --c 128 --uoro --sleep \
    --max-steps 1000 --eval-every 500 --patience 5 --mb-per-niche 5 \
    >/dev/null
done
T_R1_SEC=$(( $(date +%s) - T_R1_START ))
echo "  [B.2] Rung 1 (8 x 128xL4) wall time: ${T_R1_SEC}s" | tee -a "$BDIR/summary.txt"

echo "  [B.3] Rung 2: 8 x 128xL4 -> 4 x 256xL8 (1.41M) + 1,500-step --sleep maturation..."
T_R2_START=$(date +%s)
for i in $(seq 0 3); do
  ./zig-out/bin/resolvent-poly-fuse --polyploid \
    "$(printf '%s/poly/t1_%02d_best.v6ckpt' "$BDIR" "$i")" \
    "$(printf '%s/poly/t1_%02d_best.v6ckpt' "$BDIR" "$((i + 4))")" \
    "$(printf '%s/poly/t2_%02d_init.v6ckpt' "$BDIR" "$i")" \
    --seed $((2000 + i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in  "$(printf '%s/poly/t2_%02d_init.v6ckpt' "$BDIR" "$i")" \
    --out "$(printf '%s/poly/t2_%02d_best.v6ckpt' "$BDIR" "$i")" \
    --manifest "$MANIFEST" --niches all \
    --b 16 --c 256 --mxfp8 --uoro --sleep \
    --max-steps 1500 --eval-every 750 --patience 5 --mb-per-niche 5 \
    >/dev/null
done
T_R2_SEC=$(( $(date +%s) - T_R2_START ))
echo "  [B.3] Rung 2 (4 x 256xL8) wall time: ${T_R2_SEC}s" | tee -a "$BDIR/summary.txt"

echo "  [B.4] Rung 3: 4 x 256xL8 -> 2 x 512xL16 -> Haploid 1 x 512xL16 (11.21M)..."
./zig-out/bin/resolvent-poly-fuse --polyploid \
  "$BDIR/poly/t2_00_best.v6ckpt" "$BDIR/poly/t2_01_best.v6ckpt" \
  "$BDIR/poly/t3_a_init.v6ckpt" --seed 3001
./zig-out/bin/resolvent-poly-fuse --polyploid \
  "$BDIR/poly/t2_02_best.v6ckpt" "$BDIR/poly/t2_03_best.v6ckpt" \
  "$BDIR/poly/t3_b_init.v6ckpt" --seed 3002
./zig-out/bin/resolvent-poly-fuse --haploid \
  "$BDIR/poly/t3_a_init.v6ckpt" "$BDIR/poly/t3_b_init.v6ckpt" \
  "$BDIR/poly/poly_512l16_init.v6ckpt" --seed 3003

echo "  [B.5] Polyploid 512xL16 (11.21M) Consolidation — 15,000 steps (61.44 MB)..."
T_T3_START=$(date +%s)
./zig-out/bin/resolvent-gpu-climb \
  --in "$BDIR/poly/poly_512l16_init.v6ckpt" \
  --out "$BDIR/poly/poly_512l16_best.v6ckpt" \
  --manifest "$MANIFEST" --niches all \
  --b 16 --c 256 --mxfp8 --uoro --sleep \
  --max-steps 15000 --eval-every 1500 --patience 20 --mb-per-niche 5 \
  2>&1 | tee "$BDIR/poly_512l16.log"
T_T3_SEC=$(( $(date +%s) - T_T3_START ))
T_POLY_TOTAL=$(( $(date +%s) - T_POLY_START ))
echo "  [B.5] Polyploid 512xL16 wall time: ${T_T3_SEC}s (Total Polyploid pipeline: ${T_POLY_TOTAL}s)" | tee -a "$BDIR/summary.txt"

echo ""
echo "========================================================================"
echo "  BENCHMARK COMPLETE! Logs in $BDIR/"
echo "========================================================================"
