#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/eval_data/civ1024_manifest.tsv"
APEX="$ROOT/eval_data/civ1024_apex1024"
BANK="$ROOT/eval_data/civ_organ_bank"
mkdir -p "$BANK/h512" "$BANK/h256" "$BANK/h128" "$BANK/h64" "$BANK/leaves32" \
         "$BANK/tier1_128l4" "$BANK/tier2_256l8" "$BANK/tier3_512l16" \
         "$BANK/tier4_1024l32" "$BANK/tier5_2048l64"
cd "$ROOT"

echo "========================================================================"
echo "  CIVILIZATIONAL MULTIMODAL ORGAN BANK (1,024 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1)"
echo "  Within-Modality Haploid Distillation + Cross-Modal Polyploid Ladder"
echo "========================================================================"

# ------------------------------------------------------------------------
# 1. Within-Modality Haploid Distillation (1,024 -> 32 Pure-Breed Organs)
#    Adjacent indices stay strictly inside each modality block:
#      0..255 FOSS (8) | 256..383 ML (4) | 384..511 Wiki (4)
#      512..703 Math (6) | 704..895 Cosmopedia (6) | 896..1023 Voice (4)
# ------------------------------------------------------------------------
echo "[1/6] Within-Modality Haploid Tournament -> 32 pure-breed 64xL2 organs..."
if [ -f "$APEX/niche_0000.v6ckpt" ]; then
  echo "  Detected 1,024 full bonded apexes (1024 -> 512 -> 256 -> 128 -> 64 -> 32)..."
  for i in $(seq 0 511); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/niche_%04d.v6ckpt' "$APEX" $((2*i)))" "$(printf '%s/niche_%04d.v6ckpt' "$APEX" $((2*i+1)))" "$(printf '%s/h512/m_%03d.v6ckpt' "$BANK" "$i")" --seed $((10000+i)) >/dev/null
  done
  for i in $(seq 0 255); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/h512/m_%03d.v6ckpt' "$BANK" $((2*i)))" "$(printf '%s/h512/m_%03d.v6ckpt' "$BANK" $((2*i+1)))" "$(printf '%s/h256/m_%03d.v6ckpt' "$BANK" "$i")" --seed $((20000+i)) >/dev/null
  done
  for i in $(seq 0 127); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/h256/m_%03d.v6ckpt' "$BANK" $((2*i)))" "$(printf '%s/h256/m_%03d.v6ckpt' "$BANK" $((2*i+1)))" "$(printf '%s/h128/m_%03d.v6ckpt' "$BANK" "$i")" --seed $((30000+i)) >/dev/null
  done
  for i in $(seq 0 63); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/h128/m_%03d.v6ckpt' "$BANK" $((2*i)))" "$(printf '%s/h128/m_%03d.v6ckpt' "$BANK" $((2*i+1)))" "$(printf '%s/h64/m_%02d.v6ckpt' "$BANK" "$i")" --seed $((40000+i)) >/dev/null
  done
  for i in $(seq 0 31); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/h64/m_%02d.v6ckpt' "$BANK" $((2*i)))" "$(printf '%s/h64/m_%02d.v6ckpt' "$BANK" $((2*i+1)))" "$(printf '%s/leaves32/organ_%02d.v6ckpt' "$BANK" "$i")" --seed $((50000+i)) >/dev/null
  done
else
  echo "  Detected 64 super-island apexes (64 -> 32 within-modality haploid)..."
  for i in $(seq 0 31); do
    ./zig-out/bin/resolvent-poly-fuse --haploid "$(printf '%s/niche_%02d.v6ckpt' "$APEX" $((2*i)))" "$(printf '%s/niche_%02d.v6ckpt' "$APEX" $((2*i+1)))" "$(printf '%s/leaves32/organ_%02d.v6ckpt' "$BANK" "$i")" --seed $((50000+i)) >/dev/null
  done
fi
echo "  >>> 32 pure-breed 64xL2 organ champions distilled!"

# ------------------------------------------------------------------------
# 2. Tier 1: 32 -> 16 x 128xL4 (209K) — Pair complementary sibling organs
# ------------------------------------------------------------------------
echo "[2/6] Tier 1: 32 -> 16 x 128xL4 (209K) + 1,000-step --no-aging maturation..."
for i in $(seq 0 15); do
  a=$(printf "%s/leaves32/organ_%02d.v6ckpt" "$BANK" "$i")
  b=$(printf "%s/leaves32/organ_%02d.v6ckpt" "$BANK" $((i + 16)))
  init=$(printf "%s/tier1_128l4/t1_%02d_init.v6ckpt" "$BANK" "$i")
  best=$(printf "%s/tier1_128l4/t1_%02d_best.v6ckpt" "$BANK" "$i")
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$a" "$b" "$init" --seed $((1000+i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in "$init" --out "$best" --manifest "$MANIFEST" --niches all \
    --b 16 --c 128 --no-aging --max-steps 1000 --eval-every 500 --patience 5 --mb-per-niche 1 >/dev/null
done

# ------------------------------------------------------------------------
# 3. Tier 2: 16 -> 8 x 256xL8 (1.46M)
# ------------------------------------------------------------------------
echo "[3/6] Tier 2: 16 -> 8 x 256xL8 (1.46M) + 1,500-step --no-aging maturation..."
for i in $(seq 0 7); do
  a=$(printf "%s/tier1_128l4/t1_%02d_best.v6ckpt" "$BANK" "$i")
  b=$(printf "%s/tier1_128l4/t1_%02d_best.v6ckpt" "$BANK" $((i + 8)))
  init=$(printf "%s/tier2_256l8/t2_%02d_init.v6ckpt" "$BANK" "$i")
  best=$(printf "%s/tier2_256l8/t2_%02d_best.v6ckpt" "$BANK" "$i")
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$a" "$b" "$init" --seed $((2000+i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in "$init" --out "$best" --manifest "$MANIFEST" --niches all \
    --b 16 --c 256 --mxfp8 --no-aging --max-steps 1500 --eval-every 750 --patience 5 --mb-per-niche 1 >/dev/null
done

# ------------------------------------------------------------------------
# 4. Tier 3: 8 -> 4 x 512xL16 (11.21M) — 4 Sibling Generalists
# ------------------------------------------------------------------------
echo "[4/6] Tier 3: 8 -> 4 x 512xL16 (11.21M) + 5,000-step --no-aging maturation..."
for i in $(seq 0 3); do
  a=$(printf "%s/tier2_256l8/t2_%02d_best.v6ckpt" "$BANK" "$i")
  b=$(printf "%s/tier2_256l8/t2_%02d_best.v6ckpt" "$BANK" $((i + 4)))
  init=$(printf "%s/tier3_512l16/t3_%02d_init.v6ckpt" "$BANK" "$i")
  best=$(printf "%s/tier3_512l16/t3_%02d_best.v6ckpt" "$BANK" "$i")
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$a" "$b" "$init" --seed $((3000+i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in "$init" --out "$best" --manifest "$MANIFEST" --niches all \
    --b 16 --c 256 --mxfp8 --no-aging --max-steps 5000 --eval-every 1000 --patience 10 --mb-per-niche 1 \
    2>&1 | tee "$BANK/tier3_512l16/t3_${i}.log"
  ./zig-out/bin/resolvent-poly-fuse --audit "$best"
done

# ------------------------------------------------------------------------
# 5. Tier 4: 4 -> 2 x 1024xL32 (88.64M) — 2 Full-Spectrum Polymaths
# ------------------------------------------------------------------------
echo "[5/6] Tier 4: 4 -> 2 x 1024xL32 (88.64M) + 5,000-step --no-aging maturation..."
for i in 0 1; do
  a=$(printf "%s/tier3_512l16/t3_%02d_best.v6ckpt" "$BANK" "$i")
  b=$(printf "%s/tier3_512l16/t3_%02d_best.v6ckpt" "$BANK" $((i + 2)))
  init=$(printf "%s/tier4_1024l32/t4_%02d_init.v6ckpt" "$BANK" "$i")
  best=$(printf "%s/tier4_1024l32/t4_%02d_best.v6ckpt" "$BANK" "$i")
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$a" "$b" "$init" --seed $((4000+i)) >/dev/null
  ./zig-out/bin/resolvent-gpu-climb \
    --in "$init" --out "$best" --manifest "$MANIFEST" --niches all \
    --b 8 --c 256 --mxfp8 --no-aging --max-steps 5000 --eval-every 1000 --patience 10 --mb-per-niche 1 \
    2>&1 | tee "$BANK/tier4_1024l32/t4_${i}.log"
  ./zig-out/bin/resolvent-poly-fuse --audit "$best"
done

# ------------------------------------------------------------------------
# 6. Tier 5: 2 -> 1 x 2048xL64 (706.35M) — Civilizational Multimodal Brain
# ------------------------------------------------------------------------
echo "[6/6] Tier 5: 2 -> 1 x 2048xL64 (706.35M) Civilizational Multimodal Brain..."
./zig-out/bin/resolvent-poly-fuse --polyploid \
  "$BANK/tier4_1024l32/t4_00_best.v6ckpt" \
  "$BANK/tier4_1024l32/t4_01_best.v6ckpt" \
  "$BANK/tier5_2048l64/civ_t5_init.v6ckpt" --seed 5000
./zig-out/bin/resolvent-poly-fuse --audit "$BANK/tier5_2048l64/civ_t5_init.v6ckpt"
echo "========================================================================"
echo "  ORGAN BANK COMPLETE! All 5 tiers saved in $BANK/"
echo "========================================================================"
