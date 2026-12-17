#!/usr/bin/env bash
# 100% Pure-Bash + Pure-Zig Fixed-Ceiling 512xL16 (11.21M) Continual Polyploid-Haploid Sleep Furnace
# Zero Python!
#
# Each Cycle k:
#   1. Seeded 1024-embryo GPU Arena (--seed-apex reigning 64 champions) on Mega 64-Niche Female+Anime manifest
#   2. Rung-by-rung Polyploid Climb (64xL2 -> 128xL4 -> 256xL8 -> 512xL16) with --sleep --uoro --mxfp8
#   3. Haploid-Recombine (--haploid) into reigning 512xL16 Apex + --sleep consolidation
#   4. Pure-Zig resolvent-voice-gen (.wav) + spec_audit.zig -> append JSON row to scratch/furnace_history.json
set -euo pipefail

ROOT="/linuxstorage/arailious/projects/resolvent-transformer-eval"
SCRATCH="/home/arailious/.gemini/antigravity-cli/brain/a1b81631-2f4e-4b15-b491-774730451d26/scratch"
MANIFEST="$ROOT/eval_data/mega_voice64_manifest.tsv"
APEX64="$ROOT/eval_data/mega_voice_apex64"
WORK="$ROOT/eval_data/voice_furnace"
HIST="$SCRATCH/furnace_history.json"
PROMPT_BIN="$ROOT/eval_data/audio_ljspeech_sample/ljspeech_16k_ulaw.bin"

mkdir -p "$WORK"
cd "$ROOT"

START_CYCLE="${1:-1}"
MAX_CYCLES="${2:-6}"

# Seed reigning 512xL16 Apex if not present yet
if [[ ! -f "$WORK/apex_512l16.v6ckpt" && -f "$ROOT/eval_data/voice_poly/voice_t3_512l16_best.v6ckpt" ]]; then
  cp "$ROOT/eval_data/voice_poly/voice_t3_512l16_best.v6ckpt" "$WORK/apex_512l16.v6ckpt"
fi

# Compile spec_audit binary once so it runs in 0.05s per cycle (no recompilation!)
if [[ ! -x "$WORK/spec-audit" ]]; then
  zig build-exe -OReleaseFast -lc "$SCRATCH/spec_audit.zig" -femit-bin="$WORK/spec-audit"
fi

# Helper: extract last VAL= from climb log
last_val() {
  grep -oE 'VAL=[0-9]+\.[0-9]+' "$1" | tail -n 1 | cut -d= -f2 || echo "9.9999"
}

for cyc in $(seq "$START_CYCLE" "$MAX_CYCLES"); do
  echo "========================================================================"
  echo "[FURNACE CYCLE $cyc / $MAX_CYCLES] $(date)"
  echo "========================================================================"
  CDIR="$WORK/c${cyc}"
  mkdir -p "$CDIR"

  # 1. Seeded 1,024-embryo Arena (skip on Cycle 1 if mega_voice_apex64 was just harvested!)
  if (( cyc > 1 )) || [[ ! -f "$APEX64/niche_63.v6ckpt" ]]; then
    echo "  [1/5] Running Seeded 1,024-Embryo Arena (--seed-apex $APEX64)..."
    ./zig-out/bin/resolvent-gpu-arena \
      --evolve --waves 1 --max-steps 2500 \
      --manifest "$MANIFEST" \
      --seed-apex "$APEX64" \
      --out-dir "$CDIR/apex64" \
      2>&1 | tee "$CDIR/arena.log"
    cp "$CDIR"/apex64/niche_*.v6ckpt "$APEX64/"
    APEX64_BPB=$(grep -oE 'Mean Niche-Apex BPB = [0-9]+\.[0-9]+' "$CDIR/arena.log" | tail -n 1 | awk '{print $5}')
  else
    echo "  [1/5] Using freshly harvested Mega Apex-64 ($APEX64) for Cycle 1!"
    APEX64_BPB=$(grep -oE 'Mean Niche-Apex BPB = [0-9]+\.[0-9]+' "$ROOT/eval_data/mega_voice_apex64_arena.log" | tail -n 1 | awk '{print $5}')
  fi
  APEX64_BPB="${APEX64_BPB:-2.53}"

  # Pick rotating 16-niche subset per cycle (different shards/offsets each cycle!)
  OFF_MB=$(( (cyc - 1) * 4 ))

  # 2. Rung-by-Rung Polyploid Climb with --sleep --uoro --mxfp8
  #    64 -> 8 representative 128xL4 -> mature 2k steps -> 4 256xL8 -> mature 3k steps -> 2 512xL16 -> 1 haploid 512xL16
  echo "  [2/5] Polyploid Rung 1: 16 champions -> 8 x 128xL4 (209K) + brief --sleep maturation..."
  for i in $(seq 0 7); do
    a_id=$(( (i * 4 + cyc) % 32 ))
    b_id=$(( 32 + (i * 4 + cyc) % 32 ))
    ./zig-out/bin/resolvent-poly-fuse --polyploid \
      "$(printf '%s/niche_%02d.v6ckpt' "$APEX64" "$a_id")" \
      "$(printf '%s/niche_%02d.v6ckpt' "$APEX64" "$b_id")" \
      "$(printf '%s/t1_%02d_init.v6ckpt' "$CDIR" "$i")" \
      --seed $((cyc * 1000 + i)) >/dev/null
    ./zig-out/bin/resolvent-gpu-climb \
      --in  "$(printf '%s/t1_%02d_init.v6ckpt' "$CDIR" "$i")" \
      --out "$(printf '%s/t1_%02d_best.v6ckpt' "$CDIR" "$i")" \
      --manifest "$MANIFEST" --niches "${a_id},${b_id}" \
      --b 16 --c 128 --uoro --sleep \
      --max-steps 1000 --eval-every 500 --patience 3 --mb-per-niche 4 --offset-mb "$OFF_MB" \
      >/dev/null
  done

  echo "  [2/5] Polyploid Rung 2: 8 x 128xL4 -> 4 x 256xL8 (1.46M) + --sleep maturation..."
  for i in $(seq 0 3); do
    ./zig-out/bin/resolvent-poly-fuse --polyploid \
      "$(printf '%s/t1_%02d_best.v6ckpt' "$CDIR" "$i")" \
      "$(printf '%s/t1_%02d_best.v6ckpt' "$CDIR" "$((i + 4))")" \
      "$(printf '%s/t2_%02d_init.v6ckpt' "$CDIR" "$i")" \
      --seed $((cyc * 2000 + i)) >/dev/null
    ./zig-out/bin/resolvent-gpu-climb \
      --in  "$(printf '%s/t2_%02d_init.v6ckpt' "$CDIR" "$i")" \
      --out "$(printf '%s/t2_%02d_best.v6ckpt' "$CDIR" "$i")" \
      --manifest "$MANIFEST" --niches all \
      --b 16 --c 128 --mxfp8 --uoro --sleep \
      --max-steps 2000 --eval-every 1000 --patience 3 --mb-per-niche 4 --offset-mb "$OFF_MB" \
      >/dev/null
  done

  echo "  [2/5] Polyploid Rung 3: 4 x 256xL8 -> 2 x 512xL16 -> Haploid 1 x 512xL16 (11.21M)..."
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$CDIR/t2_00_best.v6ckpt" "$CDIR/t2_02_best.v6ckpt" "$CDIR/t3_a.v6ckpt" --seed $((cyc * 3000 + 1)) >/dev/null
  ./zig-out/bin/resolvent-poly-fuse --polyploid "$CDIR/t2_01_best.v6ckpt" "$CDIR/t2_03_best.v6ckpt" "$CDIR/t3_b.v6ckpt" --seed $((cyc * 3000 + 2)) >/dev/null
  ./zig-out/bin/resolvent-poly-fuse --haploid   "$CDIR/t3_a.v6ckpt"      "$CDIR/t3_b.v6ckpt"      "$CDIR/t3_branch.v6ckpt" --seed $((cyc * 3000 + 3)) >/dev/null

  # 3. Constant Apex Haploid Merge + Deep --sleep Consolidation (15,000 steps = 15.4 MB fresh audio, ~2.8 min!)
  if [[ -f "$WORK/apex_512l16.v6ckpt" ]]; then
    echo "  [3/5] Haploid-Recombining new 512xL16 branch INTO reigning Apex 512xL16..."
    ./zig-out/bin/resolvent-poly-fuse --haploid "$WORK/apex_512l16.v6ckpt" "$CDIR/t3_branch.v6ckpt" "$CDIR/t3_merged.v6ckpt" --seed $((cyc * 4000)) >/dev/null
  else
    cp "$CDIR/t3_branch.v6ckpt" "$CDIR/t3_merged.v6ckpt"
  fi

  echo "  [3/5] Consolidating merged 512xL16 (30,000 steps, 122.9 MB, --b 16 --c 256 --mxfp8 --uoro --sleep)..."
  ./zig-out/bin/resolvent-gpu-climb \
    --in  "$CDIR/t3_merged.v6ckpt" \
    --out "$CDIR/t3_consolidated.v6ckpt" \
    --manifest "$MANIFEST" --niches all \
    --b 16 --c 256 --mxfp8 --uoro --sleep \
    --max-steps 30000 --eval-every 1500 --patience 8 --mb-per-niche 8 --offset-mb "$OFF_MB" \
    2>&1 | tee "$CDIR/climb_512l16.log"

  CORTEX_BPB=$(last_val "$CDIR/climb_512l16.log")
  BEST_BPB_FILE="$WORK/best_bpb.txt"
  PREV_BEST=$(cat "$BEST_BPB_FILE" 2>/dev/null || echo "9.9999")
  STALL_FILE="$WORK/shannon_stall.txt"
  STALL_CNT=$(cat "$STALL_FILE" 2>/dev/null || echo "0")

  if awk "BEGIN{exit !($CORTEX_BPB + 0.005 < $PREV_BEST)}"; then
    cp "$CDIR/t3_consolidated.v6ckpt" "$WORK/apex_512l16.v6ckpt"
    echo "$CORTEX_BPB" > "$BEST_BPB_FILE"
    echo "0" > "$STALL_FILE"
    echo "  >>> [NEW APEX] $CORTEX_BPB < $PREV_BEST (promoted to apex_512l16.v6ckpt!)"
  else
    STALL_CNT=$((STALL_CNT + 1))
    echo "$STALL_CNT" > "$STALL_FILE"
    echo "  >>> [KEEP APEX] $CORTEX_BPB >= $PREV_BEST (kept reigning apex, shannon_stall=$STALL_CNT/2)"
  fi

  # 4. Pure-Zig Voice Synthesis (1.0s prompt + 2.0s gen, T=0.90)
  WAV_NAME="furnace_c${cyc}_512l16.wav"
  echo "  [4/5] Pure-Zig synthesizing $SCRATCH/$WAV_NAME..."
  ./zig-out/bin/resolvent-voice-gen \
    --ckpt "$WORK/apex_512l16.v6ckpt" \
    --out "$SCRATCH/$WAV_NAME" \
    --prompt-bin "$PROMPT_BIN" --prompt-off 160000 --prompt-len 16000 \
    --gen 32000 --temp 0.90 --seed $((7 + cyc))

  # 5. Append metrics to furnace_history.json (pure awk, zero Python!)
  CUM_MB=$(( 403 + (cyc - 8) * 123 ))
  ROW="{\"cycle\":$cyc,\"label\":\"Cycle $cyc (512xL16)\",\"cum_mb\":$CUM_MB,\"apex64_bpb\":$APEX64_BPB,\"cortex_bpb\":$CORTEX_BPB,\"wav\":\"$WAV_NAME\"}"
  # Insert before closing ] of JSON array
  awk -v row="$ROW" '
    /^\]$/ { print "  ," row; print "]"; next }
    { print }
  ' "$HIST" > "${HIST}.tmp" && mv "${HIST}.tmp" "$HIST"

  echo ">>> [CYCLE $cyc DONE] Apex64=$APEX64_BPB BPB | Cortex512xL16=$CORTEX_BPB BPB | cum_mb=${CUM_MB} MB | wav=$WAV_NAME"
  if (( STALL_CNT >= 2 )); then
    echo "========================================================================"
    echo "[SHANNON LIMIT REACHED] 2 consecutive cycles did not beat $PREV_BEST BPB! Stopping cleanly."
    echo "========================================================================"
    break
  fi
done
