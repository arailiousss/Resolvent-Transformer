#!/usr/bin/env bash
# A/B: Occam optimizer vs the AdamW control already logged in checkpoints/v6_d512_l4_lr5e4_chronicle.
# Same D=512, L=4, lr=5e-4 (0.256/D), wd=0.01, seed, batch, eval cadence, and byte stream.
# Differences under test: optimizer (rank-1 v + bounded resolvent step), no 200-step warmup, no global grad clip.
# 430,000 steps = 0 -> ~1.76 GB, through the 1987-02-03 FORTRAN-77 spike (step 415,000).
# Run ONLY after any main training service has finished (both would share the GPU).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if systemctl --user is-active --quiet resolvent-train.service 2>/dev/null; then
    echo "resolvent-train.service is still running; refusing to share the GPU." >&2
    exit 1
fi

CKPT_DIR="checkpoints/v6_d512_l4_occam_lr5e4_ab"
mkdir -p "$CKPT_DIR"

EXTRA_ARGS=()
if [[ -f "$CKPT_DIR/latest.v6ckpt" && -f "$CKPT_DIR/latest.cursor.bin" ]]; then
    EXTRA_ARGS+=("--resume")
fi

exec ./zig-out/bin/resolvent-train \
    --optimizer occam \
    --d 512 \
    --l 4 \
    --batch-bytes 4096 \
    --lr 5e-4 \
    --wd 0.01 \
    --eval-every 5000 \
    --save-every 5000 \
    --log-every 500 \
    --max-steps 430000 \
    --ckpt-dir "$CKPT_DIR" \
    "${EXTRA_ARGS[@]}" \
    >> "$CKPT_DIR/service_stdout.log" 2>&1
