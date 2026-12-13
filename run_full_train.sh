#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

CKPT_DIR="checkpoints/v6_d512_l4_lr5e4_chronicle"
mkdir -p "$CKPT_DIR"

EXTRA_ARGS=()
if [[ -f "$CKPT_DIR/latest.v6ckpt" && -f "$CKPT_DIR/latest.cursor.bin" ]]; then
    EXTRA_ARGS+=("--resume")
fi

exec ./zig-out/bin/resolvent-train \
    --d 512 \
    --l 4 \
    --batch-bytes 4096 \
    --lr 5e-4 \
    --wd 0.01 \
    --eval-every 5000 \
    --save-every 5000 \
    --log-every 500 \
    --ckpt-dir "$CKPT_DIR" \
    "${EXTRA_ARGS[@]}" \
    >> "$CKPT_DIR/service_stdout.log" 2>&1
