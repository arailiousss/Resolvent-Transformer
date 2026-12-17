# Resolvent Transformer (`ℍ×ℍ`) — Pure-Zig Polyploid `O(1)` Sequence & Waveform Engine

A **100% pure-Zig (`0.17.1`) + hand-tuned NVIDIA Blackwell (`sm_120a`) PTX** engine for **zero-tokenizer, zero-codec, exact `O(1)`-state `SU(2) × SU(2)` Resolvent Automata** trained via **Polyploid Developmental Growth** (`64×L2 → 128×L4 → 256×L8 → 512×L16 → 1024×L32 → 2048×L64`).

**Zero Python. Zero PyTorch. Zero External ML Frameworks. Zero KV Cache.** (Pure Zig + CUDA PTX; `resolvent-gpu-arena` uses zero cuBLAS, while `resolvent-gpu-climb` uses cuBLASLt for MXFP8 Tensor Core GEMMs.)

---

## Verified Single-GPU Results (1× RTX 5090, `32 GiB` VRAM)

### 1. Zero-Leakage Mahoney `enwik8` Benchmark (`90M` train / `5M` val / `5M` test)
Strict zero-leakage protocol (`val_5m.bin` for all Arena/checkpoint selection; **`test_5m.bin` (`4,999,968 B`) 100% untouched** during all training). Identical `11.21M` (`512×L16×M64`) architecture, identical `--no-aging` Exact BPTT (`lr = 1.00e-3`), evaluated across all `4,999,968` bytes (`64 KB` windows, `19.2s` on 1× RTX 5090):

| Model / Compressor | Data Seen | Total FLOPs (`6·N·D`) | `val_5m.bin` | **All `5M` Untouched `test_5m.bin`** |
|---|---:|---:|---:|---:|
| **`gzip` / `bzip2` / `xz` (`lzma`)** | 1 pass | — | — | `2.8211` / `2.2541` / **`2.1711`** |
| **Unhandicapped Monolithic `512×L16` (`1` pass)** | `90.1 MB` | `6.064 PFLOPs` | `2.1247 BPB` | **`2.2384 BPB`** *(beats `bzip2`)* |
| **Clean Polyploid `512×L16` (`1` pass)** | **`90.1 MB`** | **`6.912 PFLOPs`** | **`1.9348 BPB`** | **`2.0923 BPB`** *(beats `xz` · matches 3-pass!)* |
| **Unhandicapped Monolithic `512×L16` (`3` passes)** | `270.3 MB` | `18.191 PFLOPs` | `1.9561 BPB` | **`2.0888 BPB`** *(0-reset: `2.0887`)* |

- **Verified `2.63×` Total FLOP Reduction (`62.0%` FLOPs saved):** 1-pass Polyploid (`6.912 PFLOPs` total including 100% of all `1,024` Arena embryos + Rung 1 + Rung 2) matched 3-pass Monolithic (`18.191 PFLOPs`) across all `5,000,000` untouched test bytes (`2.0923` vs `2.0888 BPB`), beating `gzip`, `bzip2`, and `xz`/`lzma` with zero tokenizer and flat `2.00 MiB` `O(1)` state.
- **Emergent White-Box `SU(2)` Circuit (Wikipedia-only):** `(` vs `)` group-inverse rotor `cos = -0.9978` (`q117`, verified via `resolvent-ood-suite`).

### 2. Flagship Checkpoints & Silicon
- **`706.35M` Byte-Native Code/Text (`2048×L64×M256`):** **`1.9376 BPB`** mean across 64 domains (**`0.5087 BPB`** on WireGuard C).
- **`88.64M` Zero-Codec Raw Audio (`1024×L32×M128`):** **`2.8065 BPB`** directly on raw `16 kHz 8-bit μ-law` waveforms (`0` vocoder, `0` Mel spectrogram, Pitch Lock `0.18 → 0.31`).
- **White-Box `SU(2)` Circuits:** Exact group-inverse bracket rotors (`cos([,]) = -1.0000`), `7` female `F0` pitch rotors (`178 Hz`), and a `12.63s` utterance clock readable directly from weights without sparse autoencoders.
- **Blackwell `sm_120a` Embryonic Arena:** `1,024` simultaneous `39.7K` models in **`5.24s / 50 steps`** (SMEM `W_out` + register-accumulated `dW` epilogue, CPU/GPU parity `0.000062 BPB`).

---

## Quickstart & 2-Command Reproduction

### Build (Pure Zig `0.17.1`)
```bash
zig build -Doptimize=ReleaseFast
```

### Verify Blackwell `sm_120a` CPU/GPU Parity
```bash
./zig-out/bin/resolvent-gpu-arena --verify
```

### Reproduce the Exact Mahoney `enwik8` Monolithic vs. Polyploid Benchmark
```bash
./tools/prep_enwik8.sh
./tools/run_enwik8_bench.sh
```

### Core Binaries
- `resolvent-gpu-arena` — `1,024`-embryo `64×L2` Blackwell `sm_120a` Darwinian evolutionary arena (`--evolve`, `--seed-apex`, `--manifest`, `--verify`).
- `resolvent-poly-fuse` — Algebraic `--polyploid` doubling, `--haploid` meiosis splicing, and `--init-random` baseline initialization.
- `resolvent-gpu-climb` — Arbitrary-scale `MXFP8 + UORO + Golden-Ratio Sleep` GPU trainer (`128×L4 → 2048×L64`).
- `resolvent-voice-gen` — Pure-Zig SIMD raw `16 kHz` μ-law → 16-bit PCM `.wav` synthesizer (`0` Python, `0` ffmpeg).
- `resolvent-ood-suite` — Pure-CPU white-box `SU(2)` circuit & OOD verification suite.
