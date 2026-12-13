# Resolvent Transformer

A minimal `7`-line byte-level sequence architecture implemented from scratch in **Pure Zig** (`nvptx64-cuda` targeting Blackwell `sm_120a` + `libcuda` / `libcublas`, zero Python or PyTorch in training or inference).

## Architecture (`7` Lines)

Every token is a raw byte (`0..255`). Each layer holds a single `1D` persistent state vector `L.h` (`[D]` floats) updated via the self-bounding $\text{Aff}^+(1, \mathbb{R})$ rational resolvent, with zero-$\gamma$ `RMSNorm`, no `Q/K/V` attention, no `KV` cache, no `MLP/FFN`, and no `exp`/`sigmoid` gates:

```zig
var x = E[byte];                                       // [D], tied E: [256, D]
for (layers) |*L| {
    const x_n = rmsNorm(x);                            // zero-gamma RMSNorm
    const u, const g_raw = matVecSplit(L.W_in, x_n);   // [D], [D]
    const g = g_raw + L.b_g;                           // [D]
    L.h = (L.h + g * g * u) / (1.0 + g * g);           // 1D Living Resolvent
    x = x + matVec(L.W_out, L.h);                      // [D]
}
const scores = matVec(E, rmsNorm(x));                  // [256] byte logits
```

Trained online (`B = 1`, `4,096` bytes/step, single indivisible never-resetting `L.h`) with standard Softmax Cross-Entropy and decoupled `AdamW` using width-scaled learning rate `lr = 0.256 / D`.

## Full `60.83 GB` Chronological Scaling Results (`1962 → 2026`, `B = 1` Unshuffled)

All runs below read the exact same `60.827 GB` (`14,850,432` steps) chronological stream once, evaluated zero-leakage (read-only cloned `L.h`) every `5,000` steps:

| Model | Params | State (`L.h`) | LR | Full-Run Med `Core4` | Best `Core4` | `val_mm` | `val_classics` | `ood_zig` | `ood_sqlite` | `era_rust` | `Future-OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D=256, L=2` | `0.46M` | `2 KiB` | `1e-3` | `2.7936` | `2.4046` | `2.2509` | `2.2257` | `2.1433` | `2.3260` | `2.4733` | `2.7750` |
| `D=256, L=4` | `0.85M` | `4 KiB` | `1e-3` | `2.5319` | `2.1510` | `2.0293` | `2.0651` | `1.8893` | `2.1004` | `2.1803` | `2.5011` |
| **`D=512, L=4`** | **`3.28M`** | **`8 KiB`** | **`5e-4`** | **`2.2928`** | **`1.9501`** | **`1.7904`** | **`1.8925`** | **`1.7207`** | **`1.9162`** | **`1.9085`** | **`2.1443`** |

*(All values in bits-per-byte, lower is better.)*

## Repository Layout

- `build.zig` — Zig build compiling `src/kernels_sm120a.zig` to PTX (`nvptx64-cuda -mcpu sm_120a`) → `ptxas -arch=sm_120a -O3` cubin embedded into the binaries.
- `src/kernels_sm120a.zig` — Blackwell `sm_120a` CUDA kernels (coalesced `32×32` corner-turn 2-pass associative prefix/suffix scans, warp-per-row zero-$\gamma$ `RMSNorm`, SMEM tiled embedding backward, fused Softmax-CE, `AdamW`, and experimental `--optimizer occam`).
- `src/cuda_sys.zig` — Minimal direct C-ABI bindings to `libcuda.so.1` and `libcublas.so.13`.
- `src/model_gpu.zig` — GPU engine, `64`-slot `CUevent`-guarded pinned DMA ring, dual-stream weight-gradient overlap, FP64 CPU reference, and atomic `.v6ckpt` persistence.
- `src/train_main.zig` — Online chronological trainer (`resolvent-train`) with zero-leakage 5-pillar and receding-horizon future-OOD evaluation.
- `src/talk_main.zig` — Pure-CPU, zero-GPU interactive byte voice (`resolvent-talk`) reading saved `.v6ckpt` files.
- `src/prove_main.zig` & `src/occam_prove_main.zig` — PTX instruction audit, FP64 finite-difference gradient verification, GPU-vs-FP64 parity, bit-exact async/sync & pause/resume proofs.
- `web_dashboard.py` — Zero-GPU-touch live web trajectory viewer (`http://localhost:8788`).

## Building

Requires Zig (`0.17.1+`) and CUDA (`ptxas`, `libcuda.so.1`, `libcublas.so.13` under `vendor/cuda/` or system library paths):

```bash
zig build --release=fast
./zig-out/bin/resolvent-prove
./zig-out/bin/resolvent-talk --ckpt checkpoints/.../latest.v6ckpt
```
