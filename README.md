# Resolvent Transformer

A minimal `7`-line byte-level sequence architecture implemented from scratch in **Pure Zig** (`nvptx64-cuda` targeting Blackwell `sm_120a` + `libcuda` / `libcublas`, zero Python or PyTorch in training or inference).

## Architecture (`7` Lines)

Every token is a raw byte (`0..255`). Each layer holds a single `1D` persistent state vector `L.h` (`[D]` floats) updated via the **1D Householder Resolvent** ($\beta = \frac{2g^2}{1+g^2} \in [0, 2)$, signed eigenvalues $a = \frac{1-g^2}{1+g^2} \in (-1, 1]$, exact unit DC gain $a + b \equiv 1$, and $O(g^2)$ noise deadzone), with zero-$\gamma$ `RMSNorm`, no `Q/K/V` attention, no `KV` cache, no `MLP/FFN`, and no `exp`/`sigmoid` gates:

```zig
var x = E[byte];                                                 // [D], tied E: [256, D]
for (layers) |*L| {
    const x_n = rmsNorm(x);                                      // zero-gamma RMSNorm
    const u, const g_raw = matVecSplit(L.W_in, x_n);             // [D], [D]
    const g = g_raw + L.b_g;                                     // [D]
    L.h = ((1.0 - g * g) * L.h + 2.0 * g * g * u) / (1.0 + g * g); // 1D Householder Resolvent
    x = x + matVec(L.W_out, L.h);                                // [D]
}
const scores = matVec(E, rmsNorm(x));                            // [256] byte logits
```

Trained online (`B = 1`, `4,096` bytes/step, single indivisible never-resetting `L.h`) with standard Softmax Cross-Entropy and decoupled `AdamW` using width-scaled learning rate `lr = 0.256 / D`.

## Full `60.83 GB` Chronological Scaling Results (`1962 → 2026`, `B = 1` Unshuffled)

All runs below read the exact same `60.827 GB` (`14,850,432` steps) chronological stream once, evaluated zero-leakage (read-only cloned `L.h`) every `5,000` steps:

| Model | Params | State (`L.h`) | LR | Full-Run Med `Core4` | Best `Core4` | `val_mm` | `val_classics` | `ood_zig` | `ood_sqlite` | `era_rust` | `Future-OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D=256, L=2` | `0.46M` | `2 KiB` | `1e-3` | `2.7936` | `2.4046` | `2.2509` | `2.2257` | `2.1433` | `2.3260` | `2.4733` | `2.7750` |
| `D=256, L=4` | `0.85M` | `4 KiB` | `1e-3` | `2.5319` | `2.1510` | `2.0293` | `2.0651` | `1.8893` | `2.1004` | `2.1803` | `2.5011` |
| **`D=512, L=4`** | **`3.28M`** | **`8 KiB`** | **`5e-4`** | **`2.2928`** | **`1.9501`** | **`1.7904`** | **`1.8925`** | **`1.7207`** | **`1.9162`** | **`1.9085`** | **`2.1443`** |

*(All values in bits-per-byte, lower is better. Full-run table above used the original positive Backward Euler update $\beta = \frac{g^2}{1+g^2}$.)*

## Alternating (`M = 1 → M = 64`) Householder Resolvent (`--alt-m 64`)

Generalizing the exact same Householder Resolvent equation from `1` slot (`M = 1`, `h ∈ ℝ^D`) to `M` addressable slots (`H ∈ ℝ^{M × D}`) with unit address/query vectors (`‖a‖₂ = ‖q‖₂ = 1`):

$$H_t = H_{t-1} + \frac{2g_t^2}{1 + g_t^2}\,a_t\,(u_t - a_t^T H_{t-1})^T, \qquad y_t = q_t^T H_t$$

Alternating **`M = 1`** (native multi-scale token shift + syntax, eliminating `conv1d`) and **`M = 64`** (self-evicting `64`-slot content-addressable working memory + non-abelian group state) — still with **zero `MLP/FFN`, zero `conv1d`, zero `exp`, and zero `n_heads`** — beats pure `1D` across **`20 / 20`** matched real-corpus checkpoints at identical `3.28M` parameters:

### Matched `100,000`-Step (`409.6 MB`, `1962 → 1983`) Real-Corpus A/B (`D=512, L=4, 3.28M params, lr=5e-4`)

| Metric (`5k..100k`) | `1D` Backward Euler | `1D` Householder | **`Alt (M=1 → M=64)` Householder** | Gain vs Euler |
|---|---:|---:|---:|---:|
| **Mean `Core4` BPB** | `3.2337` | `3.1581` (`-0.0756`) | **`2.9730`** | **`-0.2606` BPB** |
| **Best `Core4` BPB** | `2.7607` | `2.7264` (`-0.0343`) | **`2.5477`** | **`-0.2130` BPB** |
| **Mean `Future-OOD` BPB** | `3.9603` | `3.8875` (`-0.0728`) | **`3.7999`** | **`-0.1604` BPB** |
| **1983 Spike (`step 100k` C4)** | `3.6737` | `3.5816` | **`2.9127`** | **`-0.7610` BPB (`2.5×` less forgetting)** |
| **Checkpoint Win Rate** | — | `19 / 20` | **`20 / 20`** | — |

## Mechanistic Probe Profile (`resolvent-probes` & `resolvent-mslot`)

Evaluated from scratch on RTX 5090 (`0.85M` params, `D=256, L=4`, `AdamW`):

| Probe | Chance | `1D` Householder (`M=1`) | **`Alt (M=1 → M=64)`** (`130 KiB` state) |
|---|---:|---:|---:|
| **MQAR-4 / 8 / 16 / 24** (`L=64..160`) | `1.56%` | `26.1 / 17.5 / 12.5 / 9.2%` | **`98.5 / 99.95 / 100.0 / 100.0%`** |
| **Selective Copy 16B** (`L=256` → `1024` OOD) | `6.25%` | `22.19%` / `20.24%` | **`99.93%` / `99.90%`** |
| **`S₅` Permutations** (`32` → `96` OOD) | `0.83%` | `4.81%` / `1.71%` | **`100.0%` / `100.0%`** |
| **Dyck-3 Nested Brackets** (`L=128` → `512 d≤22` OOD) | `33.3%` | **`99.41%` / `98.23%`** | **`98.13%` / `96.72%`** |
| **Running Parity `Z₂`** (`L=64` → `256` OOD) | `50.0%` | **`100.0%` / `100.0%`** | **`100.0%`** ID |

## Repository Layout

- `build.zig` — Zig build compiling `src/kernels_sm120a.zig` to PTX (`nvptx64-cuda -mcpu sm_120a`) → `ptxas -arch=sm_120a -O3` cubin embedded into the binaries.
- `src/kernels_sm120a.zig` & `src/kernels_mslot_sm120a.zig` — Blackwell `sm_120a` CUDA kernels (`1D` coalesced corner-turn scans, `512`-CTA register-resident `M`-slot Householder state passes + chunked WY kernels, warp-per-row zero-$\gamma$ `RMSNorm`, SMEM tiled embedding backward, fused Softmax-CE, `AdamW`, and `Resolvent Adam`).
- `src/cuda_sys.zig` — Minimal direct C-ABI bindings to `libcuda.so.1` and `libcublas.so.13` (including `cublasGemmStridedBatchedEx`).
- `src/model_gpu.zig` & `src/mslot_model.zig` — GPU engines for `1D` and `Alt (M=1 → M=64)` Householder Resolvent, `64`-slot `CUevent`-guarded pinned DMA ring, FP64 CPU reference, and atomic `.v6ckpt` persistence.
- `src/train_main.zig` — Online chronological trainer (`resolvent-train`, supports `--alt-m 64`) with zero-leakage 5-pillar and receding-horizon future-OOD evaluation.
- `src/talk_main.zig` — Pure-CPU, zero-GPU interactive byte voice (`resolvent-talk`) reading saved `.v6ckpt` files.
- `src/prove_main.zig`, `src/resolvent_adam_prove_main.zig`, & `src/mslot_bench_main.zig` — PTX instruction audit, FP64 finite-difference gradient verification, GPU-vs-FP64 parity, bit-exact determinism proofs, and `M`-slot probe suite (`resolvent-mslot`).
- `src/probes_main.zig` — 6-probe mechanistic benchmark suite for `1D` (`resolvent-probes`).
- `web_dashboard.py` — Zero-GPU-touch live web trajectory viewer (`http://localhost:8788`).

## Building

Requires Zig (`0.17.1+`) and CUDA (`ptxas`, `libcuda.so.1`, `libcublas.so.13` under `vendor/cuda/` or system library paths):

```bash
zig build --release=fast
./zig-out/bin/resolvent-prove
./zig-out/bin/resolvent-adam-prove
./zig-out/bin/resolvent-mslot --alt --d 256 --l 4 --m 64 --lr 2e-3 --steps-mult 2
./zig-out/bin/resolvent-talk --ckpt checkpoints/.../latest.v6ckpt
```
