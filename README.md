# Resolvent Transformer

A minimal, byte-level sequence architecture built from scratch in **Pure Zig** (`nvptx64-cuda` targeting Blackwell `sm_120a` + direct `libcuda` / `libcublas`, zero Python or PyTorch in training or inference).

- **One equation, zero bloat:** No `MLP/FFN`, no `KV` cache, no `conv1d`, no `exp`/`sigmoid`/`SiLU` in the model or optimizer, and no multi-head splits.
- **Exact `O(1)` persistent memory:** A single continuous, never-resetting state (`130 KiB` at `D=256, L=4`; `260 KiB` at `D=512, L=4`) trained online on raw bytes (`0..255`).
- **Full mechanistic expressivity at `0.85M` params:** `100%` `MQAR-24`, `99.9%` `4×`-OOD Selective Copy, `100%` `3×`-OOD `S₅` state tracking, and `96.7%` OOD `Dyck-3` brackets.
- **Bare-metal Blackwell `sm_120a` runtime:** `128`-chunk bank-conflict-free associative WY scan (`0` atomics, `1.09 MB/s` at `D=512, L=4`, `44.33 MiB` L2-pinned) + pure-CPU `resolvent-talk` (`~8,500 B/s`, `0` GPU).

---

## 1. Architecture

Every token is a raw byte (`0..255`). Every layer applies the **Householder Resolvent** with rational step size $\beta_t = \frac{2g_t^2}{1 + g_t^2} \in [0, 2)$:

$$H_t = H_{t-1} + \frac{2g_t^2}{1 + g_t^2}\,a_t\,(u_t - a_t^T H_{t-1})^T, \qquad y_t = q_t^T H_t \qquad (\|a_t\|_2 = \|q_t\|_2 = 1)$$

Because $\beta_t \in [0, 2)$, the effective transition eigenvalue $1 - \beta_t = \frac{1 - g_t^2}{1 + g_t^2} \in (-1, 1]$ spans **signed reflections** while preserving **exact unit DC gain** ($a + b \equiv 1$, zero low-frequency blowup) and an **$O(g^2)$ noise deadzone**.

The architecture simply alternates the slot count $M$ of that exact same equation across layers:

- **Even layers (`M = 1`, `h ∈ ℝ^D`):** 1D Householder Resolvent — handles multi-scale token shifting, syntax, and depth tracking (eliminating `conv1d`).
- **Odd layers (`M = 64`, `H ∈ ℝ^{64 × D}`):** 2D Householder Resolvent — provides `64`-slot self-evicting content-addressable working memory and non-abelian group state.

```zig
var x = E[byte];                                                 // [D], tied E: [256, D]
for (layers, 0..) |*L, l| {
    const x_n = rmsNorm(x);                                      // zero-gamma RMSNorm
    const y = if ((l & 1) == 0) blk: {                           // M = 1 (even layers)
        const u, const g_raw = matVecSplit(L.W_in, x_n);         // [D], [D]
        const g = g_raw + L.b_g;
        L.h = ((1.0 - g * g) * L.h + 2.0 * g * g * u) / (1.0 + g * g);
        break :blk L.h;
    } else blk: {                                                // M = 64 (odd layers)
        const u, const a, const q, const g = projectAndL2Norm(L.W_in, L.b_g, x_n);
        const beta = (2.0 * g * g) / (1.0 + g * g);
        L.H += beta * outer(a, u - matVecT(L.H, a));             // [M, D]
        break :blk matVecT(L.H, q);                              // [D]
    };
    x = x + matVec(L.W_out, y);                                  // [D]
}
const scores = matVec(E, rmsNorm(x));                            // [256] byte logits
```

### Architectural Layout Map (`D=512, L=4, M=64`)

```mermaid
flowchart TD
    IN["Raw Byte Input (0..255)"] --> EMB["Tied Embedding E [256, 512]"]
    EMB --> L0["Layer 0 — 1D Householder (M=1)\nRMSNorm -> W_in -> h += β(u - h) -> W_out + res\nState h: [512] (2 KiB)"]
    L0 --> L1["Layer 1 — 2D Householder (M=64)\nRMSNorm -> W_in -> H += β a(u - aᵀH)ᵀ -> qᵀH -> W_out + res\nState H: [64, 512] (128 KiB)"]
    L1 --> L2["Layer 2 — 1D Householder (M=1)\nRMSNorm -> W_in -> h += β(u - h) -> W_out + res\nState h: [512] (2 KiB)"]
    L2 --> L3["Layer 3 — 2D Householder (M=64)\nRMSNorm -> W_in -> H += β a(u - aᵀH)ᵀ -> qᵀH -> W_out + res\nState H: [64, 512] (128 KiB)"]
    L3 --> NORM["Final Zero-γ RMSNorm (0 params)"]
    NORM --> HEAD["Tied LM Head Eᵀ [512 -> 256]"]
    HEAD --> OUT["Next-Byte Logits [256]"]
```

```text
ResolventTransformerForCausalLM(
  (embed_tokens): TiedByteEmbedding(256, 512)                              # 131,072 params
  (layers): ModuleList(
    (0, 2): 2 x HouseholderResolvent1DLayer(                               # M = 1 (even layers)
      (norm): ZeroGammaRMSNorm(512, eps=1e-6)                              # 0 params
      (W_in): Linear(512 -> 1024, bias=False)                              # 524,288 params  [u:512, g_raw:512]
      (b_g):  Parameter(512)                                               # 512 params      (log-spaced 0.02..2.0)
      (state): PersistentVector(h=[512], fp32)                             # 2 KiB / layer   (never resets)
      (W_out): Linear(512 -> 512, bias=False)                              # 262,144 params
    )
    (1, 3): 2 x HouseholderResolvent2DLayer(                               # M = 64 (odd layers)
      (norm): ZeroGammaRMSNorm(512, eps=1e-6)                              # 0 params
      (W_in): Linear(512 -> 1024, bias=False)                              # 524,288 params  [u:512, a:64, q:64, g:1]
      (b_g):  Parameter(512)                                               # 512 params      (b_g[0]=1.0)
      (state): PersistentSlots(H=[64, 512], fp32)                          # 128 KiB / layer (never resets)
      (W_out): Linear(512 -> 512, bias=False)                              # 262,144 params
    )
  )
  (final_norm): ZeroGammaRMSNorm(512, eps=1e-6)                            # 0 params
  (lm_head): TiedLinear(512 -> 256, weight=embed_tokens.weight)            # 0 extra params
)
# Total Parameters: 3,278,848 (3.28M) | Active Persistent State: 260 KiB | MLP: 0 | conv1d: 0 | Heads: 0
```

---

## 2. What Is Removed

| Component | Standard Transformer / Modern SSM | Resolvent Transformer |
| :--- | :--- | :--- |
| **Tokenization** | BPE (`32k–128k` vocab) | Raw bytes (`256` vocab, tied `E`) |
| **MLP / FFN** | `~67%` of parameters (`SwiGLU`/`GeLU`) | **None (`0`)** |
| **KV Cache** | `O(T)` growing memory | **None (`O(1)` persistent `H`)** |
| **Short Conv (`conv1d`)** | Required by Mamba / DeltaNet / GDN | **None (`0`)** — replaced by `M = 1` layers |
| **Transcendental Gates** | `exp`, `sigmoid`, `SiLU`, `softplus` | **None (`0`)** — purely rational $\frac{2g^2}{1+g^2}$ |
| **Multi-Head Splitting** | `n_heads` with per-head projections | **None (`0`)** |
| **LR Schedule / Warmup** | Cosine decay + warmup + clip threshold | **None (`0`)** with `Resolvent Adam` |
| **Runtime Stack** | Python + PyTorch + Triton | **Pure Zig** → `sm_120a` cubin + `libcublas` |

---

## 3. Mechanistic Probes (`0.85M` Params)

Evaluated from scratch on RTX 5090 (`D=256, L=4`, `AdamW`, zero `conv1d`, zero `MLP`, zero `exp`):

| Probe | Chance | `1D` Householder (`M=1`) | **`Alt (M=1 → M=64)`** (`130 KiB` state) |
| :--- | :---: | :---: | :---: |
| **MQAR-4 / 8 / 16 / 24** (`L=64..160`) | `1.56%` | `26.1 / 17.5 / 12.5 / 9.2%` | **`98.5 / 99.95 / 100.0 / 100.0%`** |
| **Selective Copy 16B** (`L=256` → `1024` OOD) | `6.25%` | `22.19%` / `20.24%` | **`99.93%` / `99.90%`** |
| **`S₅` Permutations** (`32` → `96` OOD) | `0.83%` | `4.81%` / `1.71%` | **`100.0%` / `100.0%`** |
| **Dyck-3 Nested Brackets** (`L=128` → `512, d≤22` OOD) | `33.3%` | **`99.41%` / `98.23%`** | **`98.13%` / `96.72%`** |
| **Running Parity `Z₂`** (`L=64` → `256` OOD) | `50.0%` | **`100.0%` / `100.0%`** | **`100.0%`** ID |

### Long-Horizon Episodic Memory (`M = D²` Product-Key Sparse Householder)

Replacing a single odd layer with **`M = D²` Product-Key Sparse Householder** (`top-8 × top-8 = 64` active slots out of `D²`, `0` atomics, `0` `H_hist` VRAM via exact algebraic reverse un-update `H_{t-1} = H_t - w_a δ^T`, `FP64` gradient cosine `0.999999`) breaks right through dense `M = 64`'s 64-slot wall on far-horizon recall (`D=128, L=4`):

| Probe | Dense `M=64` | **`PK M=D²` (`16,384` slots)** |
| :--- | :---: | :---: |
| **`MQAR-96 @ L=384`** *(past 64-slot wall)* | `71.88%` (`CE 0.7283`) | **`81.18%` (`CE 0.5043`)** |
| **`Far-MQAR-96 @ L=1024`** *(`~760`-token distractor gap)* | `0.00%` (`CE 4.7065`) | **`75.93%` (`CE 0.6514`, `-4.05` nats)** |

---

## 4. Real-Corpus Results (`1962 → 2026` Chronological Stream)

All runs read a strictly chronological, unshuffled `60.83 GB` stream (`B = 1`, `4,096` bytes/step, single never-resetting state) and are evaluated zero-leakage (read-only cloned state) every `5,000` steps. All metrics are **bits-per-byte (BPB, lower is better)**.

### Matched `100,000`-Step Ablation (`409.6 MB`, `1962 → 1983`, `D=512, L=4, 3.28M` params)

Isolates each architectural step at identical parameter count: positive-only `1D` **Backward Euler** ($\beta = \frac{g^2}{1+g^2} \in [0, 1)$, strictly positive eigenvalues, `Parity OOD = 49.3%`) → signed `1D` **Householder** ($\beta = \frac{2g^2}{1+g^2} \in [0, 2)$, signed reflections, `Parity OOD = 100.0%`) → **Alternating `M=1 → M=64` Householder**:

| Metric (`5k..100k`) | `1D` Backward Euler | `1D` Householder | **`Alt (M=1 → M=64)` Householder** | Gain vs Euler |
| :--- | :---: | :---: | :---: | :---: |
| **Mean `Core4` BPB** | `3.2337` | `3.1581` | **`2.9730`** | **`-0.2606` BPB** |
| **Best `Core4` BPB** | `2.7607` | `2.7264` | **`2.5477`** | **`-0.2130` BPB** |
| **Mean `Future-OOD` BPB** | `3.9603` | `3.8875` | **`3.7999`** | **`-0.1604` BPB** |
| **1983 Shift Spike (`step 100k`)** | `3.6737` | `3.5816` | **`2.9127`** | **`-0.7610` BPB (`2.5×` less forgetting)** |
| **Checkpoint Win Rate** | — | `19 / 20` | **`20 / 20`** | — |

### Full `60.83 GB` (`14.85M`-Step) `1D` Scaling Reference

| Model (`1D` Backward Euler) | Params | State (`L.h`) | LR | Med `Core4` | Best `Core4` | `val_mm` | `val_classics` | `ood_zig` | `ood_sqlite` | `era_rust` | `Future-OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D=256, L=2` | `0.46M` | `2 KiB` | `1e-3` | `2.7936` | `2.4046` | `2.2509` | `2.2257` | `2.1433` | `2.3260` | `2.4733` | `2.7750` |
| `D=256, L=4` | `0.85M` | `4 KiB` | `1e-3` | `2.5319` | `2.1510` | `2.0293` | `2.0651` | `1.8893` | `2.1004` | `2.1803` | `2.5011` |
| **`D=512, L=4`** | **`3.28M`** | **`8 KiB`** | **`5e-4`** | **`2.2928`** | **`1.9501`** | **`1.7904`** | **`1.8925`** | **`1.7207`** | **`1.9162`** | **`1.9085`** | **`2.1443`** |

---

## 5. Optimizer & Silicon Engine

### Resolvent Adam (`--optimizer resolvent-adam`)
A clock-free, threshold-free optimizer using rank-1 factored second moments (`r_i c_j / mean(c)`, `14` bytes/param instead of `18`) and a strictly bounded `1D` resolvent step:

$$\Delta w = -\eta \cdot \frac{m}{\sqrt{v + m^2 + \sigma_0^2}} - \eta \lambda w$$

No bias-correction clock, no LR warmup, and unconditional unit-norm gradient scaling — keeping online continual training permanently plastic without gradient spikes.

### Blackwell `sm_120a` Execution
- **128-Chunk Associative WY Scan:** Collapses the `4,096`-token `M=64` serial recurrence into `128` parallel `32`-token chunks (`cuBLAS` batched GEMMs + bank-conflict-free `sm_M64[64*65]` SMEM inter-chunk scan, `0` atomics, `0` `div.u32`).
- **Throughput (`D=512, L=4, Alt M=1 → M=64`):** **`1.09 MB/s`** (`3.9 GB/hr`) on a single RTX 5090, with the entire `44.33 MiB` persistent model + optimizer + state arena pinned inside the `96 MiB` L2 cache.
- **Verified Determinism:** `FP64` finite-difference gradient cosine `0.999935`, `0` slow FP32 divisions in PTX, and **SHA-256 bit-exact** atomic checkpoint save/resume (`RTRANCKP` v1 & v2).

---

## 6. Build & Usage

Requires **Zig `0.17.1+`** and **CUDA** (`ptxas`, `libcuda`, `libcublas` — auto-detected from `vendor/cuda/` or `/usr/local/cuda`). Defaults to Blackwell `sm_120a`; pass `-Darch=sm_89` (RTX 4090) or `-Darch=sm_90` (H100) for other NVIDIA GPUs.

```bash
# Build all binaries (compiles Zig -> PTX -> cubin; add -Darch=sm_89 or -Darch=sm_90 if not on Blackwell)
zig build --release=fast

# Run mathematical & determinism proof suites (zero external dataset needed)
./zig-out/bin/resolvent-prove
./zig-out/bin/resolvent-adam-prove
./zig-out/bin/resolvent-mslot --alt --proof-only
./zig-out/bin/resolvent-pk-prove

# Run mechanistic probe suite & Far-Horizon MQAR-96 A/B (zero external dataset needed)
./zig-out/bin/resolvent-mslot --alt --d 256 --l 4 --m 64 --lr 2e-3 --steps-mult 2
./zig-out/bin/resolvent-pk-prove --far-mqar

# Train Alt (M=1 -> M=64) with Resolvent Adam
./zig-out/bin/resolvent-train \
  --alt-m 64 --optimizer resolvent-adam \
  --d 512 --l 4 --batch-bytes 4096 --lr 5e-4 --wd 0.01 \
  --eval-every 5000 --save-every 5000 --ckpt-dir checkpoints/altm64

# Interactive pure-CPU inference (~8,500 B/s, 0 GPU; supports both 1D and Alt-M checkpoints)
./zig-out/bin/resolvent-talk --ckpt checkpoints/altm64/latest.v6ckpt --prompt "The " --bytes 256
```

---

## 7. Repository Layout

| Path | Role |
| :--- | :--- |
| `build.zig` | Compiles `src/kernels_sm120a.zig` & `src/kernels_mslot_sm120a.zig` to `sm_120a` cubins and builds all binaries |
| `src/kernels_sm120a.zig` | `1D` Householder corner-turn scans, zero-$\gamma$ `RMSNorm`, fused Softmax-CE, `AdamW`, and `Resolvent Adam` |
| `src/kernels_mslot_sm120a.zig` | `M`-slot Householder chunked WY prep, `32×32` exact `T⁻¹`, bank-conflict-free `128`-chunk scan, and backward |
| `src/kernels_pk_sm120a.zig` | `M = D²` Product-Key sparse Householder (`top-8×8`, reversible `0`-`H_hist` bwd) & rational depth-res kernels |
| `src/pk_prove_main.zig` | `FP64` proof (`cos=0.999999` / `1.000000`) & `MQAR-96` / `Far-MQAR-96 @ L=1024` A/B (`resolvent-pk-prove`) |
| `src/cuda_sys.zig` | Minimal C-ABI bindings to `libcuda.so.1` and `libcublas.so.13` (including strided batched GEMM) |
| `src/model_gpu.zig` | `1D` GPU engine, `64`-slot `CUevent`-guarded pinned DMA ring, `FP64` reference, and v1 checkpoints |
| `src/mslot_model.zig` | `Alt (M=1 → M=64)` GPU engine, `Resolvent Adam` integration, and v2 atomic checkpoints |
| `src/train_main.zig` | Online chronological trainer (`resolvent-train`) with zero-leakage 5-pillar & receding-horizon OOD evals |
| `src/talk_main.zig` | Pure-CPU, zero-GPU byte inference (`resolvent-talk`) for v1 (`1D`) and v2 (`Alt-M`) checkpoints |
| `src/prove_main.zig` | PTX instruction audit, `FP64` finite-difference proof, and bit-exact resume proof (`resolvent-prove`) |
| `src/resolvent_adam_prove_main.zig` | `Resolvent Adam` `FP64` parity & determinism proof (`resolvent-adam-prove`) |
| `src/mslot_bench_main.zig` | `M`-slot `FP64` gradient proof & mechanistic probe runner (`resolvent-mslot`) |
| `src/probes_main.zig` | `1D` 6-probe mechanistic benchmark suite (`resolvent-probes`) |
| `web_dashboard.py` | Zero-GPU live web trajectory viewer (`http://localhost:8788`) |
