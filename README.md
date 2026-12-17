# Resolvent Transformer (`ℍ × ℍ`)

[![Language: Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d.svg)](https://ziglang.org/)
[![Target: Blackwell sm_120a](https://img.shields.io/badge/CUDA-Blackwell%20sm__120a-76b900.svg)](#5-blackwell-sm_120a-silicon-engine)
[![Dependencies: Zero Python/PyTorch](https://img.shields.io/badge/Dependencies-Zero%20Python%20%2F%20PyTorch-blue.svg)](#6-build--usage)

A minimal, **pure byte-level, `O(1)`-memory** sequence architecture built from scratch in **Pure Zig** (`~18.5k` LOC compiling directly to NVIDIA Blackwell `sm_120a` PTX/cubin + `libcuda`/`libcublas`, zero Python or PyTorch in training or inference). Full formal derivations and proofs are in [`docs/THEORY_AND_PROOFS.md`](docs/THEORY_AND_PROOFS.md).

- **One unified `ℍ × ℍ` dynamical law (`2.5 D²` params/layer):** No Softmax Attention, no `MLP/FFN`, no KV cache, no `conv1d`, no BPE tokenizer, no multi-head splitting, no `exp`/`sigmoid`/`SiLU` in the recurrence, and **zero dead rows**.
- **Non-Abelian Hurwitz Quaternion dynamics (`1D` `SU(2)` Cayley + `2D` Unitary Quaternion Householder `M = 64`):** Reaches the proven algebraic ceiling of associative normed division algebras (Frobenius 1877, Hurwitz 1898, Adams 1960), giving order-sensitive 3D rotational memory with strictly bounded spectrum ($|\lambda| \le 1$).
- **Resolvent Muon optimizer (`0` warmup, `0` gradient clipping, `0` Adam rank collapse):** Pairs 5-step Quintic Newton-Schulz orthogonalization ($U V^\top$) on all 2D operators with factored Resolvent Adam on byte embeddings/biases — delivering **`-0.268 BPB`** on Core4 and **`-0.277 BPB`** on Future-OOD over real-valued `ℝ × ℝ` + Resolvent Adam at equal `2.90M` active parameters.
- **Exact `O(1)` continuous chronological streaming:** A single never-resetting persistent state (`1.06 MB` at `1024×L8`, `8.4 MB` at `2048×L32`) trained online on raw UTF-8 bytes (`0..255`).
- **Native Polyploid Developmental Scaling ([`polyploid/`](polyploid/README.md)):** Because every 1D layer is a direct sum of independent `SU(2)` rotors ($\mathrm{SU}(2)^{D/8} \oplus \mathrm{SU}(2)^{D/8} = \mathrm{SU}(2)^{D/4}$), `1,024` parallel `39.7K`-parameter embryos evolve with **zero inter-GPU communication** (`5.20s / 50 steps` on 1× RTX 5090, CPU/GPU parity `0.000062 BPB`) and grow algebraically (`64×L2 → 2048×L64`) via polyploid doubling + haploid splicing.

---

## Verified Zero-Leakage `enwik8` & Scaling Receipts (`1× RTX 5090`)

> **Strict Zero-Leakage Protocol ([`polyploid/tools/run_rigorous_enwik8.sh`](polyploid/tools/run_rigorous_enwik8.sh)):** Official Mahoney `enwik8` split (`train = [0..90M]`, `val = [90M..95M]` for all Arena/checkpoint selection, **`test = [95M..100M]` 100% untouched** during all training). Identical `11.21M` (`512×L16×M64`) architecture & `--no-aging` Exact BPTT (`lr = 1.00e-3`), evaluated across all `4,999,968` bytes (`64 KB` windows, `19.2s`).

| Model / Compressor | Data Seen | Total FLOPs (`6·N·D`, incl. ALL 1,024 embryos) | `val_5m.bin` | **All `5M` Untouched `test_5m.bin`** |
|---|---:|---:|---:|---:|
| **`gzip` / `bzip2` / `xz` (`lzma`)** | 1 pass | — | — | `2.8211` / `2.2541` / **`2.1711`** |
| **Unhandicapped Monolithic `512×L16` (`1` pass)** | `90.1 MB` | `6.064 PFLOPs` | `2.1247 BPB` | **`2.2384 BPB`** *(beats `bzip2`)* |
| **Clean Polyploid `512×L16` (`1` pass)** | **`90.1 MB`** | **`6.912 PFLOPs`** | **`1.9348 BPB`** | **`2.0923 BPB`** *(beats `xz` · matches 3-pass!)* |
| **Unhandicapped Monolithic `512×L16` (`3` passes)** | `270.3 MB` | `18.191 PFLOPs` | `1.9561 BPB` | **`2.0888 BPB`** *(0-reset: `2.0887`)* |

- **`2.63×` Total FLOP Reduction (`62.0%` FLOPs saved):** 1-pass Polyploid (`6.912 PFLOPs` total including 100% of all `1,024` Arena embryos + Rung 1 + Rung 2) matched 3-pass Monolithic (`18.191 PFLOPs`) across all `5,000,000` untouched test bytes (`2.0923` vs `2.0888 BPB`), beating `gzip`, `bzip2`, and `xz`/`lzma` with zero tokenizer and flat `2.00 MiB` `O(1)` state.
- **Scale & Multimodal Receipts (1× RTX 5090):** `706.35M` (`2048×L64`) byte-native model (`1.9376 BPB` across 64 domains, **`0.5087 BPB`** WireGuard C) · `88.64M` (`1024×L32`) **zero-codec raw `16 kHz 8-bit μ-law` audio** (`2.8065 BPB`, Pitch Lock `0.18 → 0.31`, pure-Zig SIMD WAV synth) · White-box `SU(2)` circuits (`(` vs `)` inverse rotor `cos = -0.9978` on pure Wikipedia XML, `-1.0000` on code; `178 Hz` female `F0` pitch rotors; `12.63s` utterance clock).

---

## 1. The Master Equation (`ℍ × ℍ`)

Every input is a raw byte (`0..255`). Every layer in the entire architecture obeys **one single unified resolvent law**:

$$H_t = H_{t-1} + a_t \cdot \beta_t \cdot \big(u_t - a_t^\top H_{t-1}\big), \qquad y_t = q_t^\top H_t$$

driven by the **dissipative quaternion Cayley map** ($\mathbb{R}^4 \to \mathbb{B}(\mathbb{H})$, guaranteeing $|\mu_t| \le 1$ with zero transcendental functions):

$$\mu_t(g_t, \mathbf{w}_t) = \frac{(1 - g_t^2) - 2\mathbf{w}_t}{(1 + g_t^2)^2 + \|\mathbf{w}_t\|^2} \in \mathbb{H}, \qquad \beta_t = 1 - \mu_t$$

Alternating the slot count $M$ across depth gives two complementary dynamical regimes from the exact same equation:

- **Even layers (`1D`, $M = 1$, $a_t = q_t = 1$, `3 D²` params):** Collapses to $h_t = \mu_t \cdot h_{t-1} + (1 - \mu_t) \cdot u_t \in \mathbb{H}^{D/4}$ — $D/4$ independent non-Abelian **`SU(2)` gyroscopes** handling broadband phase, syntax, and local recurrence (eliminating `conv1d`).
- **Odd layers (`2D`, $M = 64$, $\|a_t\|_2 = \|q_t\|_2 = 1$, `2 D² + 144 D` params):** Rank-1 **unitary quaternion Householder** content-addressable working memory $H_t \in \mathbb{H}^{64 \times (D/4)}$ with exact $144$-row compact key/rotor packing (zero dead rows).

```zig
var x = E[byte];                                             // [D], tied E: [256, D]
for (layers, 0..) |*L, l| {
    const x_n = rmsNorm(x);                                  // zero-gamma RMSNorm
    const y = if ((l & 1) == 0) blk: {                       // 1D: M = 1, D/4 SU(2) Cayley rotors
        const u, const g, const w = project1D(L.W_in, L.b_g, x_n);
        const mu = quatCayley(g, w);                         // |mu| <= 1, non-Abelian
        L.h = qMul(mu, L.h) + qMul(1 - mu, u);               // [D/4] Quat
        break :blk L.h;
    } else blk: {                                            // 2D: M = 64 Unitary Quat Householder
        const u, const a, const q, const g, const w = project2D(L.W_in, L.b_g, x_n);
        const beta = 1 - quatCayley(g, w);                   // Quat Householder rotor
        L.H += outer(a, qMul(beta, u - matVecT(L.H, a)));    // [64, D/4] Quat
        break :blk matVecT(L.H, q);                          // [D]
    };
    x = x + matVec(L.W_out, y);                              // [D]
}
const logits = matVec(E, rmsNorm(x));                        // [256] raw byte logits
```

### Architectural Flow (`D = 1024, L = 8, M = 64` — `21.83M` Active Params, `1.06 MB` State)

```mermaid
flowchart TD
    IN["Raw UTF-8 Byte (0..255)"] --> EMB["Tied Embedding E [256, 1024] (0.26M)"]
    EMB --> EV["Even Layers L0, L2, L4, L6 — 1D SU(2) Cayley\nRMSNorm -> W_in [2048x1024] -> h = mu*h + (1-mu)*u -> W_out + res\n256 Quat Gyroscopes (4 KiB/layer)"]
    EV --> OD["Odd Layers L1, L3, L5, L7 — 2D Unitary Quat Householder (M=64)\nRMSNorm -> W_in [1168x1024] -> H += a*beta*(u - a^T H) -> q^T H -> W_out + res\n64x256 Quat Memory Slots (256 KiB/layer)"]
    OD --> NORM["Final Zero-Gamma RMSNorm (0 params)"]
    NORM --> HEAD["Tied LM Head E^T [1024 -> 256] (0 extra params)"]
    HEAD --> OUT["Next-Byte Distribution [256]"]
```

---

## 2. Cousins & Mathematical Lineage

Resolvent Transformer did not appear in a vacuum. Below are the exact architectural and mathematical cousins that share lineage with components of this engine — and where Resolvent diverges:

| Family / Paper | Shared Principle | Key Difference in Resolvent (`ℍ × ℍ`) |
| :--- | :--- | :--- |
| **DeltaNet / Gated DeltaNet / Qwen 4** *(Yang et al., 2024–2026)* | Rank-1 Householder / delta-rule state update ($I - \beta a a^\top$) + compact WY chunked parallelization | DeltaNet / Qwen 4 stay **real-valued (`ℝ`, `0°/180°` only)** and still require `3:1` Sparse Attention, `8 D²` MoE MLPs, and BPE. Resolvent lifts the update to **unitary quaternions (`ℍ`)** and deletes Attention & MLPs completely. |
| **Icosian (Quaternionic SSM)** *(OpenReview, Sept 2026)* | Non-Abelian 4D quaternion recurrence overcoming commutative diagonal SSM bottlenecks | Icosian applies two-sided `SO(4)` quaternions (`q_L · h · q_R`) to a **`1D` Mamba-3 SSM** with SwiGLU MLPs and AdamW. Resolvent uses minimal left `SU(2)` Cayley in `1D` (`4` gate scalars/ch) **plus** `2D` unitary quaternion Householder (`M = 64`), zero MLPs, and Resolvent Muon. |
| **RWKV-7 (Goose) & Mamba-2/3** *(Peng; Gu & Dao)* | Pure `O(1)` recurrent sequence modeling and linear-time state-space duality | Diagonal/real-valued transitions (`ℝ`/`ℂ`) still require `conv1d` and `8 D²` channel-mixing MLPs. Resolvent replaces `conv1d` with `1D` `SU(2)` layers and eliminates the MLP slab (`2.5 D²`/layer). |
| **Liquid AI (`LFM2` / `LFM3`)** *(2025–2026)* | Edge-focused sub-quadratic sequence mixing | `LFM3` is a tri-hybrid (gated short convs + sliding-window + global Attention + MLPs + BPE). Resolvent is **100% strictly `O(T)` / `O(1)` memory** with zero Attention and native raw bytes. |
| **Muon & Moonlight** *(Keller Jordan; Kimi, 2024–2025)* | Nesterov momentum + 5-step Quintic Newton-Schulz ($U V^\top$) spectral-norm updates + $0.2\sqrt{\max(R,C)}$ scaling | **Resolvent Muon** adds μP depth scaling ($\div (L/4)$), rectangular `[144 × D]` Gram NS-5 for zero-dead-row `2D` blocks, and pairs with **Resolvent Adam** on `E`/`b_g` for `warmup = 0` and `grad_clip = off`. |
| **Kalman Filtering & Predictive Coding** *(Kalman 1960; Rao & Ballard 1999)* | Innovation-driven state updates $H_t = H_{t-1} + K_t(u_t - a_t^\top H_{t-1})$ | Each `2D` layer is an exact online rank-1 quaternion Kalman filter; `L7` innovation naturally separates repetitive boilerplate (`0.978` AUROC) and random noise (`0.785` AUROC) from structured code. |
| **Hurwitz, Frobenius, Cayley & Householder** *(1877–1958)* | Associative division algebras (`ℝ → ℂ → ℍ`), unitary Cayley maps, Householder reflections | `ℍ` is the proven mathematical ceiling for associative parallel prefix scans (`𝕆` breaks associativity; `𝕊` adds zero divisors). |

---

## 3. Benchmarks & Controlled Ablations

### A. Mechanistic Expressivity Probes (`0.85M` Params, `D = 256, L = 4`)
Evaluated from scratch with zero `conv1d`, zero `MLP`, and zero `exp` (`resolvent-mslot --alt --d 256 --l 4 --m 64 --lr 2e-3 --steps-mult 2`, plus `--quat-1d --quat-2d` for `ℍ × ℍ`):

| Probe | Chance | `1D` `ℝ` (`M = 1`) | `Alt` `ℝ × ℝ` (`M = 64`) | **`Alt` `ℍ × ℍ` (`M = 64`)** |
| :--- | :---: | :---: | :---: | :---: |
| **MQAR-4 / 8 / 16 / 24** (`L = 64..160`) | `1.56%` | `26.1 / 17.5 / 12.5 / 9.2%` | **`98.5 / 99.95 / 100.0 / 100.0%`** | **`99.90 / 99.85 / 99.46 / 99.51%`** |
| **Selective Copy 16B** (`L = 256 → 1024` OOD) | `6.25%` | `22.19% / 20.24%` | `99.93% / 99.90%` | **`100.00% / 100.00%`** |
| **`S₅` Permutations** (`32 → 96` OOD) | `0.83%` | `4.81% / 1.71%` | **`100.0% / 100.0%`** | **`100.00% / 99.98%`** |
| **Dyck-3 Nested Brackets** (`L = 128 → 512` OOD) | `33.3%` | `99.41% / 98.23%` | `98.13% / 96.72%` | **`99.39% / 97.62%`** |
| **Running Parity `Z₂`** (`L = 64 → 256` OOD) | `50.0%` | **`100.0% / 100.0%`** | `100.0%` ID | **`100.00% / 100.00%`** |

### B. Controlled `25,000`-Step `ℍ × ℍ` + Resolvent Muon Ablation (`102.4 MB`, `D = 512, L = 4`)
Exact matched chronological stream (`B = 1`, `4,096 B/step`, `0` warmup, `0` grad clip). All metrics in **bits-per-byte (BPB, lower is better)**:

| Configuration (`D = 512, L = 4, M = 64`) | Active Params | Mean `Core4` | Peak `Core4` | Mean `Future-OOD` | `25k` Train EMA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ℝ × ℝ` + Resolvent Adam | `2.90M` | `3.3128` | `3.1520` | `4.1586` | `1.8722` |
| `ℍ × ℍ` + Resolvent Adam | `2.90M` | `3.3110` | `3.1490` | `4.1484` | `1.8194` |
| **`ℍ × ℍ` + Resolvent Muon (`0` dead rows)** | **`2.90M`** | **`3.0448`** | **`2.8981`** | **`3.8816`** | **`1.2582`** |
| **Net Gain (`ℝ×ℝ RAdam → ℍ×ℍ Muon`)** | **Same (`0` bloat)** | **`-0.2680` BPB** | **`-0.2539` BPB** | **`-0.2770` BPB** | **`-0.6140` BPB** |

*(Wins `5 / 5` checkpoints on every benchmark and runs faster wall-clock than Resolvent Adam: `1,037 KB/s` solo on a single RTX 5090.)*

### C. Full `60.83 GB` (`14.85M`-Step) Chronological Chronicle Reference (`1962 → 2026`)
Unshuffled `42`-stream systems/code/CS chronicle (`linux`, `unix_bsd`, `gcc`, `llvm`, `rust`, `formal_proofs`, `utzoo`, `lkml`, etc.), evaluated zero-leakage on cloned state:

| Run | Active Params | Live State | Best `Core4` | `val_mm` | `ood_sqlite` | `ood_zig` | Best `Future-OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1D` Backward Euler (`512×L4`, `100%`) | `3.28M` | `8 KiB` | `1.9501` | `1.7904` | `1.9162` | `1.7207` | `2.1443` |
| `Alt(M=1→64) ℝ×ℝ` + RAdam (`512×L4`, `100%`) | `3.28M` | `260 KiB` | `1.8013` | `1.4980` | `1.7460` | `1.6335` | `2.1371` |
| **`Alt(M=1→64) ℍ×ℍ` + Muon (`1024×L8`)** | **`21.83M`** | **`1.06 MiB`** | **`1.6558`* *(by 6.7 GB)*** | **`1.3990`** | **`1.4071`** | **`1.5802`** | **`2.1031`** |

*\*Clean equilibrium-bounded `1024×L8` run (`lr = 2.5e-4, wd = 0.05`) currently training across the full `60.83 GB` chronicle (`-0.215 BPB` better Mean Future-OOD out of the gate vs `wd = 0.001`).*

---

## 4. Weight Geometry & Why Muon + `ℍ × ℍ` Works

Direct SVD + bias analysis of the completed **`60.8 GB` `512×L4 ℝ×ℝ + RAdam`** checkpoint vs. **`4.72 GB` `1024×L8 ℍ×ℍ + Muon`** reveals two structural mechanisms:

1. **Muon eliminates Adam's `70–85%` rank collapse:**
   - Under Resolvent Adam (`60.8 GB`), `L1 2D W_in_key` collapsed to **effective rank `1.4 / 144` (`0.9%`)** with a **`s_max = 448.2`** spectral spike, and middle layers shrank to `14%–30%` of full dimension (`stable_rank = 10–27`).
   - Under **Resolvent Muon**, orthogonal `U V^\top` updates keep every middle weight matrix (`L1–L6`) at **`43%–63%` effective rank** (`stable_rank = 63–147`, clean `s_max = 11–25`), expanding cleanly from input (`L0 W_out = 646 / 1024`) and funneling into the byte logit manifold (`L7 W_out = 118 / 1024`).
2. **Spontaneous 4-stage `SU(2)` memory hierarchy (`L1 → L7`):**
   - **`L1` (Fast Syntax):** `12.2%` retention, **`118.1°`** 3D quaternion turn, key rank `10.5 / 144`.
   - **`L3` (Mid Context):** `51.8%` retention, **`41.3°`** turn, key rank `14.1 / 144`.
   - **`L5` (Long-Term Core):** **`87.6%`** retention, **`92.1°`** orthogonal quarter-turn in `SU(2)`, key rank **`73.1 / 144`** (`52×` richer than Adam's collapsed `L1`!).
   - **`L7` (Logit Readout):** `35.5%` retention, **`45.9°`** turn, key rank `65.6 / 144`.
   - **Spectral Equilibrium Law:** In `muon_apply_update`, outward push $\eta_{\text{muon}} = (0.2\sqrt{D} / (L/4))\eta$ balances inward decay $\eta\cdot\text{wd}\cdot\|W\|_{\text{op}}$ at $\|W\|_{\text{op}}^{\max} = \frac{0.2\sqrt{D}}{(L/4)\,\text{wd}}$ — independent of step count $t$, enabling permanently bounded $t \to \infty$ continual learning.

---

## 5. Blackwell `sm_120a` Silicon Engine

- **Work-Efficient Quaternion WY-Blelloch Scan (`q2dKoggeStoneScan`):** Compresses `4,096`-byte `M = 64` quaternion Householder recurrences into `128` parallel `32`-byte chunks (`128×128` block-quaternion `T_inv_L` + `256×256` real-expanded TF32 Tensor-Core Blelloch tree).
- **`A_tree` Transpose Reuse in Backward (`0` `A@A` GEMMs in backward):** Reuses forward's exact prefix tree via `CUBLAS_OP_T`, speeding up `scan_bwd` by **`2.13×`** (`0.294 ms → 0.138 ms`) with `FP64` finite-difference gradient cosine **`0.999999`** (`max diff = 5.78e-6`).
- **Full-Step CUDA Graph Capture:** Captures the entire forward + backward + batched Muon step (`cuStreamBeginCapture_v2` / `cuGraphLaunch`) to eliminate host launch latency.
- **Selective L2 SRAM Pinning:** Pins hot `BF16` weights + persistent `O(1)` state inside Blackwell's `96 MiB` L2 cache (`43.63 MiB / 96 MiB` at `1024×L8`, `222.2 KB/s` solo on 1× RTX 5090).

---

## 6. Build & Usage

Requires **Zig `0.17.1+`** and **CUDA** (`ptxas`, `libcuda`, `libcublas` — auto-detected from `vendor/cuda/` or `/usr/local/cuda`). Defaults to Blackwell `sm_120a`; pass `-Darch=sm_89` (RTX 4090), `-Darch=sm_90` (H100), or `-Darch=sm_100a` (B200) for other NVIDIA GPUs.

```bash
# Build all binaries (Zig -> PTX -> cubin; add -Darch=sm_100a for B200 or -Darch=sm_90 for H100)
zig build --release=fast

# Run all 4 mathematical & FP64 gradient proof suites (zero external dataset required)
zig build prove-all --release=fast

# Run the H x H 6-probe mechanistic suite (MQAR-24, Selective Copy, S5, Dyck-3, Parity)
zig build probes-hxh --release=fast

# Train H x H Flagship (1024xL8, 21.83M active params, Resolvent Muon, 0 warmup, 0 grad clip)
zig build train-hxh --release=fast

# Pure-CPU zero-GPU byte inference (~1,000 B/s; supports 1D, Alt-M R x R, and Alt-M H x H)
zig build talk-hxh --release=fast -- --prompt "int main(void) {" --bytes 256

# Launch live ML Observatory Web UI (http://localhost:8788, zero GPU touch)
python3 web_dashboard.py
```

---

## 7. Repository Layout

| Path | Role |
| :--- | :--- |
| `docs/THEORY_AND_PROOFS.md` | Formal mathematical proofs (Unitarity, Hurwitz ceiling, WY-Blelloch `A_tree` adjoint, Muon equilibrium, falsified epicycles) |
| `build.zig` | Compiles all `.zig` PTX kernel modules to `sm_120a` cubins and builds every binary |
| `src/kernels_pk_sm120a.zig` | `1D` `SU(2)` Cayley scans, `2D` unitary quaternion Householder WY-Blelloch, batched Muon NS-5, and `M = D²` Product-Key kernels |
| `src/kernels_sm120a.zig` | Zero-$\gamma$ `RMSNorm`, fused Softmax-CE, `1D` real Householder scans, `AdamW`, and `Resolvent Adam` |
| `src/kernels_mslot_sm120a.zig` | Real-valued `M`-slot Householder WY prep, `32×32` `T⁻¹`, and `128`-chunk scan |
| `src/mslot_model.zig` | Unified `Alt (M=1 → M=64)` `ℝ×ℝ` / `ℍ×ℍ` GPU engine, CUDA Graph capture, `A_tree` reuse, Resolvent Muon, and atomic v2 checkpoints |
| `src/train_main.zig` | Online chronological byte trainer (`resolvent-train`) with zero-leakage Core4 & receding-horizon Future-OOD evals |
| `src/talk_main.zig` | Zero-GPU pure-CPU byte inference (`resolvent-talk`) |
| `src/cuda_sys.zig` | Minimal C-ABI bindings to `libcuda` and `libcublas` |
| `src/prove_main.zig` / `pk_prove_main.zig` / `resolvent_adam_prove_main.zig` | PTX instruction audits, `FP64` finite-difference gradient proofs, and bit-exact resume proofs |
| `src/mslot_bench_main.zig` / `probes_main.zig` | Mechanistic probe suites (`MQAR`, `Selective Copy`, `S₅`, `Dyck-3`, `Parity`) |
| `web_dashboard.py` | Zero-GPU ML Observatory web dashboard (EMA smoothing, Log/Linear MB, multi-run overlay, leaderboard, live tail) |
