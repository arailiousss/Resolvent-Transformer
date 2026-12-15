# Mathematical Foundations & Formal Proofs — Resolvent Transformer (`ℍ × ℍ`)

This document provides complete, self-contained mathematical proofs for every component of the **Resolvent Transformer (`ℍ × ℍ`)** and **Resolvent Muon** optimizer, establishing:
1. Why the dynamics are unconditionally norm-bounded ($|\lambda| \le 1$) without transcendental activations or clipping;
2. Why `ℍ` (`4D` quaternions) is the exact algebraic ceiling for associative parallel-scan sequence models;
3. Why `1D` and `2D` layers obey a single unified online Kalman / Householder resolvent law;
4. Why backward `A_tree` transpose reuse is algebraically exact;
5. Why **Resolvent Muon** prevents Adam's spectral rank collapse and admits a step-independent $t \to \infty$ continual-learning equilibrium;
6. Why raw-byte Resolvent costs fewer FLOPs per word than a BPE Transformer;
7. Which candidate extensions were **empirically falsified and rejected** under strict Occam's Razor.

---

## Notation & Algebra of Quaternions ($\mathbb{H}$)

Let $\mathbb{H} = \{q = q_r + q_x \mathbf{i} + q_y \mathbf{j} + q_z \mathbf{k} : q_r, q_x, q_y, q_z \in \mathbb{R}\}$ with Hamilton multiplication rules:
$$\mathbf{i}^2 = \mathbf{j}^2 = \mathbf{k}^2 = \mathbf{i}\mathbf{j}\mathbf{k} = -1$$
For $q = (q_r, \mathbf{v}) \in \mathbb{R} \times \mathbb{R}^3$, define its conjugate $\bar{q} = (q_r, -\mathbf{v})$ and Euclidean norm $|q| = \sqrt{q\bar{q}} = \sqrt{q_r^2 + \|\mathbf{v}\|_2^2}$. Multiplication is **associative** ($(pq)r = p(qr)$), **norm-multiplicative** ($|pq| = |p|\,|q|$), and **non-commutative** ($pq \neq qp$ whenever $\mathbf{v}_p \times \mathbf{v}_q \neq 0$).

---

## Theorem 1 — Unconditional Boundedness & Unitary Limit of the Dissipative Quaternion Cayley Map

**Definition (Quaternion Cayley Map).** For unconstrained inputs $(g, \mathbf{w}) \in \mathbb{R} \times \mathbb{R}^3$, define $p = 1 + g^2 \ge 1$ and $z := g^2 + \mathbf{w} \in \mathbb{H}$ ($\operatorname{Re}(z) = g^2 \ge 0$). The dissipative quaternion Cayley transform is:
$$\mu(g, \mathbf{w}) := (1 - z)(1 + z)^{-1} = \frac{1 - g^4 - \|\mathbf{w}\|_2^2 - 2\mathbf{w}}{(1 + g^2)^2 + \|\mathbf{w}\|_2^2} \in \mathbb{H}, \qquad \beta(g, \mathbf{w}) := 1 - \mu(g, \mathbf{w})$$
In `quatCayleyMu(g, wx, wy, wz)` (`src/kernels_pk_sm120a.zig:1537`), this is computed in 1 reciprocal with zero transcendental ops:
$$p = 1 + g^2, \qquad \text{inv} = \frac{1}{p^2 + \|\mathbf{w}\|_2^2}, \qquad \mu_r = 2 p \cdot \text{inv} - 1, \qquad \boldsymbol{\mu}_v = -2\mathbf{w} \cdot \text{inv}$$
*(Algebraic check: $2p\cdot\text{inv} - 1 = \frac{2(1+g^2) - (1+g^2)^2 - \|\mathbf{w}\|^2}{(1+g^2)^2 + \|\mathbf{w}\|^2} = \frac{1 - g^4 - \|\mathbf{w}\|^2}{(1+g^2)^2 + \|\mathbf{w}\|^2}$.)*

**Proof of Unconditional Boundedness:**
Computing the exact squared modulus $|\mu|^2 = \mu_r^2 + \|\boldsymbol{\mu}_v\|^2$:
$$|\mu|^2 = (2 p \cdot \text{inv} - 1)^2 + 4\|\mathbf{w}\|^2 \cdot \text{inv}^2 = 1 - 4 p \cdot \text{inv} + 4(p^2 + \|\mathbf{w}\|^2)\cdot \text{inv}^2$$
Since $(p^2 + \|\mathbf{w}\|^2)\cdot \text{inv} = 1$, this simplifies identically to:
$$|\mu|^2 = 1 - 4(p - 1)\cdot \text{inv} = 1 - \frac{4 g^2}{(1 + g^2)^2 + \|\mathbf{w}\|^2}$$

From this exact identity, four properties follow immediately for **all** $(g, \mathbf{w}) \in \mathbb{R}^4$:
1. **Strict Contractivity:** Since $4g^2 \ge 0$ and $(1 + g^2)^2 + \|\mathbf{w}\|^2 \ge 1 > 0$,
   $$|\mu(g, \mathbf{w})|^2 \le 1 \quad \forall (g, \mathbf{w}) \in \mathbb{R}^4$$
   with **zero** `exp`, `sigmoid`, `tanh`, or clipping.
2. **Exact `SU(2)` Unitary Limit:** $|\mu| = 1 \iff g = 0$. On the hyperplane $g = 0$, $\mu(0, \mathbf{w}) = \frac{1 - \|\mathbf{w}\|^2 - 2\mathbf{w}}{1 + \|\mathbf{w}\|^2}$ is the exact stereographic parametrization of the 3-sphere $S^3 \cong \text{SU}(2)$ (rotation angle $\theta = 2\arctan\|\mathbf{w}\|_2$ around axis $-\mathbf{w}/\|\mathbf{w}\|_2$).
3. **Exact Unit DC Gain:** In $h_t = \mu_t h_{t-1} + (1 - \mu_t) u_t$, a constant input $u_t \equiv u^*$ is an exact fixed point ($h^* = u^*$) because $\mu_t + (1 - \mu_t) \equiv 1 \in \mathbb{H}$.
4. **$O(g^2)$ Noise Deadzone:** Near $g = 0, \mathbf{w} = 0$, $|\beta| = |1 - \mu| = \frac{2\sqrt{g^4 + \|\mathbf{w}\|^2}}{\sqrt{(1+g^2)^2 + \|\mathbf{w}\|^2}}$ vanishes smoothly with zero slope in $g$, suppressing small-amplitude noise without hard thresholds. $\blacksquare$

---

## Theorem 2 — Unification of `1D` & `2D` Layers and Unitary Boundedness of `2D` Quaternion Householder

**Theorem.** Let $H_t \in \mathbb{H}^{M \times (D/4)}$ evolve under the **Unified Resolvent Law**:
$$H_t = H_{t-1} + a_t \cdot \beta_t \cdot \big(u_t - a_t^\top H_{t-1}\big) = \big(I_M - \beta_t\, a_t a_t^\top\big) H_{t-1} + \beta_t\, a_t u_t^\top, \qquad y_t = q_t^\top H_t$$
where $a_t, q_t \in \mathbb{R}^M$ satisfy $\|a_t\|_2 = \|q_t\|_2 = 1$ and $\beta_t = 1 - \mu_t$ with $|\mu_t| \le 1$.

**Proof:**
1. **Exact `1D` Reduction ($M = 1$):** Setting $M = 1$ forces $a_t = q_t = 1$, yielding:
   $$H_t = (1 - \beta_t) H_{t-1} + \beta_t u_t = \mu_t \cdot H_{t-1} + (1 - \mu_t) \cdot u_t$$
   Thus even (`1D`) and odd (`2D`) layers are instances of the **same single dynamical operator**.
2. **Exact Spectral Contractivity ($\|I_M - \beta_t a_t a_t^\top\|_{\text{op}} \le 1$):**
   Decompose any quaternion vector $v \in \mathbb{H}^M$ orthogonally as $v = a_t (a_t^\top v) + v_\perp$ where $a_t^\top v_\perp = 0$. Applying $A_t := I_M - \beta_t a_t a_t^\top$:
   $$A_t v = (1 - \beta_t) a_t (a_t^\top v) + v_\perp = \mu_t \cdot a_t (a_t^\top v) + v_\perp$$
   By orthogonality ($a_t^\top v_\perp = 0$) and norm-multiplicativity of $\mathbb{H}$:
   $$\|A_t v\|_2^2 = |\mu_t|^2 \, |a_t^\top v|^2 + \|v_\perp\|_2^2 \le |a_t^\top v|^2 + \|v_\perp\|_2^2 = \|v\|_2^2$$
   with **exact equality** (strictly unitary operator $A_t^* A_t = I_M$) whenever $g_t = 0$ ($|\mu_t| = 1$). Therefore, arbitrary products $\prod_{k=1}^T A_k$ remain unconditionally bounded in spectral norm ($\le 1$) for **infinite sequence length $T \to \infty$**.
3. **Isomorphism to Online Quaternion Kalman Filtering & Kaczmarz Projection:**
   Writing $\hat{u}_t := a_t^\top H_{t-1}$ as the state's internal prediction of incoming latent $u_t$ along address $a_t$, $\mathbf{e}_t := u_t - \hat{u}_t$ is the exact **Kalman innovation (prediction error)**, and $H_t = H_{t-1} + (a_t \beta_t) \mathbf{e}_t$ is an online rank-1 quaternion Kalman / Kaczmarz update minimizing $\|a_t^\top H - u_t\|^2$ along the unitary geodesic. $\blacksquare$

---

## Theorem 3 — Hurwitz Algebraic Ceiling & Non-Abelian State-Tracking Separation

**Why `ℝ` and `ℂ` Diagonal Recurrences Are Fundamentally Limited:**
Any diagonal real ($\mathbb{R}$) or complex ($\mathbb{C}$) state-space transition satisfies $A_1 A_2 = A_2 A_1$ (Abelian). By Merrill, Petty & Sabharwal (ICML 2024), constant-depth Abelian linear RNNs lie inside $\text{TC}^0$ and **cannot** track non-solvable group word problems (such as $A_5$ or $S_5$ permutations) or arbitrary order-dependent 3D frame compositions.

**Why `ℍ` Breaks the Bottleneck While Preserving $O(\log T)$ Parallel Scans:**
1. **Non-Abelian Expressivity (`A₅` in `1D`, `S₅` in `2D`):** Unit quaternions form $\text{SU}(2)$, a compact non-Abelian Lie group whose finite subgroups include the binary icosahedral group $2I$ (double cover of the non-solvable simple group $A_5$). While $S_5$ contains odd permutations (reflections, $\det = -1$) that do not embed in $\text{SO}(3)$ alone, alternating `1D` $\text{SU}(2)$ rotors with `2D` unitary quaternion Householder reflections ($M = 64$, capable of $\det = -1$ reflections) covers both even and odd non-Abelian group structures — empirically achieving `100.0%` ID / `99.98%` 3×-OOD on `S₅`, `100.0%` / `100.0%` 4×-OOD on `Selective Copy`, `100.0%` / `100.0%` 4×-OOD on `Parity Z₂`, and `99.39%` / `97.62%` 4×-OOD on `Dyck-3` at `0.85M` params.
2. **The Proven Algebraic Ceiling (Frobenius 1877, Hurwitz 1898, Adams 1960):**
   - **Hurwitz's Theorem:** The only normed division algebras over $\mathbb{R}$ are $\mathbb{R}$ (`1D`), $\mathbb{C}$ (`2D`), $\mathbb{H}$ (`4D`), and $\mathbb{O}$ (`8D`, octonions).
   - **Frobenius's Theorem:** The only **associative** finite-dimensional real division algebras are $\mathbb{R}$, $\mathbb{C}$, and $\mathbb{H}$.
   - **Consequence for Parallel Prefix Scans:** Work-efficient $O(\log T)$ Blelloch prefix scans require strict **associativity** ($(A_3 A_2) A_1 = A_3 (A_2 A_1)$). Lifting to `8D` octonions ($\mathbb{O}$) breaks associativity (destroying parallel chunking); lifting to `16D` sedenions ($\mathbb{S}$) introduces zero divisors ($ab = 0$ with $a, b \neq 0$, breaking invertibility and norm preservation).
   - Therefore, **`ℍ` (`4D`) is the unique maximal associative normed division algebra** for parallel-scannable non-Abelian recurrence. $\blacksquare$

---

## Theorem 4 — Exact Compact WY Chunking & Backward `A_tree` Transpose Reuse

For a chunk of $C = 32$ steps with $H_t = (I_M - \beta_t a_t a_t^\top) H_{t-1} + \beta_t a_t u_t^\top$:

**1. Exact Compact WY Representation (`src/mslot_model.zig`):**
Unrolling $t = 1, \dots, C$ inside a chunk yields the exact block-quaternion triangular system:
$$T_{\text{inv}, L} \cdot B = W, \qquad (T_L)_{ij} = \begin{cases} I_4 & i = j \\ (a_i^\top a_j)\, L(\beta_i) & i > j \\ 0 & i < j \end{cases}, \qquad B_i = \beta_i (u_i - a_i^\top H_0)$$
where $L(\beta) \in \mathbb{R}^{4\times 4}$ is the left-multiplication matrix of $\beta \in \mathbb{H}$. Because $T_L$ is unit lower-triangular, $T_L^{-1}$ exists unconditionally and is computed in parallel in registers (`128×128` block-quaternion inverse). The chunk transition is then exact:
$$H_C = A_{\text{chunk}} H_0 + Q_{\text{chunk}}, \qquad A_{\text{chunk}} = I_{4M} - \sum_{i=1}^C (a_i \otimes I_4) \text{WY}_i$$

**2. Exact Backward `A_tree` Transpose Reuse (`0` `A@A` GEMMs in Backward):**
In the forward Blelloch up-sweep over $n_{\text{ch}} = 128$ chunks, every tree node stores the exact product $A^{(l)}[k] = A^{(l-1)}[2k+1] \cdot A^{(l-1)}[2k]$. By the reverse-mode adjoint of linear recurrence $H_{c+1} = A_c H_c + Q_c$:
$$\bar{H}_c = A_c^\top \bar{H}_{c+1} + \bar{Q}_c$$
For any composite block $A_{\text{blk}} = A_2 A_1$, its exact real-matrix adjoint is:
$$(A_2 A_1)^\top = A_1^\top A_2^\top$$
*(where $L(\beta)^\top = L(\bar{\beta})$ automatically conjugates each left-quaternion block upon real transposition)*, which reverses the order of factors automatically when transposed! Therefore, the backward Blelloch scan requires **zero `A@A` matrix multiplications** — it reads the exact forward `d_A_tree` nodes in reverse via `CUBLAS_OP_T`.
- **Empirical Verification:** `2.13×` faster `scan_bwd` (`0.294 ms → 0.138 ms`), verified against `FP64` finite differences to **`cos = 0.999999`** (`max abs diff = 5.78e-6`). $\blacksquare$

---

## Theorem 5 — Resolvent Muon Spectral Equilibrium & Rank-Collapse Prevention

For every 2D operator matrix $W \in \mathbb{R}^{R \times C}$ (`W_in`, `W_out`), **Resolvent Muon** applies:
$$M_t = \mu M_{t-1} + G_t, \qquad O_t = \operatorname{NS}_5(G_t + \mu M_t) \approx U_t V_t^\top$$
$$W_{t+1} = (1 - \eta\,\text{wd})\, W_t - \eta_{\text{muon}}\, O_t, \qquad \eta_{\text{muon}} = \frac{0.2 \sqrt{\max(R, C)}}{\max(1, L/4)}\,\eta$$

**Proof of Permanent ($t \to \infty$) Spectral Boundedness:**
5-step quintic Newton-Schulz ($\operatorname{NS}_5$ with coefficients `(3.4445, -4.7750, 2.0315)`) maps all non-zero singular values of the normalized momentum into $[0.7, 1.3]$, so $\|O_t\|_{\text{op}} \le c_{\text{NS}} \approx 1.3$ (and $= 1.0$ for the exact polar factor $U_t V_t^\top$) on every step regardless of gradient magnitude $\|G_t\|_F$. Taking the operator norm of the update via the triangle inequality:
$$\|W_{t+1}\|_{\text{op}} \le (1 - \eta\,\text{wd})\|W_t\|_{\text{op}} + c_{\text{NS}}\,\eta_{\text{muon}}$$
This is a linear contraction with **exact step-independent fixed point**:
$$\|W\|_{\text{op}}^{\max} = \frac{c_{\text{NS}}\,\eta_{\text{muon}}}{\eta\,\text{wd}} = c_{\text{NS}}\,\frac{0.2\sqrt{\max(R, C)}}{\max(1, L/4)\,\text{wd}}$$
Notice **$\eta$ cancels out completely** ($c_{\text{NS}} \in [1.0, 1.3]$):
- For `D = 1024, L = 8` (`0.2√1024 / 2 = 3.2`):
  - `wd = 0.001` $\implies \|W\|_{\text{op}}^{\max} = 3{,}200$ (effectively unbounded — empirically blew up to `p95_gnorm = 415` at `6–9 GB`!).
  - **`wd = 0.05`** $\implies \|W\|_{\text{op}}^{\max} = 64$ (steady-state $\sigma_{\max} \approx 14\text{–}22$, Lyapunov-bounded for $t \to \infty$ continual learning!).

**Why Muon Eliminates Adam Rank Collapse (Empirical Proof):**
Coordinate-wise Adam scales each entry independently, allowing dominant singular directions to grow unchecked while minor singular directions decay. Muon equalizes all non-zero singular values of the update to `1.0` ($U_t V_t^\top$), maintaining full-rank isotropic weight matrices:
- **Resolvent Adam (`512×L4`, `60.8 GB`):** `L1 W_in_key` collapsed to **effective rank `1.4 / 144` (`0.9%`, `s_max = 448.2`)**; middle layers shrank to `14%–30%` of $D$.
- **Resolvent Muon (`1024×L8`, `4.72 GB`):** Zero rank collapse — `L5 W_in_key` = **`73.1 / 144` (`50.8%`)**, middle layers run at **`43%–63%` of $D$** (`stable_rank = 63–147`).

**Bounded Non-Muon Parameters (`E`, `b_g`):**
On the remaining `1.2%` of parameters (`E` and `b_g`), **Resolvent Adam** updates via $\Delta w = -\eta \frac{m}{\sqrt{m^2 + v + \sigma_0^2}} \in (-\eta, \eta)$, guaranteeing every parameter in the entire network is smoothly bounded with **`warmup = 0`** and **`grad_clip = off`**. $\blacksquare$

---

## Theorem 6 — Byte-Level FLOP Cancellation vs. BPE Transformers

Let a word average $b \approx 4$ UTF-8 bytes.
- **Standard BPE Transformer layer** (`4 D²` Attention + `8 D²` SwiGLU MLP + quadratic attention):
  $$\text{FLOPs/word} = 2 \cdot (12 D^2) + O(T D) = 24 D^2 + O(T D)$$
- **Resolvent (`ℍ × ℍ`) layer** (`3 D²` even `1D` + `2 D²` odd `2D` $\implies$ `2.5 D²` average, zero MLP, zero Attention):
  $$\text{FLOPs/word} = 4 \text{ bytes} \times 2 \cdot (2.5 D^2) = \mathbf{20 D^2} < 24 D^2 + O(T D)$$

Thus, **deleting the `8 D²` MLP and `O(T²)` Attention more than pays for the `4×` byte-level sequence length**, giving raw UTF-8 Resolvent *lower* per-word FLOPs than a BPE Transformer — with `O(1)` memory and zero tokenizer artifacts. $\blacksquare$

---

## 7. Empirically Falsified Epicycles (Occam's Razor Ledger)

Every architectural hypothesis is subjected to controlled A/B falsification and **reverted immediately** if it fails to improve held-out BPB cleanly:

| Candidate Mechanism | Hypothesis | Controlled Test Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`--quat1d-init`** | Zeroing `b_g_w` and log-spreading `b_g_g` improves `1D` rotors | Hurt vs baseline / noise at `25k` | **REJECTED & REVERTED** |
| **Zero-retrain `L5` innovation write-skipping** | Freezing `L5` on low-innovation bytes stretches horizon | `+0.145 BPB` at `30%` skip, `+0.322 BPB` at `50%` skip (even though `2×` better than random skip) | **REJECTED** |
| **Online Pearson Innovation Gate (`γ = 4ρ̃(1-ρ̃)`)** | Damping Muon LR on repetitive (`ρ→1`) & random (`ρ→0`) chunks during Epoch 1 | `+0.043 BPB` Core4, `+0.018 BPB` OOD, `-31%` speed (`0 → 32.5k` `512×L4` A/B) — throttled high-novelty early learning | **REJECTED & REVERTED** *(reserved strictly for offline Epoch-2 / corpus curation)* |
| **Tight `2D` (`P = D + 144`) under Resolvent Adam** | Remove dead `2D` rows under factored `RAdam` | Misaligned `D`-row `c_state` blocks | **KEPT FOR MUON ONLY** (`-3.65M` dead zeros at `1024×L8`, zero misalignment) |
