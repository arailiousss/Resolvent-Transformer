//! Pure-Zig `7`-Line Living Resolvent Model + Exact `FP64` Reference + Bare-Metal Blackwell
//! `sm_120a` `BF16` Tensor-Core Engine & Standard Decoupled `AdamW` (`src/model_gpu.zig`).
//!
//! The Entire Model Forward Pass:
//! ```zig
//! var x = E[byte];                                       // [D]
//! for (layers) |*L| {
//!     const x_n = rmsNorm(x);                            // [D]
//!     const u, const g_raw = matVecSplit(L.W_in, x_n);   // [D], [D]
//!     const g = g_raw + L.b_g;                           // [D]
//!     L.h = ((1.0 - g*g) * L.h + 2.0 * g*g * u) / (1.0 + g*g); // [D] 1D Householder Resolvent Neuron
//!     x = x + matVec(L.W_out, L.h);                      // [D]
//! }
//! const scores = matVec(E, rmsNorm(x));                  // [256]
//! ```

const std = @import("std");
pub const cu = @import("cuda_sys.zig");

pub const sm120a_cubin = @embedFile("resolvent_sm120a_cubin");
pub const sm120a_ptx = @embedFile("resolvent_sm120a_ptx");

pub const LOG2_E_F64: f64 = 1.44269504088896340736;
pub const RMS_EPS_F64: f64 = 1.0e-6;

const Timespec = extern struct { tv_sec: isize, tv_nsec: isize };
extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fflush(stream: *std.c.FILE) c_int;
extern "c" fn fileno(stream: *std.c.FILE) c_int;
extern "c" fn fsync(fd: c_int) c_int;
extern "c" fn fclose(stream: *std.c.FILE) c_int;

pub inline fn monotonicNowNs() u64 {
    var ts: Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
    _ = clock_gettime(1, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

// =============================================================================
// 1. Unified Flat Parameter Layout (`[0..n_decay)` = 2D matrices, `[n_decay..n_total)` = 1D `b_g`)
// =============================================================================

pub const ParamLayout = struct {
    D: u32,
    L: u32,
    len_E: usize,
    len_W_in: usize,
    len_W_out: usize,
    len_b_g: usize,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
    n_total: usize,

    /// Resolvent Adam state packed at the head of `d_v_f32` (`r | c | inv_mean_c | vb`).
    pub const ResolventAdamState = struct {
        n_rows: usize, // 256 + 3*L*D  (row view of [0, n_decay), rows of length D)
        n_mat: usize, // 1 + 3*L       (E, then W_u/W_g per layer, then W_out per layer)
        off_r: usize,
        off_c: usize,
        off_im: usize,
        off_vb: usize,
        n_floats: usize,
    };

    pub fn resolventAdamState(self: ParamLayout) ResolventAdamState {
        const d: usize = self.D;
        const l: usize = self.L;
        const n_rows = 256 + 3 * l * d;
        const n_mat = 1 + 3 * l;
        std.debug.assert(n_rows * d == self.n_decay);
        const off_r: usize = 0;
        const off_c = off_r + n_rows;
        const off_im = off_c + n_mat * d;
        const off_vb = off_im + ((n_mat + 3) / 4) * 4;
        const n_floats = off_vb + l * d;
        std.debug.assert(n_floats <= self.n_total);
        return .{ .n_rows = n_rows, .n_mat = n_mat, .off_r = off_r, .off_c = off_c, .off_im = off_im, .off_vb = off_vb, .n_floats = n_floats };
    }
    pub fn compute(D: u32, L: u32) ParamLayout {
        std.debug.assert(D >= 64 and (D % 64) == 0);
        std.debug.assert(L >= 1);
        const d: usize = D;
        const l: usize = L;
        const len_E = 256 * d;
        const len_W_in = 2 * d * d;
        const len_W_out = d * d;
        const len_b_g = d;
        const base_W_in = len_E;
        const base_W_out = base_W_in + l * len_W_in;
        const n_decay = base_W_out + l * len_W_out;
        const n_total = n_decay + l * len_b_g;
        return .{
            .D = D,
            .L = L,
            .len_E = len_E,
            .len_W_in = len_W_in,
            .len_W_out = len_W_out,
            .len_b_g = len_b_g,
            .base_W_in = base_W_in,
            .base_W_out = base_W_out,
            .n_decay = n_decay,
            .n_total = n_total,
        };
    }

    pub inline fn offE(_: ParamLayout) usize {
        return 0;
    }
    pub inline fn offWIn(self: ParamLayout, layer: usize) usize {
        return self.base_W_in + layer * self.len_W_in;
    }
    pub inline fn offWOut(self: ParamLayout, layer: usize) usize {
        return self.base_W_out + layer * self.len_W_out;
    }
    pub inline fn offBG(self: ParamLayout, layer: usize) usize {
        return self.n_decay + layer * self.len_b_g;
    }
};

/// Standard Box-Muller Gaussian + multi-scale log-spaced `b_g in [0.02, 2.0]` (`1..2,500`-byte initial half-lives).
/// `W_g` (rows `D..2D` of `W_in`) is scaled by `0.25 * b_g[d] / sqrt(D)` so long-memory wires (`b_g = 0.02`)
/// are not washed out by `O(1)` random noise at birth while still breaking symmetry across all inputs.
pub fn initHostWeightsF32(params_f32: []f32, layout: ParamLayout, seed: u64) void {
    std.debug.assert(params_f32.len == layout.n_total);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const d_f64: f64 = @floatFromInt(layout.D);
    const l_f64: f64 = @floatFromInt(layout.L);
    const std_e: f64 = 1.0 / @sqrt(d_f64);
    const std_u: f64 = 1.0 / @sqrt(d_f64);
    const std_out: f64 = 1.0 / @sqrt(2.0 * l_f64 * d_f64);

    // 1. `E [256, D]`
    for (params_f32[layout.offE()..][0..layout.len_E]) |*p| {
        p.* = @floatCast(rng.floatNorm(f64) * std_e);
    }

    // 2. Per-layer `b_g [D]`, `W_in [2D, D]`, `W_out [D, D]`
    const d_usz: usize = layout.D;
    const denom_d: f64 = @floatFromInt(@max(@as(usize, 1), d_usz - 1));
    for (0..layout.L) |l| {
        const bg_slice = params_f32[layout.offBG(l)..][0..d_usz];
        for (0..d_usz) |d| {
            const frac = @as(f64, @floatFromInt(d)) / denom_d;
            const bg_val = 0.02 * std.math.pow(f64, 100.0, frac); // [0.02 .. 2.0]
            bg_slice[d] = @floatCast(bg_val);
        }

        const win_slice = params_f32[layout.offWIn(l)..][0..layout.len_W_in];
        // Top half `W_u [D, D]`: `N(0, 1 / sqrt(D))`
        for (0..d_usz) |row| {
            for (0..d_usz) |col| {
                win_slice[row * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_u);
            }
        }
        // Bottom half `W_g [D, D]`: `N(0, 0.25 * b_g[row] / sqrt(D))`
        for (0..d_usz) |row| {
            const std_g = 0.25 * @as(f64, bg_slice[row]) * std_u;
            for (0..d_usz) |col| {
                win_slice[(d_usz + row) * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_g);
            }
        }

        const wout_slice = params_f32[layout.offWOut(l)..][0..layout.len_W_out];
        for (wout_slice) |*p| {
            p.* = @floatCast(rng.floatNorm(f64) * std_out);
        }
    }
}

// =============================================================================
// 2. Exact IEEE-`FP64` CPU Reference of the `7`-Line Model + Analytical Adjoint
// =============================================================================

pub fn cpuRefForwardBackwardFp64(
    gpa: std.mem.Allocator,
    layout: ParamLayout,
    params: []const f64,
    seq_i16: []const i16,
    tgt_i32: []const i32,
    h_init: []const f64, // [L, B, D]
    h_final_out: []f64, // [L, B, D]
    grad_out: ?[]f64, // [n_total] (accumulated unnormalized token sum, matching GPU!)
    dh0_out: ?[]f64, // [L, B, D]
    B: u32,
    C: u32,
) !struct { sum_loss_nats: f64, n_valid: usize } {
    const d_usz: usize = layout.D;
    const l_usz: usize = layout.L;
    const b_usz: usize = B;
    const c_usz: usize = C;
    const t_usz: usize = b_usz * c_usz;
    std.debug.assert(params.len == layout.n_total);
    std.debug.assert(seq_i16.len == t_usz and tgt_i32.len == t_usz);
    std.debug.assert(h_init.len == l_usz * b_usz * d_usz);
    std.debug.assert(h_final_out.len == l_usz * b_usz * d_usz);

    const X = try gpa.alloc(f64, (l_usz + 1) * t_usz * d_usz);
    defer gpa.free(X);
    const X_norm = try gpa.alloc(f64, (l_usz + 1) * t_usz * d_usz);
    defer gpa.free(X_norm);
    const rstd = try gpa.alloc(f64, (l_usz + 1) * t_usz);
    defer gpa.free(rstd);
    const UG = try gpa.alloc(f64, l_usz * t_usz * 2 * d_usz);
    defer gpa.free(UG);
    const H = try gpa.alloc(f64, l_usz * t_usz * d_usz);
    defer gpa.free(H);
    const scores = try gpa.alloc(f64, t_usz * 256);
    defer gpa.free(scores);
    const dScores = try gpa.alloc(f64, t_usz * 256);
    defer gpa.free(dScores);

    @memcpy(h_final_out, h_init);
    const E = params[layout.offE()..][0..layout.len_E];

    // Line 1: `var x = E[byte];`
    for (0..t_usz) |bt| {
        const s = seq_i16[bt];
        const dst = X[bt * d_usz ..][0..d_usz];
        if (s >= 0 and s < 256) {
            @memcpy(dst, E[@as(usize, @intCast(s)) * d_usz ..][0..d_usz]);
        } else {
            @memset(dst, 0.0);
        }
    }

    const inv_d = 1.0 / @as(f64, @floatFromInt(d_usz));

    // Lines 2-6: Layer loop
    for (0..l_usz) |l| {
        const X_l = X[l * t_usz * d_usz ..][0 .. t_usz * d_usz];
        const X_next = X[(l + 1) * t_usz * d_usz ..][0 .. t_usz * d_usz];
        const Xn_l = X_norm[l * t_usz * d_usz ..][0 .. t_usz * d_usz];
        const rstd_l = rstd[l * t_usz ..][0..t_usz];
        const UG_l = UG[l * t_usz * 2 * d_usz ..][0 .. t_usz * 2 * d_usz];
        const H_l = H[l * t_usz * d_usz ..][0 .. t_usz * d_usz];
        const h_st = h_final_out[l * b_usz * d_usz ..][0 .. b_usz * d_usz];

        const W_in = params[layout.offWIn(l)..][0..layout.len_W_in];
        const W_out = params[layout.offWOut(l)..][0..layout.len_W_out];
        const b_g = params[layout.offBG(l)..][0..d_usz];

        // Line 3: `const x_n = rmsNorm(x);`
        for (0..t_usz) |bt| {
            var sq: f64 = 0.0;
            for (0..d_usz) |d| {
                const v = X_l[bt * d_usz + d];
                sq += v * v;
            }
            const r = 1.0 / @sqrt(sq * inv_d + RMS_EPS_F64);
            rstd_l[bt] = r;
            for (0..d_usz) |d| Xn_l[bt * d_usz + d] = X_l[bt * d_usz + d] * r;
        }

        // Line 4: `const u, const g_raw = matVecSplit(L.W_in, x_n);`
        for (0..t_usz) |bt| {
            const xn = Xn_l[bt * d_usz ..][0..d_usz];
            const ug = UG_l[bt * 2 * d_usz ..][0 .. 2 * d_usz];
            for (0..2 * d_usz) |r| {
                var acc: f64 = 0.0;
                const w_row = W_in[r * d_usz ..][0..d_usz];
                for (0..d_usz) |c| acc += w_row[c] * xn[c];
                ug[r] = acc;
            }
        }

        // Line 5: `const g = g_raw + L.b_g; L.h = ((1 - g*g)*L.h + 2*g*g*u) / (1 + g*g);`
        for (0..b_usz) |b| {
            for (0..c_usz) |t| {
                const bt = b * c_usz + t;
                if (seq_i16[bt] >= 0) {
                    const ug = UG_l[bt * 2 * d_usz ..][0 .. 2 * d_usz];
                    for (0..d_usz) |d| {
                        const u = ug[d];
                        const g = ug[d_usz + d] + b_g[d];
                        const g2 = g * g;
                        const inv = 1.0 / (1.0 + g2);
                        const h_new = ((1.0 - g2) * inv) * h_st[b * d_usz + d] + (2.0 * g2 * inv) * u;
                        h_st[b * d_usz + d] = h_new;
                        H_l[bt * d_usz + d] = h_new;
                    }
                } else {
                    @memset(H_l[bt * d_usz ..][0..d_usz], 0.0);
                }
            }
        }

        // Line 6: `x = x + matVec(L.W_out, L.h);`
        for (0..t_usz) |bt| {
            const h_row = H_l[bt * d_usz ..][0..d_usz];
            for (0..d_usz) |r| {
                var acc: f64 = X_l[bt * d_usz + r];
                const w_row = W_out[r * d_usz ..][0..d_usz];
                for (0..d_usz) |c| acc += w_row[c] * h_row[c];
                X_next[bt * d_usz + r] = acc;
            }
        }
    }

    // Line 7: `const scores = matVec(E, rmsNorm(x));`
    const X_L = X[l_usz * t_usz * d_usz ..][0 .. t_usz * d_usz];
    const Xn_L = X_norm[l_usz * t_usz * d_usz ..][0 .. t_usz * d_usz];
    const rstd_L = rstd[l_usz * t_usz ..][0..t_usz];
    for (0..t_usz) |bt| {
        var sq: f64 = 0.0;
        for (0..d_usz) |d| {
            const v = X_L[bt * d_usz + d];
            sq += v * v;
        }
        const r = 1.0 / @sqrt(sq * inv_d + RMS_EPS_F64);
        rstd_L[bt] = r;
        for (0..d_usz) |d| Xn_L[bt * d_usz + d] = X_L[bt * d_usz + d] * r;

        const xn = Xn_L[bt * d_usz ..][0..d_usz];
        for (0..256) |v| {
            var acc: f64 = 0.0;
            const e_row = E[v * d_usz ..][0..d_usz];
            for (0..d_usz) |d| acc += e_row[d] * xn[d];
            scores[bt * 256 + v] = acc;
        }
    }

    // Softmax + Cross-Entropy
    var sum_loss_nats: f64 = 0.0;
    var n_valid: usize = 0;
    for (0..t_usz) |bt| {
        const y = tgt_i32[bt];
        const dsc = dScores[bt * 256 ..][0..256];
        if (y < 0 or y >= 256) {
            @memset(dsc, 0.0);
            continue;
        }
        n_valid += 1;
        const sc = scores[bt * 256 ..][0..256];
        var m: f64 = sc[0];
        for (sc[1..]) |sv| m = @max(m, sv);
        var s_exp: f64 = 0.0;
        for (0..256) |v| {
            const ev = @exp(sc[v] - m);
            dsc[v] = ev;
            s_exp += ev;
        }
        const y_usz: usize = @intCast(y);
        sum_loss_nats += (m - sc[y_usz]) + @log(s_exp);
        const inv_s = 1.0 / s_exp;
        for (0..256) |v| {
            dsc[v] = dsc[v] * inv_s - (if (v == y_usz) @as(f64, 1.0) else @as(f64, 0.0));
        }
    }

    if (grad_out) |grads| {
        std.debug.assert(grads.len == layout.n_total);
        const dX = try gpa.alloc(f64, t_usz * d_usz);
        defer gpa.free(dX);
        const dX_norm = try gpa.alloc(f64, t_usz * d_usz);
        defer gpa.free(dX_norm);
        const dH = try gpa.alloc(f64, t_usz * d_usz);
        defer gpa.free(dH);
        const dUG = try gpa.alloc(f64, t_usz * 2 * d_usz);
        defer gpa.free(dUG);

        const dE = grads[layout.offE()..][0..layout.len_E];
        // Top `scores = E * Xn_L` backward
        for (0..t_usz) |bt| {
            const dsc = dScores[bt * 256 ..][0..256];
            const xn = Xn_L[bt * d_usz ..][0..d_usz];
            const dxn = dX_norm[bt * d_usz ..][0..d_usz];
            @memset(dxn, 0.0);
            for (0..256) |v| {
                const g = dsc[v];
                if (g == 0.0) continue;
                for (0..d_usz) |d| {
                    dE[v * d_usz + d] += g * xn[d];
                    dxn[d] += g * E[v * d_usz + d];
                }
            }
            const r = rstd_L[bt];
            var gx: f64 = 0.0;
            for (0..d_usz) |d| gx += dxn[d] * xn[d];
            const mean_gx = gx * inv_d;
            for (0..d_usz) |d| dX[bt * d_usz + d] = r * (dxn[d] - xn[d] * mean_gx);
        }

        // Reverse layer loop `l = L-1 .. 0`
        var l_rev: usize = l_usz;
        while (l_rev > 0) {
            l_rev -= 1;
            const Xn_l = X_norm[l_rev * t_usz * d_usz ..][0 .. t_usz * d_usz];
            const rstd_l = rstd[l_rev * t_usz ..][0..t_usz];
            const UG_l = UG[l_rev * t_usz * 2 * d_usz ..][0 .. t_usz * 2 * d_usz];
            const H_l = H[l_rev * t_usz * d_usz ..][0 .. t_usz * d_usz];

            const W_in = params[layout.offWIn(l_rev)..][0..layout.len_W_in];
            const W_out = params[layout.offWOut(l_rev)..][0..layout.len_W_out];
            const b_g = params[layout.offBG(l_rev)..][0..d_usz];

            const dW_in = grads[layout.offWIn(l_rev)..][0..layout.len_W_in];
            const dW_out = grads[layout.offWOut(l_rev)..][0..layout.len_W_out];
            const db_g = grads[layout.offBG(l_rev)..][0..d_usz];

            // `x_{l+1} = x_l + W_out * h_l`
            @memset(dH, 0.0);
            for (0..t_usz) |bt| {
                const dx_row = dX[bt * d_usz ..][0..d_usz];
                const h_row = H_l[bt * d_usz ..][0..d_usz];
                const dh_row = dH[bt * d_usz ..][0..d_usz];
                for (0..d_usz) |r| {
                    const g = dx_row[r];
                    for (0..d_usz) |c| {
                        dW_out[r * d_usz + c] += g * h_row[c];
                        dh_row[c] += g * W_out[r * d_usz + c];
                    }
                }
            }

            // Reverse 1D Householder Resolvent scan
            for (0..b_usz) |b| {
                for (0..d_usz) |d| {
                    var dh_carry: f64 = 0.0;
                    var t_rev: usize = c_usz;
                    while (t_rev > 0) {
                        t_rev -= 1;
                        const bt = b * c_usz + t_rev;
                        if (seq_i16[bt] >= 0) {
                            const u = UG_l[bt * 2 * d_usz + d];
                            const g = UG_l[bt * 2 * d_usz + d_usz + d] + b_g[d];
                            var h_prev: f64 = h_init[(l_rev * b_usz + b) * d_usz + d];
                            var tp: usize = t_rev;
                            while (tp > 0) {
                                tp -= 1;
                                const bt_p = b * c_usz + tp;
                                if (seq_i16[bt_p] >= 0) {
                                    h_prev = H_l[bt_p * d_usz + d];
                                    break;
                                }
                            }
                            const g2 = g * g;
                            const inv = 1.0 / (1.0 + g2);
                            const a_c = (1.0 - g2) * inv;
                            const b_c = 2.0 * g2 * inv;
                            const dh = dh_carry + dH[bt * d_usz + d];
                            const du = dh * b_c;
                            const dg = dh * (4.0 * g * inv * inv) * (u - h_prev);
                            dh_carry = dh * a_c;
                            dUG[bt * 2 * d_usz + d] = du;
                            dUG[bt * 2 * d_usz + d_usz + d] = dg;
                            db_g[d] += dg;
                        } else {
                            dUG[bt * 2 * d_usz + d] = 0.0;
                            dUG[bt * 2 * d_usz + d_usz + d] = 0.0;
                        }
                    }
                    if (dh0_out) |dh0| {
                        dh0[(l_rev * b_usz + b) * d_usz + d] = dh_carry;
                    }
                }
            }

            // `UG = W_in * Xn_l` + `RMSNorm` backward added onto residual `dX`
            @memset(dX_norm, 0.0);
            for (0..t_usz) |bt| {
                const dug = dUG[bt * 2 * d_usz ..][0 .. 2 * d_usz];
                const xn = Xn_l[bt * d_usz ..][0..d_usz];
                const dxn = dX_norm[bt * d_usz ..][0..d_usz];
                for (0..2 * d_usz) |r| {
                    const g = dug[r];
                    for (0..d_usz) |c| {
                        dW_in[r * d_usz + c] += g * xn[c];
                        dxn[c] += g * W_in[r * d_usz + c];
                    }
                }
                const r = rstd_l[bt];
                var gx: f64 = 0.0;
                for (0..d_usz) |d| gx += dxn[d] * xn[d];
                const mean_gx = gx * inv_d;
                for (0..d_usz) |d| dX[bt * d_usz + d] += r * (dxn[d] - xn[d] * mean_gx);
            }
        }

        // Bottom `x_0 = E[byte]` backward
        for (0..t_usz) |bt| {
            const s = seq_i16[bt];
            if (s >= 0 and s < 256) {
                const sv: usize = @intCast(s);
                for (0..d_usz) |d| dE[sv * d_usz + d] += dX[bt * d_usz + d];
            }
        }
    }

    return .{ .sum_loss_nats = sum_loss_nats, .n_valid = n_valid };
}

// =============================================================================
// 3. Bare-Metal Blackwell `sm_120a` `BF16` Tensor-Core GPU Runtime
// =============================================================================

pub const DMA_RING_SLOTS: usize = 64;
pub const DMA_MAX_TOKS: usize = 8192;
pub const MAX_OVERLAP_LAYERS: usize = 32;
pub const MAX_WGRAD_EVENTS: usize = 2 * MAX_OVERLAP_LAYERS + 4;

pub const KernelSuite = struct {
    f32_to_bf16: cu.CUfunction = null,
    gather_chan_states: cu.CUfunction = null,
    scatter_chan_states: cu.CUfunction = null,
    embed_rms_norm_fwd_bf16: cu.CUfunction = null,
    embed_grad_tile_f32: cu.CUfunction = null,
    residual_add_rms_norm_fwd_bf16: cu.CUfunction = null,
    rms_norm_bwd_add_f32: cu.CUfunction = null,
    resolvent_fwd_pass1: cu.CUfunction = null,
    resolvent_fwd_interchunk: cu.CUfunction = null,
    resolvent_fwd_emit: cu.CUfunction = null,
    resolvent_bwd_pass1: cu.CUfunction = null,
    resolvent_bwd_interchunk: cu.CUfunction = null,
    resolvent_bwd_emit: cu.CUfunction = null,
    reduce_rows_add_f32: cu.CUfunction = null,
    softmax_ce_fwd_bwd: cu.CUfunction = null,
    sum_loss_f32: cu.CUfunction = null,
    grad_norm_partial_sq: cu.CUfunction = null,
    finalize_grad_clip: cu.CUfunction = null,
    adamw_step_unified: cu.CUfunction = null,
    radam_row_stats: cu.CUfunction = null,
    radam_col_stats: cu.CUfunction = null,
    radam_col_mean: cu.CUfunction = null,
    radam_update: cu.CUfunction = null,
};

pub const GpuEngineV6 = struct {
    dev: cu.CUdevice = 0,
    ctx: cu.CUcontext = null,
    gpu_name: [128]u8 = @splat(0),
    l2_total_bytes: usize = 0,
    cmod: cu.CUmodule = null,
    k: KernelSuite = .{},
    stream: cu.CUstream = null,
    wgrad_stream: cu.CUstream = null,
    blas: cu.cublasHandle_t = null,
    wgrad_blas: cu.cublasHandle_t = null,
    fp8: cu.Fp8GemmRunner = .{},
    perm_arena: cu.VramArena = .{},
    work_arena: cu.VramArena = .{},

    // 64-slot `CUevent`-guarded pinned DMA staging ring + dual-stream overlap DAG events:
    pinned_seq_raw: ?*anyopaque = null,
    pinned_tgt_raw: ?*anyopaque = null,
    pinned_telem_raw: ?*anyopaque = null,
    slot_events: [DMA_RING_SLOTS]cu.CUevent = @splat(null),
    slot_recorded: [DMA_RING_SLOTS]bool = @splat(false),
    ring_cursor: usize = 0,
    wgrad_events: [DMA_RING_SLOTS][MAX_WGRAD_EVENTS]cu.CUevent = @splat(@splat(null)),
    wgrad_ring_cursor: usize = 0,

    pub fn init(perm_bytes: usize, work_bytes: usize) GpuEngineV6 {
        var self = GpuEngineV6{};
        cu.checkCu(cu.cuInit(0), "cuInit");
        cu.checkCu(cu.cuDeviceGet(&self.dev, 0), "cuDeviceGet");
        cu.checkCu(cu.cuDeviceGetName(&self.gpu_name, 128, self.dev), "cuDeviceGetName");
        var l2_i32: c_int = 0;
        _ = cu.cuDeviceGetAttribute(&l2_i32, cu.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, self.dev);
        self.l2_total_bytes = if (l2_i32 > 0) @intCast(l2_i32) else 0;

        cu.checkCu(cu.cuDevicePrimaryCtxRetain(&self.ctx, self.dev), "cuDevicePrimaryCtxRetain");
        cu.checkCu(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent");
        cu.checkCu(cu.cuStreamCreate(&self.stream, cu.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        cu.checkCu(cu.cuStreamCreate(&self.wgrad_stream, cu.CU_STREAM_NON_BLOCKING), "cuStreamCreate wgrad");
        cu.checkCu(cu.cublasCreate_v2(&self.blas), "cublasCreate_v2");
        cu.checkCu(cu.cublasSetStream_v2(self.blas, self.stream), "cublasSetStream_v2");
        cu.checkCu(cu.cublasCreate_v2(&self.wgrad_blas), "cublasCreate_v2 wgrad");
        cu.checkCu(cu.cublasSetStream_v2(self.wgrad_blas, self.wgrad_stream), "cublasSetStream_v2 wgrad");

        cu.checkCu(cu.cuModuleLoadData(&self.cmod, sm120a_cubin.ptr), "cuModuleLoadData");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.f32_to_bf16, self.cmod, "v6_f32_to_bf16"), "get f32_to_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.gather_chan_states, self.cmod, "v6_gather_chan_states"), "get gather_chan_states");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.scatter_chan_states, self.cmod, "v6_scatter_chan_states"), "get scatter_chan_states");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.embed_rms_norm_fwd_bf16, self.cmod, "v6_embed_rms_norm_fwd_bf16"), "get embed_rms_norm_fwd_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.embed_grad_tile_f32, self.cmod, "v6_embed_grad_tile_f32"), "get embed_grad_tile_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.residual_add_rms_norm_fwd_bf16, self.cmod, "v6_residual_add_rms_norm_fwd_bf16"), "get residual_add_rms_norm_fwd_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.rms_norm_bwd_add_f32, self.cmod, "v6_rms_norm_bwd_add_f32"), "get rms_norm_bwd_add_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_fwd_pass1, self.cmod, "v6_resolvent_fwd_pass1"), "get resolvent_fwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_fwd_interchunk, self.cmod, "v6_resolvent_fwd_interchunk"), "get resolvent_fwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_fwd_emit, self.cmod, "v6_resolvent_fwd_emit"), "get resolvent_fwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_bwd_pass1, self.cmod, "v6_resolvent_bwd_pass1"), "get resolvent_bwd_pass1");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_bwd_interchunk, self.cmod, "v6_resolvent_bwd_interchunk"), "get resolvent_bwd_interchunk");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.resolvent_bwd_emit, self.cmod, "v6_resolvent_bwd_emit"), "get resolvent_bwd_emit");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.reduce_rows_add_f32, self.cmod, "v6_reduce_rows_add_f32"), "get reduce_rows_add_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.softmax_ce_fwd_bwd, self.cmod, "v6_softmax_ce_fwd_bwd"), "get softmax_ce_fwd_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.sum_loss_f32, self.cmod, "v6_sum_loss_f32"), "get sum_loss_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.grad_norm_partial_sq, self.cmod, "v6_grad_norm_partial_sq"), "get grad_norm_partial_sq");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.finalize_grad_clip, self.cmod, "v6_finalize_grad_clip"), "get finalize_grad_clip");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.adamw_step_unified, self.cmod, "v6_adamw_step_unified"), "get adamw_step_unified");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.radam_row_stats, self.cmod, "v6_resolvent_adam_row_stats"), "get radam_row_stats");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.radam_col_stats, self.cmod, "v6_resolvent_adam_col_stats"), "get radam_col_stats");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.radam_col_mean, self.cmod, "v6_resolvent_adam_col_mean"), "get radam_col_mean");
        cu.checkCu(cu.cuModuleGetFunction(&self.k.radam_update, self.cmod, "v6_resolvent_adam_update"), "get radam_update");

        cu.checkCu(cu.cuMemAllocHost_v2(&self.pinned_seq_raw, DMA_RING_SLOTS * DMA_MAX_TOKS * @sizeOf(i16)), "alloc pinned seq");
        cu.checkCu(cu.cuMemAllocHost_v2(&self.pinned_tgt_raw, DMA_RING_SLOTS * DMA_MAX_TOKS * @sizeOf(i32)), "alloc pinned tgt");
        cu.checkCu(cu.cuMemAllocHost_v2(&self.pinned_telem_raw, 8 * @sizeOf(f32)), "alloc pinned telem");
        for (0..DMA_RING_SLOTS) |i| {
            cu.checkCu(cu.cuEventCreate(&self.slot_events[i], cu.CU_EVENT_DISABLE_TIMING), "create slot event");
            for (0..MAX_WGRAD_EVENTS) |j| {
                cu.checkCu(cu.cuEventCreate(&self.wgrad_events[i][j], cu.CU_EVENT_DISABLE_TIMING), "create wgrad event");
            }
        }

        self.perm_arena = cu.VramArena.init(perm_bytes);
        self.work_arena = cu.VramArena.init(work_bytes);
        return self;
    }

    pub fn deinit(self: *GpuEngineV6) void {
        self.sync();
        if (self.wgrad_stream != null) cu.checkCu(cu.cuStreamSynchronize(self.wgrad_stream), "sync wgrad");
        for (0..DMA_RING_SLOTS) |i| {
            if (self.slot_events[i] != null) _ = cu.cuEventDestroy_v2(self.slot_events[i]);
            for (0..MAX_WGRAD_EVENTS) |j| {
                if (self.wgrad_events[i][j] != null) _ = cu.cuEventDestroy_v2(self.wgrad_events[i][j]);
            }
        }
        if (self.pinned_telem_raw != null) _ = cu.cuMemFreeHost(self.pinned_telem_raw);
        if (self.pinned_tgt_raw != null) _ = cu.cuMemFreeHost(self.pinned_tgt_raw);
        if (self.pinned_seq_raw != null) _ = cu.cuMemFreeHost(self.pinned_seq_raw);
        self.work_arena.deinit();
        self.perm_arena.deinit();
        self.fp8.deinit();
        if (self.wgrad_blas != null) _ = cu.cublasDestroy_v2(self.wgrad_blas);
        if (self.blas != null) _ = cu.cublasDestroy_v2(self.blas);
        if (self.wgrad_stream != null) _ = cu.cuStreamDestroy_v2(self.wgrad_stream);
        if (self.stream != null) _ = cu.cuStreamDestroy_v2(self.stream);
    }

    pub inline fn acquireDmaSlot(self: *GpuEngineV6, t_usz: usize) struct { slot: usize, seq: []i16, tgt: []i32 } {
        std.debug.assert(t_usz <= DMA_MAX_TOKS);
        const slot = self.ring_cursor & (DMA_RING_SLOTS - 1);
        self.ring_cursor += 1;
        if (self.slot_recorded[slot]) {
            cu.checkCu(cu.cuEventSynchronize(self.slot_events[slot]), "cuEventSynchronize DMA slot");
        }
        const seq_base: [*]i16 = @ptrCast(@alignCast(self.pinned_seq_raw.?));
        const tgt_base: [*]i32 = @ptrCast(@alignCast(self.pinned_tgt_raw.?));
        return .{
            .slot = slot,
            .seq = seq_base[slot * DMA_MAX_TOKS ..][0..t_usz],
            .tgt = tgt_base[slot * DMA_MAX_TOKS ..][0..t_usz],
        };
    }

    pub inline fn recordDmaSlot(self: *GpuEngineV6, slot: usize) void {
        cu.checkCu(cu.cuEventRecord(self.slot_events[slot], self.stream), "cuEventRecord DMA slot");
        self.slot_recorded[slot] = true;
    }

    pub inline fn sync(self: *const GpuEngineV6) void {
        cu.checkCu(cu.cuStreamSynchronize(self.stream), "cuStreamSynchronize");
    }

    pub fn gpuNameSlice(self: *const GpuEngineV6) []const u8 {
        const z = std.mem.indexOfScalar(u8, &self.gpu_name, 0) orelse self.gpu_name.len;
        return self.gpu_name[0..z];
    }

    pub fn pinPersistentInL2(self: *const GpuEngineV6) usize {
        return self.pinPersistentRangeInL2(self.perm_arena.offset);
    }

    pub fn pinPersistentRangeInL2(self: *const GpuEngineV6, max_bytes: usize) usize {
        const bytes = @min(self.perm_arena.offset, max_bytes);
        _ = cu.pinRegionInL2Sram(self.dev, self.wgrad_stream, self.perm_arena.base, bytes);
        return cu.pinRegionInL2Sram(self.dev, self.stream, self.perm_arena.base, bytes);
    }
};

pub const OptKind = enum { adamw, resolvent_adam, muon };

pub const GpuModelV6 = struct {
    layout: ParamLayout,
    n_channels: u32,
    opt_kind: OptKind = .adamw,
    v_len: usize = 0,
    d_W_f32: cu.CUdeviceptr, // [n_total] f32 master weights
    d_W_bf16: cu.CUdeviceptr, // [n_decay] bf16 Tensor-Core shadow weights
    d_grad_f32: cu.CUdeviceptr, // [n_total] f32 accumulated gradients
    d_m_f32: cu.CUdeviceptr, // [n_total] f32 AdamW 1st moment
    d_v_f32: cu.CUdeviceptr, // [n_total] f32 AdamW 2nd moment
    d_chan_states_f32: cu.CUdeviceptr, // [n_channels, L, D] f32 persistent 1D living states
    d_partial_sq_f32: cu.CUdeviceptr, // [256] f32 grad norm scratch
    d_scale_and_norm_f32: cu.CUdeviceptr, // [8] f32 [eff_scale, grad_l2_norm, step_bpb, ema_bpb, has_ema, ...]
    d_sum_nats_f32: cu.CUdeviceptr, // [1] f32 on-GPU step loss sum
    opt_step: u64 = 0,

    pub fn initSeedOnGpu(eng: *GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, n_channels: u32, seed: u64) !GpuModelV6 {
        return initSeedOnGpuWithOpt(eng, gpa, D, L, n_channels, seed, .adamw);
    }

    pub fn initSeedOnGpuWithOpt(eng: *GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, n_channels: u32, seed: u64, opt_kind: OptKind) !GpuModelV6 {
        const layout = ParamLayout.compute(D, L);
        const n_ch = @max(@as(u32, 1), n_channels);
        const v_len: usize = if (opt_kind == .resolvent_adam) layout.resolventAdamState().n_floats else layout.n_total;

        const d_W_bf16 = eng.perm_arena.alloc(layout.n_decay * @sizeOf(u16));
        const d_chan_states_f32 = eng.perm_arena.alloc(@as(usize, n_ch) * @as(usize, L) * @as(usize, D) * @sizeOf(f32));
        const d_W_f32 = eng.perm_arena.alloc(layout.n_total * @sizeOf(f32));
        const d_grad_f32 = eng.perm_arena.alloc(layout.n_total * @sizeOf(f32));
        const d_m_f32 = eng.perm_arena.alloc(layout.n_total * @sizeOf(f32));
        const d_v_f32 = eng.perm_arena.alloc(v_len * @sizeOf(f32));
        const d_partial_sq_f32 = eng.perm_arena.alloc(256 * @sizeOf(f32));
        const d_scale_and_norm_f32 = eng.perm_arena.alloc(8 * @sizeOf(f32));
        const d_sum_nats_f32 = eng.perm_arena.alloc(4 * @sizeOf(f32));

        const host_w = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(host_w);
        initHostWeightsF32(host_w, layout, seed);

        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_W_f32, host_w.ptr, layout.n_total * @sizeOf(f32), eng.stream), "upload W_f32");
        cu.checkCu(cu.cuMemsetD32Async(d_grad_f32, 0, layout.n_total, eng.stream), "zero grad");
        cu.checkCu(cu.cuMemsetD32Async(d_m_f32, 0, layout.n_total, eng.stream), "zero m");
        cu.checkCu(cu.cuMemsetD32Async(d_v_f32, 0, v_len, eng.stream), "zero v");
        cu.checkCu(cu.cuMemsetD32Async(d_chan_states_f32, 0, @as(usize, n_ch) * @as(usize, L) * @as(usize, D), eng.stream), "zero chan_states");
        cu.checkCu(cu.cuMemsetD32Async(d_scale_and_norm_f32, 0, 8, eng.stream), "zero scale_and_norm");

        var self = GpuModelV6{
            .layout = layout,
            .n_channels = n_ch,
            .opt_kind = opt_kind,
            .v_len = v_len,
            .d_W_f32 = d_W_f32,
            .d_W_bf16 = d_W_bf16,
            .d_grad_f32 = d_grad_f32,
            .d_m_f32 = d_m_f32,
            .d_v_f32 = d_v_f32,
            .d_chan_states_f32 = d_chan_states_f32,
            .d_partial_sq_f32 = d_partial_sq_f32,
            .d_scale_and_norm_f32 = d_scale_and_norm_f32,
            .d_sum_nats_f32 = d_sum_nats_f32,
            .opt_step = 0,
        };
        self.refreshBf16Weights(eng);
        eng.sync();
        return self;
    }

    pub fn refreshBf16Weights(self: *const GpuModelV6, eng: *const GpuEngineV6) void {
        var src = self.d_W_f32;
        var dst = self.d_W_bf16;
        var n_u32: u32 = @intCast(self.layout.n_decay);
        var params = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        const blocks: c_uint = (n_u32 + 255) / 256;
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, blocks, 1, 1, 256, 1, 1, 0, eng.stream, &params, null), "f32_to_bf16 weights");
    }

    pub fn zeroGrads(self: *const GpuModelV6, eng: *const GpuEngineV6) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.layout.n_total, eng.stream), "zeroGrads");
    }

    pub inline fn stateFloatsPerBatch(self: *const GpuModelV6) usize {
        return @as(usize, self.layout.L) * @as(usize, self.layout.D);
    }

    pub inline fn ptrWF32(self: *const GpuModelV6, off: usize) cu.CUdeviceptr {
        return self.d_W_f32 + off * @sizeOf(f32);
    }
    pub inline fn ptrWBf16(self: *const GpuModelV6, off: usize) cu.CUdeviceptr {
        return self.d_W_bf16 + off * @sizeOf(u16);
    }
    pub inline fn ptrGradF32(self: *const GpuModelV6, off: usize) cu.CUdeviceptr {
        return self.d_grad_f32 + off * @sizeOf(f32);
    }

    /// Enqueues the entire Roofline-fused `7`-line forward (+ backward) pass onto `eng.stream` asynchronously
    /// (`0` `cuStreamSynchronize` stalls!). Returns the device pointer `d_loss_nats_f32 [B * C]` inside `work_arena`
    /// while `work_arena` is reset back to `outer_mark` after the caller queues any loss consumption on `eng.stream`.
    pub fn enqueueForwardBackwardGpu(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        use_pinned_ring: bool,
        d_batch_h_f32: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_nats_out: cu.CUdeviceptr,
        d_dh0_out_opt: ?cu.CUdeviceptr,
    ) void {
        self.enqueueForwardBackwardGpuEx(
            eng,
            seq_i16,
            tgt_i32,
            use_pinned_ring,
            d_batch_h_f32,
            B,
            C,
            do_backward,
            d_loss_nats_out,
            d_dh0_out_opt,
            null,
        );
    }

    fn enqueueForwardBackwardGpuEx(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        use_pinned_ring: bool,
        d_batch_h_f32: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_nats_out: cu.CUdeviceptr,
        d_dh0_out_opt: ?cu.CUdeviceptr,
        d_scores_copy_opt: ?cu.CUdeviceptr,
    ) void {
        const D = self.layout.D;
        const L = self.layout.L;
        const T: u32 = B * C;
        const t_usz: usize = T;
        const d_usz: usize = D;
        const l_usz: usize = L;
        std.debug.assert(seq_i16.len == t_usz and tgt_i32.len == t_usz);

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_seq_i16 = eng.work_arena.alloc(t_usz * @sizeOf(i16));
        const d_tgt_i32 = eng.work_arena.alloc(t_usz * @sizeOf(i32));
        if (use_pinned_ring and t_usz <= DMA_MAX_TOKS) {
            const dma = eng.acquireDmaSlot(t_usz);
            @memcpy(dma.seq, seq_i16);
            @memcpy(dma.tgt, tgt_i32);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq_i16, dma.seq.ptr, t_usz * @sizeOf(i16), eng.stream), "DMA seq_i16");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt_i32, dma.tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "DMA tgt_i32");
            eng.recordDmaSlot(dma.slot);
        } else {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq_i16, seq_i16.ptr, t_usz * @sizeOf(i16), eng.stream), "upload seq_i16");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt_i32, tgt_i32.ptr, t_usz * @sizeOf(i32), eng.stream), "upload tgt_i32");
        }

        const td_f32_bytes = t_usz * d_usz * @sizeOf(f32);
        const td_bf16_bytes = t_usz * d_usz * @sizeOf(u16);
        const t2d_f32_bytes = t_usz * 2 * d_usz * @sizeOf(f32);
        const t_f32_bytes = t_usz * @sizeOf(f32);

        const d_X_base = eng.work_arena.alloc((l_usz + 1) * td_f32_bytes);
        const d_Xn_base = eng.work_arena.alloc((l_usz + 1) * td_bf16_bytes);
        const d_rstd_base = eng.work_arena.alloc((l_usz + 1) * t_f32_bytes);
        const d_UG_base = eng.work_arena.alloc(l_usz * t2d_f32_bytes);
        const d_H_f32_base = eng.work_arena.alloc(l_usz * td_f32_bytes);
        const d_H_bf16_base = eng.work_arena.alloc(l_usz * td_bf16_bytes);
        const d_proj_tmp = eng.work_arena.alloc(td_f32_bytes);
        const d_scores_f32 = eng.work_arena.alloc(t_usz * 256 * @sizeOf(f32));
        const d_dScores_bf16 = if (do_backward) eng.work_arena.alloc(t_usz * 256 * @sizeOf(u16)) else 0;
        const lbd_f32_bytes = l_usz * @as(usize, B) * d_usz * @sizeOf(f32);
        const d_h_init_all = if (do_backward) eng.work_arena.alloc(lbd_f32_bytes) else 0;
        if (do_backward) {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_h_init_all, d_batch_h_f32, lbd_f32_bytes, eng.stream), "save h_init");
        }

        const chunk_subtiles: u32 = if (C <= 256) 8 else if (C <= 4096) 4 else 8;
        const chunk_toks: u32 = chunk_subtiles * 32;
        const n_tc: u32 = (C + chunk_toks - 1) / chunk_toks;
        std.debug.assert(n_tc >= 1 and n_tc <= 32);
        const n_dtiles: u32 = D / 32;
        const chunk_buf_bytes = @as(usize, B) * @as(usize, n_tc) * d_usz * @sizeOf(f32);
        const d_chunk_A = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_chunk_B = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_chunk_in = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;

        // 1. Fused Line 1 + Layer 0 Line 3 (`1` warp/row, `0` barriers, `0` SMEM): `x0 = E[byte]`, `xn0 = rmsNorm(x0)`
        {
            var p_e = self.ptrWF32(self.layout.offE());
            var p_seq = d_seq_i16;
            var p_x0 = d_X_base;
            var p_xn0 = d_Xn_base;
            var p_rs0 = d_rstd_base;
            var p_t = T;
            var p_d = D;
            var args = [_]*anyopaque{
                @ptrCast(&p_e),   @ptrCast(&p_seq), @ptrCast(&p_x0), @ptrCast(&p_xn0),
                @ptrCast(&p_rs0), @ptrCast(&p_t),   @ptrCast(&p_d),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "embed_rms_norm_fwd_bf16");
        }

        // 2. Layers `0 .. L - 1`
        const bd_f32_bytes = @as(usize, B) * d_usz * @sizeOf(f32);
        for (0..l_usz) |l| {
            const d_X_l = d_X_base + l * td_f32_bytes;
            const d_X_next = d_X_base + (l + 1) * td_f32_bytes;
            const d_Xn_l = d_Xn_base + l * td_bf16_bytes;
            const d_Xn_next = d_Xn_base + (l + 1) * td_bf16_bytes;
            const d_rstd_next = d_rstd_base + (l + 1) * t_f32_bytes;
            const d_UG_l = d_UG_base + l * t2d_f32_bytes;
            const d_H_f32_l = d_H_f32_base + l * td_f32_bytes;
            const d_H_bf16_l = d_H_bf16_base + l * td_bf16_bytes;
            const d_h_state_l = d_batch_h_f32 + l * bd_f32_bytes;
            const d_bg_l = self.ptrWF32(self.layout.offBG(l));

            // Line 4: `UG = X_norm * W_in^T` (`BF16` Tensor Cores)
            cu.gemmRowMajor(
                eng.blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_T,
                T,
                2 * D,
                D,
                1.0,
                d_Xn_l,
                cu.CUDA_R_16BF,
                self.ptrWBf16(self.layout.offWIn(l)),
                cu.CUDA_R_16BF,
                0.0,
                d_UG_l,
                cu.CUDA_R_32F,
            );

            // Line 5: `100%` Coalesced `32x32` Corner-Turn Resolvent Scan (`1`-pass for `C <= 256`, `2`-pass `128`-tok chunks for `C <= 4096`)
            if (n_tc > 1) {
                {
                    var p_ug = d_UG_l;
                    var p_bg = d_bg_l;
                    var p_seq = d_seq_i16;
                    var p_ca = d_chunk_A;
                    var p_cb = d_chunk_B;
                    var p_b = B;
                    var p_c = C;
                    var p_d = D;
                    var p_cs = chunk_subtiles;
                    var args = [_]*anyopaque{
                        @ptrCast(&p_ug), @ptrCast(&p_bg), @ptrCast(&p_seq), @ptrCast(&p_ca),
                        @ptrCast(&p_cb), @ptrCast(&p_b),  @ptrCast(&p_c),   @ptrCast(&p_d),
                        @ptrCast(&p_cs),
                    };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "resolvent_fwd_pass1");
                }
                {
                    var p_ca = d_chunk_A;
                    var p_cb = d_chunk_B;
                    var p_hst = d_h_state_l;
                    var p_cin = d_chunk_in;
                    var p_b = B;
                    var p_d = D;
                    var p_ntc = n_tc;
                    var args = [_]*anyopaque{
                        @ptrCast(&p_ca),  @ptrCast(&p_cb), @ptrCast(&p_hst), @ptrCast(&p_cin),
                        @ptrCast(&p_b),   @ptrCast(&p_d),  @ptrCast(&p_ntc),
                    };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "resolvent_fwd_interchunk");
                }
            }
            {
                var p_ug = d_UG_l;
                var p_bg = d_bg_l;
                var p_seq = d_seq_i16;
                var p_hst = d_h_state_l;
                var p_cin = d_chunk_in;
                var p_hf = d_H_f32_l;
                var p_hb = d_H_bf16_l;
                var p_b = B;
                var p_c = C;
                var p_d = D;
                var p_cs = chunk_subtiles;
                var p_use: u32 = if (n_tc > 1) 1 else 0;
                var args = [_]*anyopaque{
                    @ptrCast(&p_ug),  @ptrCast(&p_bg),  @ptrCast(&p_seq), @ptrCast(&p_hst),
                    @ptrCast(&p_cin), @ptrCast(&p_hf),  @ptrCast(&p_hb),  @ptrCast(&p_b),
                    @ptrCast(&p_c),   @ptrCast(&p_d),   @ptrCast(&p_cs),  @ptrCast(&p_use),
                };
                cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "resolvent_fwd_emit");
            }

            // Line 6 + Next Line 3/7 Fused: `proj = H * W_out^T` (`beta = 0.0`), `X_next = X_l + proj`, `Xn_next = rmsNorm(X_next)`
            cu.gemmRowMajor(
                eng.blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_T,
                T,
                D,
                D,
                1.0,
                d_H_bf16_l,
                cu.CUDA_R_16BF,
                self.ptrWBf16(self.layout.offWOut(l)),
                cu.CUDA_R_16BF,
                0.0,
                d_proj_tmp,
                cu.CUDA_R_32F,
            );
            {
                var p_xp = d_X_l;
                var p_pr = d_proj_tmp;
                var p_xn = d_X_next;
                var p_xnb = d_Xn_next;
                var p_rsn = d_rstd_next;
                var p_t = T;
                var p_d = D;
                var args = [_]*anyopaque{
                    @ptrCast(&p_xp),  @ptrCast(&p_pr), @ptrCast(&p_xn), @ptrCast(&p_xnb),
                    @ptrCast(&p_rsn), @ptrCast(&p_t),  @ptrCast(&p_d),
                };
                cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "residual_add_rms_norm_fwd_bf16");
            }
        }

        // 3. Line 7: `scores = Xn_L * E^T` (`Xn_L` is already ready from layer `L - 1`!)
        const d_X_L = d_X_base + l_usz * td_f32_bytes;
        const d_Xn_L = d_Xn_base + l_usz * td_bf16_bytes;
        const d_rstd_L = d_rstd_base + l_usz * t_f32_bytes;
        cu.gemmRowMajor(
            eng.blas,
            cu.CUBLAS_OP_N,
            cu.CUBLAS_OP_T,
            T,
            256,
            D,
            1.0,
            d_Xn_L,
            cu.CUDA_R_16BF,
            self.ptrWBf16(self.layout.offE()),
            cu.CUDA_R_16BF,
            0.0,
            d_scores_f32,
            cu.CUDA_R_32F,
        );

        if (d_scores_copy_opt) |d_dst| {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_dst, d_scores_f32, t_usz * 256 * @sizeOf(f32), eng.stream), "copy scores_f32");
        }

        // 4. Standard Softmax + Cross-Entropy
        {
            var p_sc = d_scores_f32;
            var p_tg = d_tgt_i32;
            var p_ls = d_loss_nats_out;
            var p_ds = d_dScores_bf16;
            var p_t = T;
            var p_cg: u32 = if (do_backward) 1 else 0;
            var args = [_]*anyopaque{ @ptrCast(&p_sc), @ptrCast(&p_tg), @ptrCast(&p_ls), @ptrCast(&p_ds), @ptrCast(&p_t), @ptrCast(&p_cg) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.softmax_ce_fwd_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "softmax_ce_fwd_bwd");
        }

        if (do_backward) {
            std.debug.assert(l_usz <= MAX_OVERLAP_LAYERS);
            const ev_slot = eng.wgrad_ring_cursor & (DMA_RING_SLOTS - 1);
            eng.wgrad_ring_cursor += 1;
            const evs = &eng.wgrad_events[ev_slot];
            const ev_top = evs[0];
            const ev_dx0 = evs[2 * MAX_OVERLAP_LAYERS + 1];
            const ev_done = evs[2 * MAX_OVERLAP_LAYERS + 2];

            const t2d_bf16_bytes = t_usz * 2 * d_usz * @sizeOf(u16);
            const d_dX_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dX_norm_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dH_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dX_bf16_all = eng.work_arena.alloc(l_usz * td_bf16_bytes);
            const d_dUG_bf16_all = eng.work_arena.alloc(l_usz * t2d_bf16_bytes);
            const d_db_partial_all = eng.work_arena.alloc(l_usz * chunk_buf_bytes);
            const e_chunk_toks: u32 = 128;
            const n_echunks: u32 = (T + e_chunk_toks - 1) / e_chunk_toks;
            const d_de_partial_f32 = eng.work_arena.alloc(@as(usize, n_echunks) * 256 * d_usz * @sizeOf(f32));

            // Fork `dE_top += dScores^T * Xn_L` onto `wgrad_stream` while `eng.stream` computes `dX_norm = dScores * E`!
            cu.checkCu(cu.cuEventRecord(ev_top, eng.stream), "rec ev_top");
            cu.checkCu(cu.cuStreamWaitEvent(eng.wgrad_stream, ev_top, 0), "wait ev_top");
            cu.gemmRowMajor(
                eng.wgrad_blas,
                cu.CUBLAS_OP_T,
                cu.CUBLAS_OP_N,
                256,
                D,
                T,
                1.0,
                d_dScores_bf16,
                cu.CUDA_R_16BF,
                d_Xn_L,
                cu.CUDA_R_16BF,
                1.0,
                self.ptrGradF32(self.layout.offE()),
                cu.CUDA_R_32F,
            );

            cu.gemmRowMajor(
                eng.blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_N,
                T,
                D,
                256,
                1.0,
                d_dScores_bf16,
                cu.CUDA_R_16BF,
                self.ptrWBf16(self.layout.offE()),
                cu.CUDA_R_16BF,
                0.0,
                d_dX_norm_f32,
                cu.CUDA_R_32F,
            );
            {
                var p_dxn = d_dX_norm_f32;
                var p_x = d_X_L;
                var p_rs = d_rstd_L;
                var p_dx = d_dX_f32;
                var p_dxb = d_dX_bf16_all + (l_usz - 1) * td_bf16_bytes;
                var p_t = T;
                var p_d = D;
                var p_add: u32 = 0;
                var p_ebf: u32 = 1;
                var args = [_]*anyopaque{
                    @ptrCast(&p_dxn), @ptrCast(&p_x), @ptrCast(&p_rs),  @ptrCast(&p_dx),  @ptrCast(&p_dxb),
                    @ptrCast(&p_t),   @ptrCast(&p_d), @ptrCast(&p_add), @ptrCast(&p_ebf),
                };
                cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_norm_bwd top");
            }
            cu.checkCu(cu.cuEventRecord(evs[1 + (l_usz - 1)], eng.stream), "rec ev_dx top");

            // Reverse layers `l_rev = L - 1 .. 0`
            var l_rev: usize = l_usz;
            while (l_rev > 0) {
                l_rev -= 1;
                const d_X_l = d_X_base + l_rev * td_f32_bytes;
                const d_Xn_l = d_Xn_base + l_rev * td_bf16_bytes;
                const d_rstd_l = d_rstd_base + l_rev * t_f32_bytes;
                const d_UG_l = d_UG_base + l_rev * t2d_f32_bytes;
                const d_H_f32_l = d_H_f32_base + l_rev * td_f32_bytes;
                const d_H_bf16_l = d_H_bf16_base + l_rev * td_bf16_bytes;
                const d_bg_l = self.ptrWF32(self.layout.offBG(l_rev));
                const d_dX_bf16_l = d_dX_bf16_all + l_rev * td_bf16_bytes;
                const d_dUG_bf16_l = d_dUG_bf16_all + l_rev * t2d_bf16_bytes;
                const d_db_partial_l = d_db_partial_all + l_rev * chunk_buf_bytes;

                // Overlap `dW_out[l_rev] += dX^T * H` on `wgrad_stream` while `eng.stream` computes `dH = dX * W_out` + scan!
                cu.checkCu(cu.cuStreamWaitEvent(eng.wgrad_stream, evs[1 + l_rev], 0), "wait ev_dx");
                cu.gemmRowMajor(
                    eng.wgrad_blas,
                    cu.CUBLAS_OP_T,
                    cu.CUBLAS_OP_N,
                    D,
                    D,
                    T,
                    1.0,
                    d_dX_bf16_l,
                    cu.CUDA_R_16BF,
                    d_H_bf16_l,
                    cu.CUDA_R_16BF,
                    1.0,
                    self.ptrGradF32(self.layout.offWOut(l_rev)),
                    cu.CUDA_R_32F,
                );

                cu.gemmRowMajor(
                    eng.blas,
                    cu.CUBLAS_OP_N,
                    cu.CUBLAS_OP_N,
                    T,
                    D,
                    D,
                    1.0,
                    d_dX_bf16_l,
                    cu.CUDA_R_16BF,
                    self.ptrWBf16(self.layout.offWOut(l_rev)),
                    cu.CUDA_R_16BF,
                    0.0,
                    d_dH_f32,
                    cu.CUDA_R_32F,
                );

                // Reverse `100%` Coalesced `32x32` Corner-Turn Resolvent Scan
                const p_dh0_l: cu.CUdeviceptr = if (d_dh0_out_opt) |base| (base + l_rev * bd_f32_bytes) else 0;
                const w_dh0_u32: u32 = if (d_dh0_out_opt != null) 1 else 0;
                if (n_tc > 1) {
                    {
                        var p_ug = d_UG_l;
                        var p_bg = d_bg_l;
                        var p_dh = d_dH_f32;
                        var p_seq = d_seq_i16;
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_b = B;
                        var p_c = C;
                        var p_d = D;
                        var p_cs = chunk_subtiles;
                        var args = [_]*anyopaque{
                            @ptrCast(&p_ug), @ptrCast(&p_bg),  @ptrCast(&p_dh), @ptrCast(&p_seq),
                            @ptrCast(&p_ca), @ptrCast(&p_cb),  @ptrCast(&p_b),  @ptrCast(&p_c),
                            @ptrCast(&p_d),  @ptrCast(&p_cs),
                        };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "resolvent_bwd_pass1");
                    }
                    {
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_cin = d_chunk_in;
                        var p_dh0 = p_dh0_l;
                        var p_b = B;
                        var p_d = D;
                        var p_ntc = n_tc;
                        var p_wdh = w_dh0_u32;
                        var args = [_]*anyopaque{
                            @ptrCast(&p_ca), @ptrCast(&p_cb), @ptrCast(&p_cin), @ptrCast(&p_dh0),
                            @ptrCast(&p_b),  @ptrCast(&p_d),  @ptrCast(&p_ntc), @ptrCast(&p_wdh),
                        };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "resolvent_bwd_interchunk");
                    }
                }
                {
                    var p_ug = d_UG_l;
                    var p_bg = d_bg_l;
                    var p_hf = d_H_f32_l;
                    var p_hi = d_h_init_all + l_rev * bd_f32_bytes;
                    var p_dh = d_dH_f32;
                    var p_seq = d_seq_i16;
                    var p_cin = d_chunk_in;
                    var p_dug = d_dUG_bf16_l;
                    var p_dbp = d_db_partial_l;
                    var p_dh0 = p_dh0_l;
                    var p_b = B;
                    var p_c = C;
                    var p_d = D;
                    var p_cs = chunk_subtiles;
                    var p_use: u32 = if (n_tc > 1) 1 else 0;
                    var p_wdh: u32 = if (n_tc == 1) w_dh0_u32 else 0;
                    var args = [_]*anyopaque{
                        @ptrCast(&p_ug),  @ptrCast(&p_bg),  @ptrCast(&p_hf),  @ptrCast(&p_hi),
                        @ptrCast(&p_dh),  @ptrCast(&p_seq), @ptrCast(&p_cin), @ptrCast(&p_dug),
                        @ptrCast(&p_dbp), @ptrCast(&p_dh0), @ptrCast(&p_b),   @ptrCast(&p_c),
                        @ptrCast(&p_d),   @ptrCast(&p_cs),  @ptrCast(&p_use), @ptrCast(&p_wdh),
                    };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "resolvent_bwd_emit");
                }
                const ev_dug = evs[1 + MAX_OVERLAP_LAYERS + l_rev];
                cu.checkCu(cu.cuEventRecord(ev_dug, eng.stream), "rec ev_dug");

                // Overlap `db_g` reduction + `dW_in += dUG^T * Xn_l` on `wgrad_stream`!
                cu.checkCu(cu.cuStreamWaitEvent(eng.wgrad_stream, ev_dug, 0), "wait ev_dug");
                {
                    var p_part = d_db_partial_l;
                    var p_dst = self.ptrGradF32(self.layout.offBG(l_rev));
                    var p_rows: u32 = B * n_tc;
                    var p_cols = D;
                    var args = [_]*anyopaque{ @ptrCast(&p_part), @ptrCast(&p_dst), @ptrCast(&p_rows), @ptrCast(&p_cols) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (D + 127) / 128, 1, 1, 128, 1, 1, 0, eng.wgrad_stream, &args, null), "reduce db_g");
                }
                cu.gemmRowMajor(
                    eng.wgrad_blas,
                    cu.CUBLAS_OP_T,
                    cu.CUBLAS_OP_N,
                    2 * D,
                    D,
                    T,
                    1.0,
                    d_dUG_bf16_l,
                    cu.CUDA_R_16BF,
                    d_Xn_l,
                    cu.CUDA_R_16BF,
                    1.0,
                    self.ptrGradF32(self.layout.offWIn(l_rev)),
                    cu.CUDA_R_32F,
                );

                // Critical activation-grad path continues immediately on `eng.stream`:
                cu.gemmRowMajor(
                    eng.blas,
                    cu.CUBLAS_OP_N,
                    cu.CUBLAS_OP_N,
                    T,
                    D,
                    2 * D,
                    1.0,
                    d_dUG_bf16_l,
                    cu.CUDA_R_16BF,
                    self.ptrWBf16(self.layout.offWIn(l_rev)),
                    cu.CUDA_R_16BF,
                    0.0,
                    d_dX_norm_f32,
                    cu.CUDA_R_32F,
                );

                // Fused `RMSNorm` backward added onto residual `dX_f32` + `dX_bf16` emit for `l_rev - 1`
                {
                    var p_dxn = d_dX_norm_f32;
                    var p_x = d_X_l;
                    var p_rs = d_rstd_l;
                    var p_dx = d_dX_f32;
                    var p_dxb = if (l_rev > 0) (d_dX_bf16_all + (l_rev - 1) * td_bf16_bytes) else @as(cu.CUdeviceptr, 0);
                    var p_t = T;
                    var p_d = D;
                    var p_add: u32 = 1;
                    var p_ebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{
                        @ptrCast(&p_dxn), @ptrCast(&p_x), @ptrCast(&p_rs),  @ptrCast(&p_dx),  @ptrCast(&p_dxb),
                        @ptrCast(&p_t),   @ptrCast(&p_d), @ptrCast(&p_add), @ptrCast(&p_ebf),
                    };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_norm_bwd layer");
                }
                if (l_rev > 0) {
                    cu.checkCu(cu.cuEventRecord(evs[1 + (l_rev - 1)], eng.stream), "rec ev_dx layer");
                } else {
                    cu.checkCu(cu.cuEventRecord(ev_dx0, eng.stream), "rec ev_dx0");
                }
            }

            // Bottom `x_0 = E[byte]` zero-barrier `32 KiB` SMEM tile scatter + deterministic row reduction on `wgrad_stream`:
            cu.checkCu(cu.cuStreamWaitEvent(eng.wgrad_stream, ev_dx0, 0), "wait ev_dx0");
            {
                var p_dx0 = d_dX_f32;
                var p_seq = d_seq_i16;
                var p_part = d_de_partial_f32;
                var p_t = T;
                var p_d = D;
                var p_ct = e_chunk_toks;
                var args = [_]*anyopaque{ @ptrCast(&p_dx0), @ptrCast(&p_seq), @ptrCast(&p_part), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_ct) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.embed_grad_tile_f32, (D + 255) / 256, n_echunks, 8, 256, 1, 1, 0, eng.wgrad_stream, &args, null), "embed_grad_tile_f32");
            }
            {
                var p_part = d_de_partial_f32;
                var p_de = self.ptrGradF32(self.layout.offE());
                var p_rows = n_echunks;
                var p_cols: u32 = 256 * D;
                var args = [_]*anyopaque{ @ptrCast(&p_part), @ptrCast(&p_de), @ptrCast(&p_rows), @ptrCast(&p_cols) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (256 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.wgrad_stream, &args, null), "reduce dE");
            }
            cu.checkCu(cu.cuEventRecord(ev_done, eng.wgrad_stream), "rec ev_wgrad_done");
            cu.checkCu(cu.cuStreamWaitEvent(eng.stream, ev_done, 0), "join ev_wgrad_done");
        }
    }

    /// Synchronous forward(+backward) wrapper returning per-token `host_loss_nats_out [B * C]`
    /// (used for held-out `[EVAL]`, `[FUTURE-OOD]`, and `resolvent-prove`).
    pub fn forwardBackwardBatchGpu(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        d_batch_h_f32: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        host_loss_nats_out: []f32,
        d_dh0_out_opt: ?cu.CUdeviceptr,
    ) void {
        const t_usz: usize = @as(usize, B) * @as(usize, C);
        std.debug.assert(host_loss_nats_out.len >= t_usz);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
        self.enqueueForwardBackwardGpu(eng, seq_i16, tgt_i32, true, d_batch_h_f32, B, C, do_backward, d_loss, d_dh0_out_opt);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_loss_nats_out.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "download loss_nats");
        eng.sync();
    }

    /// Forward-only batch evaluation returning both per-token `loss_nats [B*C]` and full `scores [B*C*256]`
    /// for exact top-1 argmax accuracy on mechanistic probes.
    pub fn forwardScoresBatchGpu(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        d_batch_h_f32: cu.CUdeviceptr,
        B: u32,
        C: u32,
        host_loss_nats_out: []f32,
        host_scores_out: []f32,
    ) void {
        const t_usz: usize = @as(usize, B) * @as(usize, C);
        std.debug.assert(host_loss_nats_out.len >= t_usz);
        std.debug.assert(host_scores_out.len >= t_usz * 256);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
        const d_scores_copy = eng.work_arena.alloc(t_usz * 256 * @sizeOf(f32));
        self.enqueueForwardBackwardGpuEx(eng, seq_i16, tgt_i32, true, d_batch_h_f32, B, C, false, d_loss, null, d_scores_copy);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_loss_nats_out.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "download loss_nats");
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_scores_out.ptr, d_scores_copy, t_usz * 256 * @sizeOf(f32), eng.stream), "download scores_f32");
        eng.sync();
    }

    pub fn enqueueAdamWGpu(
        self: *GpuModelV6,
        eng: *const GpuEngineV6,
        valid_tokens: usize,
        d_loss_opt: cu.CUdeviceptr,
        loss_T: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
    ) void {
        if (valid_tokens == 0) return;
        self.opt_step += 1;

        const inv_tokens: f32 = 1.0 / @as(f32, @floatFromInt(valid_tokens));
        const n_total_u32: u32 = @intCast(self.layout.n_total);
        const n_decay_u32: u32 = @intCast(self.layout.n_decay);
        const n_blocks: u32 = @min(@as(u32, 256), (n_total_u32 + 255) / 256);

        {
            var p_g = self.d_grad_f32;
            var p_psq = self.d_partial_sq_f32;
            var p_nt = n_total_u32;
            var p_inv = inv_tokens;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_psq), @ptrCast(&p_nt), @ptrCast(&p_inv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blocks, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "grad_norm_partial_sq");
        }
        {
            var p_psq = self.d_partial_sq_f32;
            var p_ls = d_loss_opt;
            var p_sn = self.d_scale_and_norm_f32;
            var p_nb = n_blocks;
            var p_lt = loss_T;
            var p_inv = inv_tokens;
            var p_mgn = max_grad_norm;
            var args = [_]*anyopaque{
                @ptrCast(&p_psq), @ptrCast(&p_ls),  @ptrCast(&p_sn),  @ptrCast(&p_nb),
                @ptrCast(&p_lt),  @ptrCast(&p_inv), @ptrCast(&p_mgn),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_grad_clip, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "finalize_grad_clip");
        }

        if (self.opt_kind == .resolvent_adam) {
            self.enqueueResolventAdamUpdate(eng, lr, beta1, beta2, eps, wd);
            return;
        }

        const step_f64: f64 = @floatFromInt(self.opt_step);
        const bc1 = 1.0 - std.math.pow(f64, @as(f64, beta1), step_f64);
        const bc2 = 1.0 - std.math.pow(f64, @as(f64, beta2), step_f64);
        const inv_bc1: f32 = @floatCast(1.0 / bc1);
        const inv_bc2: f32 = @floatCast(1.0 / bc2);

        {
            var p_wf = self.d_W_f32;
            var p_wb = self.d_W_bf16;
            var p_g = self.d_grad_f32;
            var p_m = self.d_m_f32;
            var p_v = self.d_v_f32;
            var p_sn = self.d_scale_and_norm_f32;
            var p_nd = n_decay_u32;
            var p_nt = n_total_u32;
            var p_lr = lr;
            var p_b1 = beta1;
            var p_b2 = beta2;
            var p_ibc1 = inv_bc1;
            var p_ibc2 = inv_bc2;
            var p_eps = eps;
            var p_wd = wd;
            var args = [_]*anyopaque{
                @ptrCast(&p_wf),   @ptrCast(&p_wb),  @ptrCast(&p_g),    @ptrCast(&p_m),
                @ptrCast(&p_v),    @ptrCast(&p_sn),  @ptrCast(&p_nd),   @ptrCast(&p_nt),
                @ptrCast(&p_lr),   @ptrCast(&p_b1),  @ptrCast(&p_b2),   @ptrCast(&p_ibc1),
                @ptrCast(&p_ibc2), @ptrCast(&p_eps), @ptrCast(&p_wd),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.adamw_step_unified, (n_total_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "adamw_step_unified");
        }
    }

    /// Resolvent Adam (rank-1 factored `v` + bounded `1D` resolvent step `m / sqrt(v + m^2 + s0^2)`, `0` bias-correction clock).
    /// Uses `scale_and_norm[0]` from `v6_finalize_grad_clip` (`max_grad_norm = 0` for local unclipped, `-1` for unit-norm).
    fn enqueueResolventAdamUpdate(self: *GpuModelV6, eng: *const GpuEngineV6, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32) void {
        const st = self.layout.resolventAdamState();
        const D: u32 = self.layout.D;
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = eps * eps;
        const n_rows_u32: u32 = @intCast(st.n_rows);
        const n_mat_u32: u32 = @intCast(st.n_mat);
        const fsz: u64 = @sizeOf(f32);
        const d_r = self.d_v_f32 + @as(u64, st.off_r) * fsz;
        const d_c = self.d_v_f32 + @as(u64, st.off_c) * fsz;
        const d_im = self.d_v_f32 + @as(u64, st.off_im) * fsz;
        const d_vb = self.d_v_f32 + @as(u64, st.off_vb) * fsz;
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_and_norm_f32;
            var p_r = d_r;
            var p_nr = n_rows_u32;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_r), @ptrCast(&p_nr), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_row_stats, (n_rows_u32 + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "radam_row_stats");
        }
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_and_norm_f32;
            var p_c = d_c;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_stats, n_mat_u32, D / 32, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_col_stats");
        }
        {
            var p_c = d_c;
            var p_im = d_im;
            var p_d = D;
            var p_id = inv_D;
            var args = [_]*anyopaque{ @ptrCast(&p_c), @ptrCast(&p_im), @ptrCast(&p_d), @ptrCast(&p_id) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_mean, n_mat_u32, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_col_mean");
        }
        {
            std.debug.assert(@popCount(D) == 1);
            const log2_D: u32 = @ctz(D);
            const n_total_u32: u32 = @intCast(self.layout.n_total);
            var p_wf = self.d_W_f32;
            var p_wb = self.d_W_bf16;
            var p_g = self.d_grad_f32;
            var p_m = self.d_m_f32;
            var p_r = d_r;
            var p_c = d_c;
            var p_im = d_im;
            var p_vb = d_vb;
            var p_sn = self.d_scale_and_norm_f32;
            var p_nd: u32 = @intCast(self.layout.n_decay);
            var p_nt = n_total_u32;
            var p_l2d = log2_D;
            var p_lr = lr;
            var p_b1 = beta1;
            var p_b2 = beta2;
            var p_s0 = sigma0_sq;
            var p_wd = wd;
            var args = [_]*anyopaque{
                @ptrCast(&p_wf), @ptrCast(&p_wb), @ptrCast(&p_g),  @ptrCast(&p_m),  @ptrCast(&p_r),  @ptrCast(&p_c),
                @ptrCast(&p_im), @ptrCast(&p_vb), @ptrCast(&p_sn), @ptrCast(&p_nd), @ptrCast(&p_nt), @ptrCast(&p_l2d),
                @ptrCast(&p_lr), @ptrCast(&p_b1), @ptrCast(&p_b2), @ptrCast(&p_s0), @ptrCast(&p_wd),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_update, (n_total_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_update");
        }
    }

    /// Zero-PCIe-Stall Asynchronous Training Step (`B = 1` continuous pipe on `d_chan_states_f32`):
    /// Accumulates `step_bpb` + exact per-step `ema_bpb` on-GPU inside `v6_finalize_grad_clip` (`0` extra kernel launches!),
    /// and ONLY synchronizes & downloads `{step_bpb, ema_bpb, grad_norm}` when `sync_telemetry = true`!
    pub fn stepTrainSinglePipeAsyncGpu(
        self: *GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
        sync_telemetry: bool,
    ) struct { step_bpb: f64, ema_bpb: f64, grad_norm: f32 } {
        const c_u32: u32 = @intCast(seq_i16.len);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_loss = eng.work_arena.alloc(seq_i16.len * @sizeOf(f32));
        self.enqueueForwardBackwardGpu(eng, seq_i16, tgt_i32, true, self.d_chan_states_f32, 1, c_u32, true, d_loss, null);
        self.enqueueAdamWGpu(eng, seq_i16.len, d_loss, c_u32, lr, beta1, beta2, eps, wd, max_grad_norm);

        if (sync_telemetry) {
            const telem: *[8]f32 = @ptrCast(@alignCast(eng.pinned_telem_raw.?));
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&telem[0], self.d_scale_and_norm_f32, 5 * @sizeOf(f32), eng.stream), "DtoH telem");
            eng.sync();
            return .{ .step_bpb = telem[2], .ema_bpb = telem[3], .grad_norm = telem[1] };
        }
        return .{ .step_bpb = 0.0, .ema_bpb = 0.0, .grad_norm = 0.0 };
    }

    pub const StepBreakdownUs = struct {
        total_us: f64 = 0.0,
        dma_us: f64 = 0.0,
        gemm_us: f64 = 0.0,
        scan_fwd_us: f64 = 0.0,
        scan_bwd_us: f64 = 0.0,
        norm_res_us: f64 = 0.0,
        softmax_ce_us: f64 = 0.0,
        embed_bwd_us: f64 = 0.0,
        adamw_us: f64 = 0.0,
    };

    /// Measures exact `P0` GPU hardware `CUevent` microsecond breakdown across `iters` steps (`B = 1, C = seq_i16.len`).
    pub fn profileStepBreakdownUs(
        self: *GpuModelV6,
        eng: *GpuEngineV6,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        iters: usize,
    ) StepBreakdownUs {
        var ev_a: cu.CUevent = null;
        var ev_b: cu.CUevent = null;
        cu.checkCu(cu.cuEventCreate(&ev_a, 0), "ev_a");
        cu.checkCu(cu.cuEventCreate(&ev_b, 0), "ev_b");
        defer {
            _ = cu.cuEventDestroy_v2(ev_a);
            _ = cu.cuEventDestroy_v2(ev_b);
        }

        const measure = struct {
            fn us(stream: cu.CUstream, a: cu.CUevent, b: cu.CUevent) f64 {
                cu.checkCu(cu.cuEventRecord(b, stream), "rec b");
                cu.checkCu(cu.cuEventSynchronize(b), "sync b");
                var ms: f32 = 0.0;
                cu.checkCu(cu.cuEventElapsedTime(&ms, a, b), "elapsed");
                cu.checkCu(cu.cuEventRecord(a, stream), "rec a");
                return @as(f64, ms) * 1000.0;
            }
        }.us;

        const D = self.layout.D;
        const L = self.layout.L;
        const B: u32 = 1;
        const C: u32 = @intCast(seq_i16.len);
        const T: u32 = C;
        const t_usz: usize = T;
        const d_usz: usize = D;
        const l_usz: usize = L;

        var out = StepBreakdownUs{};
        eng.sync();
        for (0..iters) |_| {
            const mark = eng.work_arena.mark();
            defer eng.work_arena.resetTo(mark);

            const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
            const d_seq_i16 = eng.work_arena.alloc(t_usz * @sizeOf(i16));
            const d_tgt_i32 = eng.work_arena.alloc(t_usz * @sizeOf(i32));
            const td_f32_bytes = t_usz * d_usz * @sizeOf(f32);
            const td_bf16_bytes = t_usz * d_usz * @sizeOf(u16);
            const t2d_f32_bytes = t_usz * 2 * d_usz * @sizeOf(f32);
            const t_f32_bytes = t_usz * @sizeOf(f32);

            const d_X_base = eng.work_arena.alloc((l_usz + 1) * td_f32_bytes);
            const d_Xn_base = eng.work_arena.alloc((l_usz + 1) * td_bf16_bytes);
            const d_rstd_base = eng.work_arena.alloc((l_usz + 1) * t_f32_bytes);
            const d_UG_base = eng.work_arena.alloc(l_usz * t2d_f32_bytes);
            const d_H_f32_base = eng.work_arena.alloc(l_usz * td_f32_bytes);
            const d_H_bf16_base = eng.work_arena.alloc(l_usz * td_bf16_bytes);
            const d_proj_tmp = eng.work_arena.alloc(td_f32_bytes);
            const d_scores_f32 = eng.work_arena.alloc(t_usz * 256 * @sizeOf(f32));
            const d_dScores_bf16 = eng.work_arena.alloc(t_usz * 256 * @sizeOf(u16));
            const d_dX_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dX_bf16 = eng.work_arena.alloc(td_bf16_bytes);
            const d_dX_norm_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dH_f32 = eng.work_arena.alloc(td_f32_bytes);
            const d_dUG_bf16 = eng.work_arena.alloc(t_usz * 2 * d_usz * @sizeOf(u16));

            const chunk_subtiles: u32 = if (C <= 256) 8 else if (C <= 4096) 4 else 8;
            const chunk_toks: u32 = chunk_subtiles * 32;
            const n_tc: u32 = (C + chunk_toks - 1) / chunk_toks;
            const n_dtiles: u32 = D / 32;
            const chunk_buf_bytes = @as(usize, n_tc) * d_usz * @sizeOf(f32);
            const d_chunk_A = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
            const d_chunk_B = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
            const d_chunk_in = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
            const d_db_partial_f32 = eng.work_arena.alloc(chunk_buf_bytes);
            const e_chunk_toks: u32 = 128;
            const n_echunks: u32 = (T + e_chunk_toks - 1) / e_chunk_toks;
            const d_de_partial_f32 = eng.work_arena.alloc(@as(usize, n_echunks) * 256 * d_usz * @sizeOf(f32));

            cu.checkCu(cu.cuEventRecord(ev_a, eng.stream), "start");
            const dma = eng.acquireDmaSlot(t_usz);
            @memcpy(dma.seq, seq_i16);
            @memcpy(dma.tgt, tgt_i32);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq_i16, dma.seq.ptr, t_usz * @sizeOf(i16), eng.stream), "DMA seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt_i32, dma.tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "DMA tgt");
            eng.recordDmaSlot(dma.slot);
            out.dma_us += measure(eng.stream, ev_a, ev_b);

            {
                var p_e = self.ptrWF32(self.layout.offE());
                var p_seq = d_seq_i16;
                var p_x0 = d_X_base;
                var p_xn0 = d_Xn_base;
                var p_rs0 = d_rstd_base;
                var p_t = T;
                var p_d = D;
                var args = [_]*anyopaque{ @ptrCast(&p_e), @ptrCast(&p_seq), @ptrCast(&p_x0), @ptrCast(&p_xn0), @ptrCast(&p_rs0), @ptrCast(&p_t), @ptrCast(&p_d) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.embed_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "embed_rms");
            }
            out.norm_res_us += measure(eng.stream, ev_a, ev_b);

            const bd_f32_bytes = d_usz * @sizeOf(f32);
            for (0..l_usz) |l| {
                const d_X_l = d_X_base + l * td_f32_bytes;
                const d_X_next = d_X_base + (l + 1) * td_f32_bytes;
                const d_Xn_l = d_Xn_base + l * td_bf16_bytes;
                const d_Xn_next = d_Xn_base + (l + 1) * td_bf16_bytes;
                const d_rstd_next = d_rstd_base + (l + 1) * t_f32_bytes;
                const d_UG_l = d_UG_base + l * t2d_f32_bytes;
                const d_H_f32_l = d_H_f32_base + l * td_f32_bytes;
                const d_H_bf16_l = d_H_bf16_base + l * td_bf16_bytes;
                const d_h_state_l = self.d_chan_states_f32 + l * bd_f32_bytes;
                const d_bg_l = self.ptrWF32(self.layout.offBG(l));

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, 1.0, d_Xn_l, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_UG_l, cu.CUDA_R_32F);
                out.gemm_us += measure(eng.stream, ev_a, ev_b);

                if (n_tc > 1) {
                    {
                        var p_ug = d_UG_l;
                        var p_bg = d_bg_l;
                        var p_seq = d_seq_i16;
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_b = B;
                        var p_c = C;
                        var p_d = D;
                        var p_cs = chunk_subtiles;
                        var args = [_]*anyopaque{ @ptrCast(&p_ug), @ptrCast(&p_bg), @ptrCast(&p_seq), @ptrCast(&p_ca), @ptrCast(&p_cb), @ptrCast(&p_b), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_cs) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "fwd_p1");
                    }
                    {
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_hst = d_h_state_l;
                        var p_cin = d_chunk_in;
                        var p_b = B;
                        var p_d = D;
                        var p_ntc = n_tc;
                        var args = [_]*anyopaque{ @ptrCast(&p_ca), @ptrCast(&p_cb), @ptrCast(&p_hst), @ptrCast(&p_cin), @ptrCast(&p_b), @ptrCast(&p_d), @ptrCast(&p_ntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "fwd_ic");
                    }
                }
                {
                    var p_ug = d_UG_l;
                    var p_bg = d_bg_l;
                    var p_seq = d_seq_i16;
                    var p_hst = d_h_state_l;
                    var p_cin = d_chunk_in;
                    var p_hf = d_H_f32_l;
                    var p_hb = d_H_bf16_l;
                    var p_b = B;
                    var p_c = C;
                    var p_d = D;
                    var p_cs = chunk_subtiles;
                    var p_use: u32 = if (n_tc > 1) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&p_ug), @ptrCast(&p_bg), @ptrCast(&p_seq), @ptrCast(&p_hst), @ptrCast(&p_cin), @ptrCast(&p_hf), @ptrCast(&p_hb), @ptrCast(&p_b), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_cs), @ptrCast(&p_use) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "fwd_em");
                }
                out.scan_fwd_us += measure(eng.stream, ev_a, ev_b);

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_H_bf16_l, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offWOut(l)), cu.CUDA_R_16BF, 0.0, d_proj_tmp, cu.CUDA_R_32F);
                out.gemm_us += measure(eng.stream, ev_a, ev_b);

                {
                    var p_xp = d_X_l;
                    var p_pr = d_proj_tmp;
                    var p_xn = d_X_next;
                    var p_xnb = d_Xn_next;
                    var p_rsn = d_rstd_next;
                    var p_t = T;
                    var p_d = D;
                    var args = [_]*anyopaque{ @ptrCast(&p_xp), @ptrCast(&p_pr), @ptrCast(&p_xn), @ptrCast(&p_xnb), @ptrCast(&p_rsn), @ptrCast(&p_t), @ptrCast(&p_d) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "res_rms");
                }
                out.norm_res_us += measure(eng.stream, ev_a, ev_b);
            }

            const d_X_L = d_X_base + l_usz * td_f32_bytes;
            const d_Xn_L = d_Xn_base + l_usz * td_bf16_bytes;
            const d_rstd_L = d_rstd_base + l_usz * t_f32_bytes;
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offE()), cu.CUDA_R_16BF, 0.0, d_scores_f32, cu.CUDA_R_32F);
            out.gemm_us += measure(eng.stream, ev_a, ev_b);

            {
                var p_sc = d_scores_f32;
                var p_tg = d_tgt_i32;
                var p_ls = d_loss;
                var p_ds = d_dScores_bf16;
                var p_t = T;
                var p_cg: u32 = 1;
                var args = [_]*anyopaque{ @ptrCast(&p_sc), @ptrCast(&p_tg), @ptrCast(&p_ls), @ptrCast(&p_ds), @ptrCast(&p_t), @ptrCast(&p_cg) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.softmax_ce_fwd_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "sce");
            }
            out.softmax_ce_us += measure(eng.stream, ev_a, ev_b);

            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 256, D, T, 1.0, d_dScores_bf16, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.layout.offE()), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 256, 1.0, d_dScores_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offE()), cu.CUDA_R_16BF, 0.0, d_dX_norm_f32, cu.CUDA_R_32F);
            out.gemm_us += measure(eng.stream, ev_a, ev_b);

            {
                var p_dxn = d_dX_norm_f32;
                var p_x = d_X_L;
                var p_rs = d_rstd_L;
                var p_dx = d_dX_f32;
                var p_dxb = d_dX_bf16;
                var p_t = T;
                var p_d = D;
                var p_add: u32 = 0;
                var p_ebf: u32 = 1;
                var args = [_]*anyopaque{ @ptrCast(&p_dxn), @ptrCast(&p_x), @ptrCast(&p_rs), @ptrCast(&p_dx), @ptrCast(&p_dxb), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_add), @ptrCast(&p_ebf) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd_top");
            }
            out.norm_res_us += measure(eng.stream, ev_a, ev_b);

            var l_rev: usize = l_usz;
            while (l_rev > 0) {
                l_rev -= 1;
                const d_X_l = d_X_base + l_rev * td_f32_bytes;
                const d_Xn_l = d_Xn_base + l_rev * td_bf16_bytes;
                const d_rstd_l = d_rstd_base + l_rev * t_f32_bytes;
                const d_UG_l = d_UG_base + l_rev * t2d_f32_bytes;
                const d_H_f32_l = d_H_f32_base + l_rev * td_f32_bytes;
                const d_H_bf16_l = d_H_bf16_base + l_rev * td_bf16_bytes;
                const d_bg_l = self.ptrWF32(self.layout.offBG(l_rev));

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_H_bf16_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.layout.offWOut(l_rev)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offWOut(l_rev)), cu.CUDA_R_16BF, 0.0, d_dH_f32, cu.CUDA_R_32F);
                out.gemm_us += measure(eng.stream, ev_a, ev_b);

                if (n_tc > 1) {
                    {
                        var p_ug = d_UG_l;
                        var p_bg = d_bg_l;
                        var p_dh = d_dH_f32;
                        var p_seq = d_seq_i16;
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_b = B;
                        var p_c = C;
                        var p_d = D;
                        var p_cs = chunk_subtiles;
                        var args = [_]*anyopaque{ @ptrCast(&p_ug), @ptrCast(&p_bg), @ptrCast(&p_dh), @ptrCast(&p_seq), @ptrCast(&p_ca), @ptrCast(&p_cb), @ptrCast(&p_b), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_cs) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "bwd_p1");
                    }
                    {
                        var p_ca = d_chunk_A;
                        var p_cb = d_chunk_B;
                        var p_cin = d_chunk_in;
                        var p_dh0: cu.CUdeviceptr = 0;
                        var p_b = B;
                        var p_d = D;
                        var p_ntc = n_tc;
                        var p_wdh: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&p_ca), @ptrCast(&p_cb), @ptrCast(&p_cin), @ptrCast(&p_dh0), @ptrCast(&p_b), @ptrCast(&p_d), @ptrCast(&p_ntc), @ptrCast(&p_wdh) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "bwd_ic");
                    }
                }
                {
                    var p_ug = d_UG_l;
                    var p_bg = d_bg_l;
                    var p_hf = d_H_f32_l;
                    var p_hi = self.d_chan_states_f32 + l_rev * d_usz * @sizeOf(f32);
                    var p_dh = d_dH_f32;
                    var p_seq = d_seq_i16;
                    var p_cin = d_chunk_in;
                    var p_dug = d_dUG_bf16;
                    var p_dbp = d_db_partial_f32;
                    var p_dh0: cu.CUdeviceptr = 0;
                    var p_b = B;
                    var p_c = C;
                    var p_d = D;
                    var p_cs = chunk_subtiles;
                    var p_use: u32 = if (n_tc > 1) 1 else 0;
                    var p_wdh: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&p_ug), @ptrCast(&p_bg), @ptrCast(&p_hf), @ptrCast(&p_hi), @ptrCast(&p_dh), @ptrCast(&p_seq), @ptrCast(&p_cin), @ptrCast(&p_dug), @ptrCast(&p_dbp), @ptrCast(&p_dh0), @ptrCast(&p_b), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_cs), @ptrCast(&p_use), @ptrCast(&p_wdh) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "bwd_em");
                }
                {
                    var p_part = d_db_partial_f32;
                    var p_dst = self.ptrGradF32(self.layout.offBG(l_rev));
                    var p_rows: u32 = B * n_tc;
                    var p_cols = D;
                    var args = [_]*anyopaque{ @ptrCast(&p_part), @ptrCast(&p_dst), @ptrCast(&p_rows), @ptrCast(&p_cols) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (D + 127) / 128, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "red_db");
                }
                out.scan_bwd_us += measure(eng.stream, ev_a, ev_b);

                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, 1.0, d_dUG_bf16, cu.CUDA_R_16BF, d_Xn_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, 1.0, d_dUG_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_dX_norm_f32, cu.CUDA_R_32F);
                out.gemm_us += measure(eng.stream, ev_a, ev_b);

                {
                    var p_dxn = d_dX_norm_f32;
                    var p_x = d_X_l;
                    var p_rs = d_rstd_l;
                    var p_dx = d_dX_f32;
                    var p_dxb = d_dX_bf16;
                    var p_t = T;
                    var p_d = D;
                    var p_add: u32 = 1;
                    var p_ebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&p_dxn), @ptrCast(&p_x), @ptrCast(&p_rs), @ptrCast(&p_dx), @ptrCast(&p_dxb), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_add), @ptrCast(&p_ebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd_l");
                }
                out.norm_res_us += measure(eng.stream, ev_a, ev_b);
            }

            {
                var p_dx0 = d_dX_f32;
                var p_seq = d_seq_i16;
                var p_part = d_de_partial_f32;
                var p_t = T;
                var p_d = D;
                var p_ct = e_chunk_toks;
                var args = [_]*anyopaque{ @ptrCast(&p_dx0), @ptrCast(&p_seq), @ptrCast(&p_part), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_ct) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.embed_grad_tile_f32, (D + 255) / 256, n_echunks, 8, 256, 1, 1, 0, eng.stream, &args, null), "emb_tile");
            }
            {
                var p_part = d_de_partial_f32;
                var p_de = self.ptrGradF32(self.layout.offE());
                var p_rows = n_echunks;
                var p_cols: u32 = 256 * D;
                var args = [_]*anyopaque{ @ptrCast(&p_part), @ptrCast(&p_de), @ptrCast(&p_rows), @ptrCast(&p_cols) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (256 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "emb_red");
            }
            out.embed_bwd_us += measure(eng.stream, ev_a, ev_b);

            self.enqueueAdamWGpu(eng, t_usz, d_loss, C, 1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, 1.0);
            out.adamw_us += measure(eng.stream, ev_a, ev_b);
        }

        const inv: f64 = 1.0 / @as(f64, @floatFromInt(iters));
        out.dma_us *= inv;
        out.gemm_us *= inv;
        out.scan_fwd_us *= inv;
        out.scan_bwd_us *= inv;
        out.norm_res_us *= inv;
        out.softmax_ce_us *= inv;
        out.embed_bwd_us *= inv;
        out.adamw_us *= inv;
        out.total_us = out.dma_us + out.gemm_us + out.scan_fwd_us + out.scan_bwd_us + out.norm_res_us + out.softmax_ce_us + out.embed_bwd_us + out.adamw_us;
        return out;
    }

    pub fn forkLiveStateToEvalBatchGpu(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        d_eval_h: cu.CUdeviceptr,
        B: u32,
    ) void {
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        std.debug.assert(B <= 64);
        var zero_cids: [64]i32 = @splat(0);
        const d_cids = eng.work_arena.alloc(@as(usize, B) * @sizeOf(i32));
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_cids, &zero_cids, @as(usize, B) * @sizeOf(i32), eng.stream), "upload zero_cids");

        const L = self.layout.L;
        const D = self.layout.D;
        const total_h: u32 = L * B * D;
        var p_cs = self.d_chan_states_f32;
        var p_ci = d_cids;
        var p_bh = d_eval_h;
        var p_l = L;
        var p_b = B;
        var p_d = D;
        var args = [_]*anyopaque{ @ptrCast(&p_cs), @ptrCast(&p_ci), @ptrCast(&p_bh), @ptrCast(&p_l), @ptrCast(&p_b), @ptrCast(&p_d) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.gather_chan_states, (total_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "forkLiveStateToEvalBatchGpu");
    }

    pub fn stepChannelsBatchGpu(
        self: *const GpuModelV6,
        eng: *GpuEngineV6,
        chan_ids: []const i32,
        seq_i16: []const i16,
        tgt_i32: []const i32,
        B: u32,
        C: u32,
        do_backward: bool,
        persist_states: bool,
        host_loss_nats_out: []f32,
    ) void {
        std.debug.assert(chan_ids.len == B);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const L = self.layout.L;
        const D = self.layout.D;
        const total_h: u32 = L * B * D;
        const d_cids = eng.work_arena.alloc(@as(usize, B) * @sizeOf(i32));
        const d_batch_h = eng.work_arena.alloc(@as(usize, total_h) * @sizeOf(f32));
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_cids, chan_ids.ptr, @as(usize, B) * @sizeOf(i32), eng.stream), "upload chan_ids");

        {
            var p_cs = self.d_chan_states_f32;
            var p_ci = d_cids;
            var p_bh = d_batch_h;
            var p_l = L;
            var p_b = B;
            var p_d = D;
            var args = [_]*anyopaque{ @ptrCast(&p_cs), @ptrCast(&p_ci), @ptrCast(&p_bh), @ptrCast(&p_l), @ptrCast(&p_b), @ptrCast(&p_d) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.gather_chan_states, (total_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gather_chan_states");
        }

        self.forwardBackwardBatchGpu(eng, seq_i16, tgt_i32, d_batch_h, B, C, do_backward, host_loss_nats_out, null);

        if (persist_states) {
            var p_bh = d_batch_h;
            var p_ci = d_cids;
            var p_cs = self.d_chan_states_f32;
            var p_l = L;
            var p_b = B;
            var p_d = D;
            var args = [_]*anyopaque{ @ptrCast(&p_bh), @ptrCast(&p_ci), @ptrCast(&p_cs), @ptrCast(&p_l), @ptrCast(&p_b), @ptrCast(&p_d) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.scatter_chan_states, (total_h + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "scatter_chan_states");
            eng.sync();
        }
    }

    pub fn stepAdamWGpu(
        self: *GpuModelV6,
        eng: *const GpuEngineV6,
        valid_tokens: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
    ) f32 {
        if (valid_tokens == 0) return 0.0;
        self.enqueueAdamWGpu(eng, valid_tokens, 0, 0, lr, beta1, beta2, eps, wd, max_grad_norm);
        var host_sn: [2]f32 = .{ 0.0, 0.0 };
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&host_sn, self.d_scale_and_norm_f32, 2 * @sizeOf(f32), eng.stream), "download grad_norm");
        eng.sync();
        return host_sn[1];
    }

    // =========================================================================
    // 4. Atomic Checkpoint Persistence (`.v6ckpt`)
    // =========================================================================

    const CkptHeader = extern struct {
        magic: [8]u8 = .{ 'R', 'T', 'R', 'A', 'N', 'C', 'K', 'P' },
        version: u32 = 1,
        D: u32,
        L: u32,
        n_channels: u32,
        opt_step: u64,
        n_total: u64,
    };

    pub fn saveCheckpoint(self: *const GpuModelV6, gpa: std.mem.Allocator, path_z: [*:0]const u8, eng: *const GpuEngineV6) !void {
        eng.sync();
        const n_tot = self.layout.n_total;
        const n_ch_elems = @as(usize, self.n_channels) * @as(usize, self.layout.L) * @as(usize, self.layout.D);

        const host_buf = try gpa.alloc(f32, @max(n_tot, n_ch_elems));
        defer gpa.free(host_buf);

        const fp = fopen(path_z, "wb") orelse return error.CkptOpenFailed;
        errdefer _ = fclose(fp);

        const hdr = CkptHeader{
            .D = self.layout.D,
            .L = self.layout.L,
            .n_channels = self.n_channels,
            .opt_step = self.opt_step,
            .n_total = n_tot,
        };
        if (fwrite(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptWriteFailed;

        const ptrs = [_]struct { d: cu.CUdeviceptr, len: usize }{
            .{ .d = self.d_W_f32, .len = n_tot },
            .{ .d = self.d_m_f32, .len = n_tot },
            .{ .d = self.d_v_f32, .len = self.v_len },
            .{ .d = self.d_chan_states_f32, .len = n_ch_elems },
        };
        for (ptrs) |item| {
            const bytes = item.len * @sizeOf(f32);
            cu.checkCu(cu.cuMemcpyDtoH_v2(host_buf.ptr, item.d, bytes), "ckpt DtoH");
            if (fwrite(@ptrCast(host_buf.ptr), 1, bytes, fp) != bytes) return error.CkptWriteFailed;
        }
        _ = fflush(fp);
        _ = fsync(fileno(fp));
        if (fclose(fp) != 0) return error.CkptCloseFailed;
    }

    pub fn loadCheckpoint(self: *GpuModelV6, gpa: std.mem.Allocator, path_z: [*:0]const u8, eng: *const GpuEngineV6) !void {
        const fp = fopen(path_z, "rb") orelse return error.CkptOpenFailed;
        defer _ = fclose(fp);

        var hdr: CkptHeader = undefined;
        if (fread(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptReadFailed;
        if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or hdr.version != 1) return error.BadCkptMagic;
        if (hdr.D != self.layout.D or hdr.L != self.layout.L or hdr.n_channels != self.n_channels or hdr.n_total != self.layout.n_total) {
            return error.CkptShapeMismatch;
        }

        const n_tot = self.layout.n_total;
        const n_ch_elems = @as(usize, self.n_channels) * @as(usize, self.layout.L) * @as(usize, self.layout.D);
        const host_buf = try gpa.alloc(f32, @max(n_tot, n_ch_elems));
        defer gpa.free(host_buf);

        const ptrs = [_]struct { d: cu.CUdeviceptr, len: usize }{
            .{ .d = self.d_W_f32, .len = n_tot },
            .{ .d = self.d_m_f32, .len = n_tot },
            .{ .d = self.d_v_f32, .len = self.v_len },
            .{ .d = self.d_chan_states_f32, .len = n_ch_elems },
        };
        for (ptrs) |item| {
            const bytes = item.len * @sizeOf(f32);
            if (fread(@ptrCast(host_buf.ptr), 1, bytes, fp) != bytes) return error.CkptReadFailed;
            cu.checkCu(cu.cuMemcpyHtoD_v2(item.d, host_buf.ptr, bytes), "ckpt HtoD");
        }
        self.opt_step = hdr.opt_step;
        cu.checkCu(cu.cuMemsetD32Async(self.d_scale_and_norm_f32, 0, 8, eng.stream), "zero scale_and_norm on load");
        self.zeroGrads(eng);
        self.refreshBf16Weights(eng);
        eng.sync();
    }
};
