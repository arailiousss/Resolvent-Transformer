//! Head-to-Head Zero-BPTT Eligibility Trace (RTRL) vs Exact BPTT Ablation (`src/rtrl_ablation_main.zig`, Pure CPU, 0 GPU).
//!
//! Compares 3 arms on the EXACT same matured checkpoint & fresh unseen chronological byte stream:
//!   Arm A: Exact Truncated BPTT (C = 128, persistent H across chunks)
//!   Arm B: Naive Zero-BPTT (C = 1 spatial-only backprop, no temporal traces, persistent H)
//!   Arm C: Zero-BPTT Forward Eligibility Traces (C = infinity!):
//!          - q1d: 100% EXACT diagonal quaternion RTRL (E_u, E_g, E_bg)
//!          - q2d: O(M*D) slot-diagonal eligibility trace Z_x for W_u + spatial grads for W_a/W_q/W_g

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");

const RMS_EPS: f32 = 1.0e-6;
const L2_EPS: f32 = 1.0e-6;

inline fn qMul(ar: f32, ax: f32, ay: f32, az: f32, br: f32, bx: f32, by: f32, bz: f32) [4]f32 {
    return .{
        ar * br - ax * bx - ay * by - az * bz,
        ar * bx + ax * br + ay * bz - az * by,
        ar * by - ax * bz + ay * br + az * bx,
        ar * bz + ax * by - ay * bx + az * br,
    };
}

inline fn qDot(a: [4]f32, b: [4]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline fn rmsNormFwd(x: []const f32, out: []f32) f32 {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + RMS_EPS);
    for (x, 0..) |v, i| out[i] = v * inv;
    return inv;
}

inline fn rmsNormBwd(x: []const f32, inv: f32, dy: []const f32, dx: []f32) void {
    var dot: f32 = 0.0;
    for (x, 0..) |v, i| dot += v * dy[i];
    const sc = (dot * inv * inv) / @as(f32, @floatFromInt(x.len));
    for (x, 0..) |v, i| dx[i] += inv * (dy[i] - v * sc);
}

fn stepResolventAdam(mod: *hxh.HxhModel, lr: f32, wd: f32) void {
    var sq: f64 = 0.0;
    for (mod.grad) |g| sq += @as(f64, g) * @as(f64, g);
    const gnorm = @sqrt(sq);
    const clip: f32 = if (gnorm > 1.0) @floatCast(1.0 / gnorm) else 1.0;
    for (0..mod.W.len) |i| {
        const g = mod.grad[i] * clip;
        const m_new = 0.9 * mod.m_opt[i] + 0.1 * g;
        const v_new = 0.999 * mod.v_opt[i] + 0.001 * g * g;
        mod.m_opt[i] = m_new;
        mod.v_opt[i] = v_new;
        const step = m_new / @sqrt(m_new * m_new + v_new + 1.0e-8);
        const w_dec: f32 = if (i < mod.n_decay) wd else 0.0;
        mod.W[i] = mod.W[i] * (1.0 - lr * w_dec) - lr * step;
    }
    @memset(mod.grad, 0.0);
}

/// Forward + spatial-only backward + optional exact q1d RTRL & O(M*D) q2d eligibility traces for ONE byte.
fn stepOnlineByte(
    mod: *hxh.HxhModel,
    h_st: []f32, // [L, M, D]
    e_u: []f32, // [n_1d, qd, D, 4] (exact q1d W_u trace)
    e_g: []f32, // [n_1d, 4, qd, D, 4] (exact q1d W_g trace)
    e_bg: []f32, // [n_1d, 4, qd, 4] (exact q1d b_g trace)
    z_x: []f32, // [n_2d, M, D] (O(M*D) q2d W_u slot input trace)
    z_ax: []f32, // [n_2d, M, D] (O(M*D) q2d W_a trigger input trace)
    z_ad: []f32, // [n_2d, M, D] (O(M*D) q2d W_a written delta trace)
    use_traces: bool,
    use_matryoshka: bool,
    tok: u8,
    tgt: u8,
    scale: f32,
    // scratch buffers
    X_in: []f32, // [L+1, D]
    X_n: []f32, // [L+1, D]
    inv_r: []f32, // [L+1]
    Y_l: []f32, // [L, D]
    U_l: []f32, // [L, D]
    H_prev_1d: []f32, // [L, D]
    mu_1d: []f32, // [L, D] (packed mr,mx,my,mz per k)
    gw_1d: []f32, // [L, D] (packed g,wx,wy,wz per k)
    A_2d: []f32, // [L, M]
    Q_2d: []f32, // [L, M]
    rs_2d: []f32, // [L, 2]
    gw_2d: []f32, // [L, 4]
    bt_2d: []f32, // [L, 4]
    k_2d: []f32, // [L, D]
    dlt_2d: []f32, // [L, D]
    dX: []f32, // [D]
    dXn: []f32, // [D]
    dY: []f32, // [D]
) f64 {
    const D = mod.D;
    const L = mod.L;
    const M = mod.M;
    const qd = D >> 2;

    // 1. Forward pass (1 byte) + update forward eligibility traces!
    @memcpy(X_in[0..D], mod.W[@as(usize, tok) * D ..][0..D]);
    for (0..L) |l| {
        const xl = X_in[l * D ..][0..D];
        const xnl = X_n[l * D ..][0..D];
        inv_r[l] = rmsNormFwd(xl, xnl);
        const W_in = mod.W[mod.offWIn(l)..];
        const W_out = mod.W[mod.offWOut(l)..];
        const b_g = mod.W[mod.offBG(l)..][0..D];
        const y = Y_l[l * D ..][0..D];
        const u = U_l[l * D ..][0..D];

        if ((l & 1) == 0) {
            const i1d = l >> 1;
            const h_l = h_st[l * M * D ..][0..D];
            @memcpy(H_prev_1d[l * D ..][0..D], h_l);
            for (0..D) |r| {
                var s: f32 = 0.0;
                const row = W_in[r * D ..][0..D];
                for (0..D) |j| s += row[j] * xnl[j];
                u[r] = s;
            }
            for (0..qd) |k| {
                var p: [4]f32 = undefined;
                for (0..4) |part| {
                    var s: f32 = b_g[part * qd + k];
                    const row = W_in[(D + part * qd + k) * D ..][0..D];
                    for (0..D) |j| s += row[j] * xnl[j];
                    p[part] = s;
                }
                gw_1d[l * D + 4 * k + 0] = p[0];
                gw_1d[l * D + 4 * k + 1] = p[1];
                gw_1d[l * D + 4 * k + 2] = p[2];
                gw_1d[l * D + 4 * k + 3] = p[3];
                const g = p[0];
                const wx = p[1];
                const wy = p[2];
                const wz = p[3];
                const pv = 1.0 + g * g;
                const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                const mr = 2.0 * pv * inv - 1.0;
                const mx = -2.0 * wx * inv;
                const my = -2.0 * wy * inv;
                const mz = -2.0 * wz * inv;
                mu_1d[l * D + 4 * k + 0] = mr;
                mu_1d[l * D + 4 * k + 1] = mx;
                mu_1d[l * D + 4 * k + 2] = my;
                mu_1d[l * D + 4 * k + 3] = mz;

                const hp = [4]f32{ h_l[4 * k], h_l[4 * k + 1], h_l[4 * k + 2], h_l[4 * k + 3] };
                const uk = [4]f32{ u[4 * k], u[4 * k + 1], u[4 * k + 2], u[4 * k + 3] };
                const mh = qMul(mr, mx, my, mz, hp[0], hp[1], hp[2], hp[3]);
                const omu = qMul(1.0 - mr, -mx, -my, -mz, uk[0], uk[1], uk[2], uk[3]);
                for (0..4) |c| {
                    h_l[4 * k + c] = mh[c] + omu[c];
                    y[4 * k + c] = h_l[4 * k + c];
                }

                if (use_traces) {
                    // Exact derivatives of mu w.r.t. (g, wx, wy, wz):
                    // den = pv^2 + |w|^2, inv = 1/den
                    // d(mu)/d(pv) = (2*inv - 4*pv^2*inv^2, 4*wx*pv*inv^2, 4*wy*pv*inv^2, 4*wz*pv*inv^2)
                    // d(mu)/d(g) = 2*g * d(mu)/d(pv)
                    const inv2 = inv * inv;
                    const dpv_r = 2.0 * inv - 4.0 * pv * pv * inv2;
                    const dpv_x = 4.0 * wx * pv * inv2;
                    const dpv_y = 4.0 * wy * pv * inv2;
                    const dpv_z = 4.0 * wz * pv * inv2;
                    const dmu_dp: [4][4]f32 = .{
                        .{ 2.0 * g * dpv_r, 2.0 * g * dpv_x, 2.0 * g * dpv_y, 2.0 * g * dpv_z },
                        .{ -4.0 * pv * wx * inv2, -2.0 * inv + 4.0 * wx * wx * inv2, 4.0 * wy * wx * inv2, 4.0 * wz * wx * inv2 },
                        .{ -4.0 * pv * wy * inv2, 4.0 * wx * wy * inv2, -2.0 * inv + 4.0 * wy * wy * inv2, 4.0 * wz * wy * inv2 },
                        .{ -4.0 * pv * wz * inv2, 4.0 * wx * wz * inv2, 4.0 * wy * wz * inv2, -2.0 * inv + 4.0 * wz * wz * inv2 },
                    };
                    const diff = [4]f32{ hp[0] - uk[0], hp[1] - uk[1], hp[2] - uk[2], hp[3] - uk[3] };
                    var kick_p: [4][4]f32 = undefined;
                    for (0..4) |part| {
                        kick_p[part] = qMul(dmu_dp[part][0], dmu_dp[part][1], dmu_dp[part][2], dmu_dp[part][3], diff[0], diff[1], diff[2], diff[3]);
                        // Update exact b_g trace: e_bg <- mu * e_bg + kick_p
                        const bgo = ((i1d * 4 + part) * qd + k) * 4;
                        const eb = qMul(mr, mx, my, mz, e_bg[bgo], e_bg[bgo + 1], e_bg[bgo + 2], e_bg[bgo + 3]);
                        for (0..4) |c| e_bg[bgo + c] = eb[c] + kick_p[part][c];
                    }
                    // Update exact W_u trace: e_u[k, j] <- mu * e_u[k, j] + (1 - mu) * xnl[j]
                    const eu_base = (i1d * qd + k) * D * 4;
                    for (0..D) |j| {
                        const xj = xnl[j];
                        const o = eu_base + j * 4;
                        const em = qMul(mr, mx, my, mz, e_u[o], e_u[o + 1], e_u[o + 2], e_u[o + 3]);
                        e_u[o + 0] = em[0] + (1.0 - mr) * xj;
                        e_u[o + 1] = em[1] - mx * xj;
                        e_u[o + 2] = em[2] - my * xj;
                        e_u[o + 3] = em[3] - mz * xj;
                    }
                    // Update exact W_g trace: e_g[part, k, j] <- mu * e_g[part, k, j] + kick_p[part] * xnl[j]
                    for (0..4) |part| {
                        const eg_base = ((i1d * 4 + part) * qd + k) * D * 4;
                        const kp = kick_p[part];
                        for (0..D) |j| {
                            const xj = xnl[j];
                            const o = eg_base + j * 4;
                            const em = qMul(mr, mx, my, mz, e_g[o], e_g[o + 1], e_g[o + 2], e_g[o + 3]);
                            e_g[o + 0] = em[0] + kp[0] * xj;
                            e_g[o + 1] = em[1] + kp[1] * xj;
                            e_g[o + 2] = em[2] + kp[2] * xj;
                            e_g[o + 3] = em[3] + kp[3] * xj;
                        }
                    }
                }
            }
        } else {
            const i2d = l >> 1;
            const H_l = h_st[l * M * D ..][0 .. M * D];
            const al = A_2d[l * M ..][0..M];
            const ql = Q_2d[l * M ..][0..M];
            for (0..D) |r| {
                var s: f32 = 0.0;
                const row = W_in[r * D ..][0..D];
                for (0..D) |j| s += row[j] * xnl[j];
                u[r] = s;
            }
            var asq: f32 = 0.0;
            var qsq: f32 = 0.0;
            for (0..M) |mi| {
                var sa: f32 = 0.0;
                var sq: f32 = 0.0;
                const ra = W_in[(D + mi) * D ..][0..D];
                const rq = W_in[(D + M + mi) * D ..][0..D];
                for (0..D) |j| {
                    sa += ra[j] * xnl[j];
                    sq += rq[j] * xnl[j];
                }
                al[mi] = sa;
                ql[mi] = sq;
                asq += sa * sa;
                qsq += sq * sq;
            }
            const ars = 1.0 / @sqrt(asq + L2_EPS);
            const qrs = 1.0 / @sqrt(qsq + L2_EPS);
            rs_2d[l * 2 + 0] = ars;
            rs_2d[l * 2 + 1] = qrs;
            for (0..M) |mi| {
                al[mi] *= ars;
                ql[mi] *= qrs;
            }
            var gw: [4]f32 = undefined;
            for (0..4) |qi| {
                var s: f32 = b_g[qi];
                const row = W_in[(D + 2 * M + qi) * D ..][0..D];
                for (0..D) |j| s += row[j] * xnl[j];
                gw[qi] = s;
                gw_2d[l * 4 + qi] = s;
            }
            const pv = 1.0 + gw[0] * gw[0];
            const inv = 1.0 / (pv * pv + gw[1] * gw[1] + gw[2] * gw[2] + gw[3] * gw[3]);
            const br = 2.0 - 2.0 * pv * inv;
            const bx = 2.0 * gw[1] * inv;
            const by = 2.0 * gw[2] * inv;
            const bz = 2.0 * gw[3] * inv;
            bt_2d[l * 4 + 0] = br;
            bt_2d[l * 4 + 1] = bx;
            bt_2d[l * 4 + 2] = by;
            bt_2d[l * 4 + 3] = bz;

            const kl = k_2d[l * D ..][0..D];
            const dlt = dlt_2d[l * D ..][0..D];
            @memset(kl, 0.0);
            for (0..M) |mi| {
                const am = al[mi];
                const row = H_l[mi * D ..][0..D];
                for (0..D) |j| kl[j] += am * row[j];
            }
            for (0..qd) |k| {
                const qv = qMul(br, bx, by, bz, u[4 * k] - kl[4 * k], u[4 * k + 1] - kl[4 * k + 1], u[4 * k + 2] - kl[4 * k + 2], u[4 * k + 3] - kl[4 * k + 3]);
                for (0..4) |c| dlt[4 * k + c] = qv[c];
            }
            @memset(y, 0.0);
            for (0..M) |mi| {
                const am = al[mi];
                const qm = ql[mi];
                const row = H_l[mi * D ..][0..D];
                for (0..D) |j| {
                    row[j] += am * dlt[j];
                    y[j] += qm * row[j];
                }
                if (use_traces) {
                    // O(M*D) slot-local eligibility traces:
                    //   W_u trace: Z_x[m, j] <- keep * Z_x[m, j] + am * xnl[j]
                    //   W_a trace: Z_ax[m, j] <- keep * Z_ax[m, j] + ars * xnl[j] * (1 - am*am)
                    //              Z_ad[m, k] <- keep * Z_ad[m, k] + dlt[k]
                    const keep = @max(@as(f32, 0.0), 1.0 - am * am * br);
                    const zrow = z_x[(i2d * M + mi) * D ..][0..D];
                    const zax = z_ax[(i2d * M + mi) * D ..][0..D];
                    const zad = z_ad[(i2d * M + mi) * D ..][0..D];
                    const a_tan = ars * (1.0 - am * am);
                    for (0..D) |j| {
                        zrow[j] = keep * zrow[j] + am * xnl[j];
                        zax[j] = keep * zax[j] + a_tan * xnl[j];
                        zad[j] = keep * zad[j] + dlt[j];
                    }
                }
            }
        }
        const x_next = X_in[(l + 1) * D ..][0..D];
        for (0..D) |r| {
            var s: f32 = xl[r];
            const row = W_out[r * D ..][0..D];
            for (0..D) |j| s += row[j] * y[j];
            x_next[r] = s;
        }
    }

    // Output logits & CE loss
    const x_fin = X_in[L * D ..][0..D];
    const xn_fin = X_n[L * D ..][0..D];
    inv_r[L] = rmsNormFwd(x_fin, xn_fin);
    var logits: [256]f32 = undefined;
    var max_l: f32 = -1.0e30;
    for (0..256) |v| {
        var s: f32 = 0.0;
        const row = mod.W[v * D ..][0..D];
        for (0..D) |j| s += row[j] * xn_fin[j];
        logits[v] = s;
        if (s > max_l) max_l = s;
    }
    var sum_e: f32 = 0.0;
    var probs: [256]f32 = undefined;
    for (0..256) |v| {
        probs[v] = @exp(logits[v] - max_l);
        sum_e += probs[v];
    }
    const inv_se = 1.0 / sum_e;
    const loss = -@log(@max(probs[tgt] * inv_se, 1.0e-30));

    // 2. Spatial-only backward pass (L-1 -> 0, ZERO BPTT!)
    @memset(dXn, 0.0);
    for (0..256) |v| {
        const dl = (probs[v] * inv_se - (if (v == tgt) @as(f32, 1.0) else 0.0)) * scale;
        const g_row = mod.grad[v * D ..][0..D];
        const w_row = mod.W[v * D ..][0..D];
        for (0..D) |j| {
            g_row[j] += dl * xn_fin[j];
            dXn[j] += dl * w_row[j];
        }
    }
    @memset(dX, 0.0);
    rmsNormBwd(x_fin, inv_r[L], dXn, dX);

    var l_rev: usize = L;
    while (l_rev > 0) {
        l_rev -= 1;
        const l = l_rev;
        const xl = X_in[l * D ..][0..D];
        const xnl = X_n[l * D ..][0..D];
        const y = Y_l[l * D ..][0..D];
        const u = U_l[l * D ..][0..D];
        const W_in = mod.W[mod.offWIn(l)..];
        const gW_in = mod.grad[mod.offWIn(l)..];
        const W_out = mod.W[mod.offWOut(l)..];
        const gW_out = mod.grad[mod.offWOut(l)..];
        const gb_g = mod.grad[mod.offBG(l)..][0..D];

        // Optional Matryoshka local next-byte loss on x_{l+1} (tied E_in, zero extra params!)
        if (use_matryoshka and l + 1 < L) {
            const x_post = X_in[(l + 1) * D ..][0..D];
            var xn_aux: [256]f32 = undefined;
            const inv_aux = rmsNormFwd(x_post, xn_aux[0..D]);
            var log_aux: [256]f32 = undefined;
            var ml_aux: f32 = -1.0e30;
            for (0..256) |v| {
                var s: f32 = 0.0;
                const row = mod.W[v * D ..][0..D];
                for (0..D) |j| s += row[j] * xn_aux[j];
                log_aux[v] = s;
                if (s > ml_aux) ml_aux = s;
            }
            var se_aux: f32 = 0.0;
            var pr_aux: [256]f32 = undefined;
            for (0..256) |v| {
                pr_aux[v] = @exp(log_aux[v] - ml_aux);
                se_aux += pr_aux[v];
            }
            const inv_sa = 1.0 / se_aux;
            const aux_w: f32 = scale / @as(f32, @floatFromInt(L));
            var dxn_aux: [256]f32 = @splat(0.0);
            for (0..256) |v| {
                const dl = (pr_aux[v] * inv_sa - (if (v == tgt) @as(f32, 1.0) else 0.0)) * aux_w;
                const w_row = mod.W[v * D ..][0..D];
                const g_row = mod.grad[v * D ..][0..D];
                for (0..D) |j| {
                    g_row[j] += dl * xn_aux[j];
                    dxn_aux[j] += dl * w_row[j];
                }
            }
            rmsNormBwd(x_post, inv_aux, dxn_aux[0..D], dX);
        }

        // dW_out += dX @ y^T; dY = W_out^T @ dX
        @memset(dY, 0.0);
        for (0..D) |r| {
            const dxr = dX[r];
            const gro = gW_out[r * D ..][0..D];
            const wo = W_out[r * D ..][0..D];
            for (0..D) |j| {
                gro[j] += dxr * y[j];
                dY[j] += dxr * wo[j];
            }
        }

        @memset(dXn, 0.0);
        if ((l & 1) == 0) {
            const i1d = l >> 1;
            if (use_traces) {
                // EXACT C=infinity RTRL gradients for W_u, W_g, b_g!
                for (0..qd) |k| {
                    const dyk = [4]f32{ dY[4 * k], dY[4 * k + 1], dY[4 * k + 2], dY[4 * k + 3] };
                    // EXACT Resolvent DC-gain straight-through for lower layers:
                    // sum_{k>=0} mu^k (1 - mu) = (I - mu)^{-1} (I - mu) = I (identity!)
                    // Avoids starving L0..L(l-1) by (1 - |mu|) ~ 0.02 on long-memory rotors!
                    for (0..4) |c| {
                        const row = W_in[(4 * k + c) * D ..][0..D];
                        for (0..D) |j| dXn[j] += dyk[c] * row[j];
                    }
                    // Exact C=inf W_u grad via E_u
                    const eu_base = (i1d * qd + k) * D * 4;
                    for (0..D) |j| {
                        const o = eu_base + j * 4;
                        // e_u[o..o+4] is quaternion (1-mu)*x_j accumulated -> d(h)/d(W_u[4k+c, j]) = e_u * e_c
                        // For c=0: dot(dyk, e_u); c=1: dot(dyk, e_u*i); c=2: dot(dyk, e_u*j); c=3: dot(dyk, e_u*k)
                        const er = e_u[o + 0];
                        const ex = e_u[o + 1];
                        const ey = e_u[o + 2];
                        const ez = e_u[o + 3];
                        gW_in[(4 * k + 0) * D + j] += dyk[0] * er + dyk[1] * ex + dyk[2] * ey + dyk[3] * ez;
                        gW_in[(4 * k + 1) * D + j] += -dyk[0] * ex + dyk[1] * er + dyk[2] * ez - dyk[3] * ey;
                        gW_in[(4 * k + 2) * D + j] += -dyk[0] * ey - dyk[1] * ez + dyk[2] * er + dyk[3] * ex;
                        gW_in[(4 * k + 3) * D + j] += -dyk[0] * ez + dyk[1] * ey - dyk[2] * ex + dyk[3] * er;
                    }
                    // Exact C=inf W_g & b_g grad via E_g & E_bg
                    for (0..4) |part| {
                        const bgo = ((i1d * 4 + part) * qd + k) * 4;
                        gb_g[part * qd + k] += dyk[0] * e_bg[bgo] + dyk[1] * e_bg[bgo + 1] + dyk[2] * e_bg[bgo + 2] + dyk[3] * e_bg[bgo + 3];
                        const eg_base = ((i1d * 4 + part) * qd + k) * D * 4;
                        const gw_row = gW_in[(D + part * qd + k) * D ..][0..D];
                        for (0..D) |j| {
                            const o = eg_base + j * 4;
                            gw_row[j] += dyk[0] * e_g[o] + dyk[1] * e_g[o + 1] + dyk[2] * e_g[o + 2] + dyk[3] * e_g[o + 3];
                        }
                    }
                }
            } else {
                // Naive C=1 spatial-only backprop (no temporal trace!)
                const hp_l = H_prev_1d[l * D ..][0..D];
                for (0..qd) |k| {
                    const dyk = [4]f32{ dY[4 * k], dY[4 * k + 1], dY[4 * k + 2], dY[4 * k + 3] };
                    const mr = mu_1d[l * D + 4 * k + 0];
                    const mx = mu_1d[l * D + 4 * k + 1];
                    const my = mu_1d[l * D + 4 * k + 2];
                    const mz = mu_1d[l * D + 4 * k + 3];
                    const du = qMul(1.0 - mr, mx, my, mz, dyk[0], dyk[1], dyk[2], dyk[3]);
                    for (0..4) |c| {
                        const gro = gW_in[(4 * k + c) * D ..][0..D];
                        const wo = W_in[(4 * k + c) * D ..][0..D];
                        for (0..D) |j| {
                            gro[j] += du[c] * xnl[j];
                            dXn[j] += du[c] * wo[j];
                        }
                    }
                    const g = gw_1d[l * D + 4 * k + 0];
                    const wx = gw_1d[l * D + 4 * k + 1];
                    const wy = gw_1d[l * D + 4 * k + 2];
                    const wz = gw_1d[l * D + 4 * k + 3];
                    const pv = 1.0 + g * g;
                    const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                    const inv2 = inv * inv;
                    const diff = [4]f32{ hp_l[4 * k] - u[4 * k], hp_l[4 * k + 1] - u[4 * k + 1], hp_l[4 * k + 2] - u[4 * k + 2], hp_l[4 * k + 3] - u[4 * k + 3] };
                    const dmu = qMul(dyk[0], dyk[1], dyk[2], dyk[3], diff[0], -diff[1], -diff[2], -diff[3]);
                    const dpv = (2.0 * inv - 4.0 * pv * pv * inv2) * dmu[0] + 4.0 * pv * inv2 * (wx * dmu[1] + wy * dmu[2] + wz * dmu[3]);
                    const dg_v: [4]f32 = .{
                        2.0 * g * dpv,
                        (-4.0 * pv * wx * inv2) * dmu[0] + (-2.0 * inv + 4.0 * wx * wx * inv2) * dmu[1] + (4.0 * wy * wx * inv2) * dmu[2] + (4.0 * wz * wx * inv2) * dmu[3],
                        (-4.0 * pv * wy * inv2) * dmu[0] + (4.0 * wx * wy * inv2) * dmu[1] + (-2.0 * inv + 4.0 * wy * wy * inv2) * dmu[2] + (4.0 * wz * wy * inv2) * dmu[3],
                        (-4.0 * pv * wz * inv2) * dmu[0] + (4.0 * wx * wz * inv2) * dmu[1] + (4.0 * wy * wz * inv2) * dmu[2] + (-2.0 * inv + 4.0 * wz * wz * inv2) * dmu[3],
                    };
                    for (0..4) |part| {
                        gb_g[part * qd + k] += dg_v[part];
                        const gro = gW_in[(D + part * qd + k) * D ..][0..D];
                        const wo = W_in[(D + part * qd + k) * D ..][0..D];
                        for (0..D) |j| {
                            gro[j] += dg_v[part] * xnl[j];
                            dXn[j] += dg_v[part] * wo[j];
                        }
                    }
                }
            }
        } else {
            // 2D associative layer: spatial dQ, dA, dbeta + (if use_traces) O(M*D) Z_x trace for W_u!
            const i2d = l >> 1;
            const H_l = h_st[l * M * D ..][0 .. M * D];
            const al = A_2d[l * M ..][0..M];
            const ql = Q_2d[l * M ..][0..M];
            const br = bt_2d[l * 4 + 0];
            const bx = bt_2d[l * 4 + 1];
            const by = bt_2d[l * 4 + 2];
            const bz = bt_2d[l * 4 + 3];
            const kl = k_2d[l * D ..][0..D];
            const dlt = dlt_2d[l * D ..][0..D];

            var dd_s: f32 = 0.0;
            for (0..M) |mi| dd_s += al[mi] * ql[mi];

            // dQ, dA spatial grads
            var dq_raw: [64]f32 = @splat(0.0);
            var da_raw: [64]f32 = @splat(0.0);
            var dot_q: f32 = 0.0;
            var dot_a: f32 = 0.0;
            for (0..M) |mi| {
                const row = H_l[mi * D ..][0..D];
                var s_q: f32 = 0.0;
                var s_a: f32 = 0.0;
                for (0..D) |j| {
                    s_q += dY[j] * row[j];
                    s_a += (ql[mi] * dY[j]) * dlt[j];
                }
                dq_raw[mi] = s_q;
                da_raw[mi] = s_a;
                dot_q += s_q * ql[mi];
                dot_a += s_a * al[mi];
            }
            const ars = rs_2d[l * 2 + 0];
            const qrs = rs_2d[l * 2 + 1];
            for (0..M) |mi| {
                const gq = qrs * (dq_raw[mi] - ql[mi] * dot_q);
                const ga = ars * (da_raw[mi] - al[mi] * dot_a);
                const gro_q = gW_in[(D + M + mi) * D ..][0..D];
                const wo_q = W_in[(D + M + mi) * D ..][0..D];
                const gro_a = gW_in[(D + mi) * D ..][0..D];
                const wo_a = W_in[(D + mi) * D ..][0..D];
                for (0..D) |j| {
                    gro_q[j] += gq * xnl[j];
                    dXn[j] += gq * wo_q[j];
                    dXn[j] += ga * wo_a[j];
                }
                if (use_traces) {
                    // Temporal W_a eligibility credit: s_a = dot(q_m * dY, Z_ad[m]) -> gW_a[m] += s_a * Z_ax[m]
                    const zad = z_ad[(i2d * M + mi) * D ..][0..D];
                    const zax = z_ax[(i2d * M + mi) * D ..][0..D];
                    var sa_tr: f32 = 0.0;
                    for (0..D) |j| sa_tr += (ql[mi] * dY[j]) * zad[j];
                    for (0..D) |j| gro_a[j] += sa_tr * zax[j];
                } else {
                    for (0..D) |j| gro_a[j] += ga * xnl[j];
                }
            }

            // W_u grad: either O(M*D) slot-local trace Z_x (C=inf!) or instantaneous C=1
            for (0..qd) |k| {
                const dyk = [4]f32{ dY[4 * k], dY[4 * k + 1], dY[4 * k + 2], dY[4 * k + 3] };
                const bt_dy = qMul(br, -bx, -by, -bz, dyk[0], dyk[1], dyk[2], dyk[3]);
                for (0..4) |c| {
                    const wo = W_in[(4 * k + c) * D ..][0..D];
                    const du_c = dd_s * bt_dy[c];
                    for (0..D) |j| dXn[j] += du_c * wo[j];
                    const gro = gW_in[(4 * k + c) * D ..][0..D];
                    if (use_traces) {
                        for (0..M) |mi| {
                            const w_m = ql[mi] * bt_dy[c];
                            const zrow = z_x[(i2d * M + mi) * D ..][0..D];
                            for (0..D) |j| gro[j] += w_m * zrow[j];
                        }
                    } else {
                        for (0..D) |j| gro[j] += du_c * xnl[j];
                    }
                }
            }
            _ = kl;
        }
        rmsNormBwd(xl, inv_r[l], dXn, dX);
    }
    // Embed grad for tok
    const ge = mod.grad[@as(usize, tok) * D ..][0..D];
    for (0..D) |j| ge[j] += dX[j];
    return loss;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_path: []const u8 = "eval_data/apex32_leaf/leaf_00.v6ckpt";
    var data_path: []const u8 = "/linuxstorage/arailious/projects/neumann-love-resolvent/chronicle_corpus/unix_bsd_code.bin";
    var n_steps: usize = 400; // 400 chunks x 128 B = 51.2 KB unseen stream

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--data")) {
            data_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            n_steps = try std.fmt.parseInt(usize, args_it.next() orelse "400", 10);
        }
    }

    // Load fresh unseen chronological slice at 24 MB offset
    const C: usize = 128;
    const tr_len = n_steps * C + 16;
    const va_len: usize = 4096;
    const raw = try gpa.alloc(u8, tr_len + va_len + 16);
    defer gpa.free(raw);
    {
        const f = try std.Io.Dir.cwd().openFile(io, data_path, .{});
        defer f.close(io);
        var rb: [65536]u8 = undefined;
        var rdr = f.reader(io, &rb);
        try rdr.seekTo(24 * 1024 * 1024);
        try rdr.interface.readSliceAll(raw);
    }
    const tr = raw[0..tr_len];
    const va = raw[tr_len .. tr_len + va_len];

    std.debug.print("========================================================================\n", .{});
    std.debug.print("ZERO-BPTT ELIGIBILITY TRACES (RTRL) vs EXACT BPTT SHOWDOWN (Pure CPU)\n", .{});
    std.debug.print("Ckpt: {s} | Data: {s} @ 24MB | {d} chunks x {d}B\n", .{ ckpt_path, data_path, n_steps, C });
    std.debug.print("========================================================================\n", .{});

    const arms = [_][]const u8{
        "Arm 1: Exact BPTT (C=128)",
        "Arm 2: Micro-BPTT (C=32)",
        "Arm 3: C=32 + q1d UORO",
        "Arm 4: C=32 + q1d+q2d UORO",
    };
    for (arms, 0..) |arm_name, arm_idx| {
        var mod = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_path, true);
        defer mod.deinit(gpa);
        const D = mod.D;
        const L = mod.L;
        const M = mod.M;
        const qd = D >> 2;
        const n_1d = (L + 1) / 2;
        const n_2d = L / 2;
        const lr: f32 = 1.0 / (4.0 * @as(f32, @floatFromInt(D)));
        const wd: f32 = 0.01;

        const v0 = try dev.evalValBpb(&mod, gpa, va);
        const h_st = try gpa.alloc(f32, L * M * D);
        defer gpa.free(h_st);
        @memset(h_st, 0.0);

        const e_u = try gpa.alloc(f32, n_1d * qd * D * 4);
        defer gpa.free(e_u);
        const e_g = try gpa.alloc(f32, n_1d * 4 * qd * D * 4);
        defer gpa.free(e_g);
        const e_bg = try gpa.alloc(f32, n_1d * 4 * qd * 4);
        defer gpa.free(e_bg);
        const z_x = try gpa.alloc(f32, @max(n_2d, 1) * M * D);
        defer gpa.free(z_x);
        const z_ax = try gpa.alloc(f32, @max(n_2d, 1) * M * D);
        defer gpa.free(z_ax);
        const z_ad = try gpa.alloc(f32, @max(n_2d, 1) * M * D);
        defer gpa.free(z_ad);
        @memset(e_u, 0.0);
        @memset(e_g, 0.0);
        @memset(e_bg, 0.0);
        @memset(z_x, 0.0);
        @memset(z_ax, 0.0);
        @memset(z_ad, 0.0);

        const X_in = try gpa.alloc(f32, (L + 1) * D);
        defer gpa.free(X_in);
        const X_n = try gpa.alloc(f32, (L + 1) * D);
        defer gpa.free(X_n);
        const inv_r = try gpa.alloc(f32, L + 1);
        defer gpa.free(inv_r);
        const Y_l = try gpa.alloc(f32, L * D);
        defer gpa.free(Y_l);
        const U_l = try gpa.alloc(f32, L * D);
        defer gpa.free(U_l);
        const H_prev_1d = try gpa.alloc(f32, L * D);
        defer gpa.free(H_prev_1d);
        const mu_1d = try gpa.alloc(f32, L * D);
        defer gpa.free(mu_1d);
        const gw_1d = try gpa.alloc(f32, L * D);
        defer gpa.free(gw_1d);
        const A_2d = try gpa.alloc(f32, L * M);
        defer gpa.free(A_2d);
        const Q_2d = try gpa.alloc(f32, L * M);
        defer gpa.free(Q_2d);
        const rs_2d = try gpa.alloc(f32, L * 2);
        defer gpa.free(rs_2d);
        const gw_2d = try gpa.alloc(f32, L * 4);
        defer gpa.free(gw_2d);
        const bt_2d = try gpa.alloc(f32, L * 4);
        defer gpa.free(bt_2d);
        const k_2d = try gpa.alloc(f32, L * D);
        defer gpa.free(k_2d);
        const dlt_2d = try gpa.alloc(f32, L * D);
        defer gpa.free(dlt_2d);
        const dX = try gpa.alloc(f32, D);
        defer gpa.free(dX);
        const dXn = try gpa.alloc(f32, D);
        defer gpa.free(dXn);
        const dY = try gpa.alloc(f32, D);
        defer gpa.free(dY);

        var train_nll: f64 = 0.0;
        const a_uoro = try gpa.alloc(f32, L * D);
        defer gpa.free(a_uoro);
        const b_uoro = try gpa.alloc(f32, L * D);
        defer gpa.free(b_uoro);
        const a2_uoro = try gpa.alloc(f32, L * M * D);
        defer gpa.free(a2_uoro);
        const b2_uoro = try gpa.alloc(f32, L * D);
        defer gpa.free(b2_uoro);
        @memset(a_uoro, 0.0);
        @memset(b_uoro, 0.0);
        @memset(a2_uoro, 0.0);
        @memset(b2_uoro, 0.0);
        const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;
        mod.persist_h_after_bwd = true;
        @memset(mod.h_init, 0.0);
        if (arm_idx >= 2) {
            mod.uoro_a = a_uoro;
            mod.uoro_b = b_uoro;
        }
        if (arm_idx == 3) {
            mod.uoro_a2d = a2_uoro;
            mod.uoro_b2d = b2_uoro;
        }

        for (0..n_steps) |st| {
            const off = st * C;
            @memset(mod.grad, 0.0);
            if (arm_idx == 0) {
                const res = try mod.accumulateBackward(gpa, tr[off .. off + C + 1], 1, null, 0.0, 0.2, 1.0, true);
                train_nll += res * @as(f64, @floatFromInt(C));
            } else {
                const sub_c: usize = 32;
                for (0..4) |sc| {
                    const soff = off + sc * sub_c;
                    const res = try mod.accumulateBackward(gpa, tr[soff .. soff + sub_c + 1], 1, null, 0.0, 0.2, 0.25, true);
                    train_nll += res * @as(f64, @floatFromInt(sub_c));
                }
            }
            stepResolventAdam(&mod, lr, wd);
        }
        const dt_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
        const kb_s = (@as(f64, @floatFromInt(n_steps * C)) / 1024.0) / @max(dt_s, 1.0e-6);
        const v1 = try dev.evalValBpb(&mod, gpa, va);
        const tr_bpb = train_nll / (@as(f64, @floatFromInt(n_steps * C)) * std.math.ln2);
        std.debug.print("  {s:30} | VAL={d:.4} (d={d:.4}) | online={d:.4} | {d:5.2}s ({d:5.1} KB/s)\n", .{
            arm_name, v1, v1 - v0, tr_bpb, dt_s, kb_s,
        });
    }
}
