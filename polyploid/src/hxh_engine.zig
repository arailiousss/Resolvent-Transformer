//! Pure-Zig `H x H` Resolvent Transformer Rollout + Exact Analytical BPTT Engine (`src/hxh_engine.zig`).
//!
//! Zero Python, zero external dependencies, 100% compatible with `RTRANCKP` v2 `.v6ckpt`.
//! Even layers: `1D` `SU(2)` Cayley recurrence.
//! Odd layers:  `2D` Unitary Quaternion Householder (`M` orthogonal slots, `P = D + 2*M + 16`).

const std = @import("std");
const ckpt = @import("ckpt.zig");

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

/// Derivative of `c = qMul(a, b)` w.r.t. `a` and `b` given `dc`:
/// `da = qMul(dc, conj(b))`, `db = qMul(conj(a), dc)`.
inline fn qMulBwd(
    ar: f32,
    ax: f32,
    ay: f32,
    az: f32,
    br: f32,
    bx: f32,
    by: f32,
    bz: f32,
    dcr: f32,
    dcx: f32,
    dcy: f32,
    dcz: f32,
) struct { da: [4]f32, db: [4]f32 } {
    return .{
        .da = qMul(dcr, dcx, dcy, dcz, br, -bx, -by, -bz),
        .db = qMul(ar, -ax, -ay, -az, dcr, dcx, dcy, dcz),
    };
}

inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0.0;
    var i: usize = 0;
    if (a.len >= 8) {
        var v_acc: @Vector(8, f32) = @splat(0.0);
        while (i + 8 <= a.len) : (i += 8) {
            const va: @Vector(8, f32) = a[i..][0..8].*;
            const vb: @Vector(8, f32) = b[i..][0..8].*;
            v_acc = @mulAdd(@Vector(8, f32), va, vb, v_acc);
        }
        acc = @reduce(.Add, v_acc);
    }
    while (i < a.len) : (i += 1) acc = @mulAdd(f32, a[i], b[i], acc);
    return acc;
}

inline fn rmsNormFwd(src: []const f32, dst: []f32) f32 {
    var sq: f32 = 0.0;
    for (src) |v| sq = @mulAdd(f32, v, v, sq);
    const inv_d = 1.0 / @as(f32, @floatFromInt(src.len));
    const rstd = 1.0 / @sqrt(sq * inv_d + RMS_EPS);
    for (src, dst) |v, *o| o.* = v * rstd;
    return rstd;
}

inline fn rmsNormBwdAdd(x: []const f32, rstd: f32, d_xn: []const f32, d_x: []f32) void {
    const inv_d = 1.0 / @as(f32, @floatFromInt(x.len));
    var dot: f32 = 0.0;
    for (x, d_xn) |xv, g| dot = @mulAdd(f32, xv, g, dot);
    const coeff = dot * rstd * rstd * inv_d;
    for (x, d_xn, d_x) |xv, g, *dx| {
        dx.* += rstd * (g - xv * coeff);
    }
}

pub const HxhModel = struct {
    D: usize,
    L: usize,
    M: usize,
    P: usize,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
    n_total: usize,
    opt_step: u64 = 0,
    adam_step: u64 = 0,
    persist_h_after_bwd: bool = false,
    out_dh1d_start: ?[]f32 = null,
    uoro_a: ?[]f32 = null, // [L, D] rank-1 Unitary-UORO trace (even q1d layers)
    uoro_b: ?[]f32 = null, // [L, D]
    uoro_a2d: ?[]f32 = null, // [L, M, D] rank-1 Unitary-UORO trace (odd q2d layers)
    uoro_b2d: ?[]f32 = null, // [L, D]
    uoro_rng: u64 = 0x9e3779b97f4a7c15,

    W: []f32,
    grad: []f32,
    m_opt: []f32,
    v_opt: []f32,
    h_init: []f32, // [L * M * D]

    pub fn computeLayout(D: usize, L: usize, M: usize, tight_2d: bool) struct {
        P: usize,
        base_W_in: usize,
        base_W_out: usize,
        n_decay: usize,
        n_total: usize,
    } {
        const len_E = 256 * D;
        const p_pad: usize = @max(2 * D, ((D + 2 * M + 8 + D - 1) / D) * D);
        const p_tight: usize = D + ((2 * M + 4 + 15) / 16) * 16;
        const P = if (tight_2d) p_tight else p_pad;
        var sum_win: usize = 0;
        for (0..L) |l| {
            sum_win += (if ((l & 1) == 0) 2 * D else P) * D;
        }
        const base_W_in = len_E;
        const base_W_out = base_W_in + sum_win;
        const n_decay = base_W_out + L * D * D;
        const n_total = n_decay + L * D;
        return .{ .P = P, .base_W_in = base_W_in, .base_W_out = base_W_out, .n_decay = n_decay, .n_total = n_total };
    }

    pub inline fn offWIn(self: *const HxhModel, l: usize) usize {
        var off = self.base_W_in;
        for (0..l) |i| off += (if ((i & 1) == 0) 2 * self.D else self.P) * self.D;
        return off;
    }
    pub inline fn offWOut(self: *const HxhModel, l: usize) usize {
        return self.base_W_out + l * self.D * self.D;
    }
    pub inline fn offBG(self: *const HxhModel, l: usize) usize {
        return self.n_decay + l * self.D;
    }

    pub fn initRandom(gpa: std.mem.Allocator, D: usize, L: usize, M: usize, seed: u64) !HxhModel {
        const lay = computeLayout(D, L, M, true);
        const W = try gpa.alloc(f32, lay.n_total);
        const grad = try gpa.alloc(f32, lay.n_total);
        const m_opt = try gpa.alloc(f32, lay.n_total);
        const v_opt = try gpa.alloc(f32, lay.n_total);
        const h_init = try gpa.alloc(f32, L * M * D);
        @memset(W, 0.0);
        @memset(grad, 0.0);
        @memset(m_opt, 0.0);
        @memset(v_opt, 0.0);
        @memset(h_init, 0.0);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const std_u = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
        const std_out = 1.0 / @sqrt(2.0 * @as(f64, @floatFromInt(L * D)));

        for (W[0 .. 256 * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
        var self = HxhModel{
            .D = D,
            .L = L,
            .M = M,
            .P = lay.P,
            .base_W_in = lay.base_W_in,
            .base_W_out = lay.base_W_out,
            .n_decay = lay.n_decay,
            .n_total = lay.n_total,
            .W = W,
            .grad = grad,
            .m_opt = m_opt,
            .v_opt = v_opt,
            .h_init = h_init,
        };
        for (0..L) |l| {
            const rows: usize = if ((l & 1) == 0) 2 * D else self.P;
            const active_rows: usize = if ((l & 1) == 0) 2 * D else (D + 2 * M + 4);
            const win = self.W[self.offWIn(l) .. self.offWIn(l) + rows * D];
            for (win[0 .. active_rows * D]) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_u);
            const wout = self.W[self.offWOut(l) .. self.offWOut(l) + D * D];
            for (wout) |*v| v.* = @floatCast(rng.floatNorm(f64) * std_out);
            const bg = self.W[self.offBG(l) .. self.offBG(l) + D];
            if ((l & 1) == 0) {
                for (0..D) |i| bg[i] = 0.25;
            } else {
                bg[0] = 0.5;
            }
        }
        return self;
    }

    pub fn loadCkpt(gpa: std.mem.Allocator, io: std.Io, path: []const u8, zero_h: bool) !HxhModel {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        var hdr: ckpt.Header = undefined;
        var r = file.reader(io, &.{});
        try r.interface.readSliceAll(std.mem.asBytes(&hdr));
        if (!std.mem.eql(u8, &hdr.magic, ckpt.MAGIC) or hdr.version != ckpt.VERSION) return error.BadCheckpointMagic;

        const D: usize = hdr.D;
        const L: usize = hdr.L;
        const M: usize = hdr.M;
        const lay_tight = computeLayout(D, L, M, true);
        const lay_pad = computeLayout(D, L, M, false);
        const tight = (hdr.n_total == lay_tight.n_total);
        const lay = if (tight) lay_tight else lay_pad;
        if (hdr.n_total != lay.n_total) return error.CkptShapeMismatch;

        const W = try gpa.alloc(f32, lay.n_total);
        errdefer gpa.free(W);
        try r.interface.readSliceAll(std.mem.sliceAsBytes(W));

        const grad = try gpa.alloc(f32, lay.n_total);
        const m_opt = try gpa.alloc(f32, lay.n_total);
        const v_opt = try gpa.alloc(f32, lay.n_total);
        const h_init = try gpa.alloc(f32, L * M * D);
        @memset(grad, 0.0);
        @memset(m_opt, 0.0);
        @memset(v_opt, 0.0);
        @memset(h_init, 0.0);

        if (!zero_h) {
            const st_len = L * M * D;
            const fsize = (try file.stat(io)).size;
            const st_bytes: u64 = @intCast(st_len * @sizeOf(f32));
            if (fsize >= @sizeOf(ckpt.Header) + st_bytes) {
                try r.seekTo(fsize - st_bytes);
                try r.interface.readSliceAll(std.mem.sliceAsBytes(h_init));
            }
        }

        return .{
            .D = D,
            .L = L,
            .M = M,
            .P = lay.P,
            .base_W_in = lay.base_W_in,
            .base_W_out = lay.base_W_out,
            .n_decay = lay.n_decay,
            .n_total = lay.n_total,
            .opt_step = hdr.opt_step,
            .W = W,
            .grad = grad,
            .m_opt = m_opt,
            .v_opt = v_opt,
            .h_init = h_init,
        };
    }

    pub fn saveCkpt(self: *const HxhModel, io: std.Io, path: []const u8) !void {
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var w = file.writer(io, &buf);
        const hdr = ckpt.Header{
            .magic = ckpt.MAGIC.*,
            .version = ckpt.VERSION,
            .D = @intCast(self.D),
            .L = @intCast(self.L),
            .M = @intCast(self.M),
            .opt_step = self.opt_step,
            .n_total = self.n_total,
        };
        try w.interface.writeAll(std.mem.asBytes(&hdr));
        try w.interface.writeAll(std.mem.sliceAsBytes(self.W));
        try w.interface.writeAll(std.mem.sliceAsBytes(self.m_opt));
        try w.interface.writeAll(std.mem.sliceAsBytes(self.v_opt));
        try w.interface.writeAll(std.mem.sliceAsBytes(self.h_init));
        try w.interface.flush();
    }

    pub fn deinit(self: *HxhModel, gpa: std.mem.Allocator) void {
        gpa.free(self.W);
        gpa.free(self.grad);
        gpa.free(self.m_opt);
        gpa.free(self.v_opt);
        gpa.free(self.h_init);
    }

    /// Single-byte forward step on caller-owned `h_state[L * M * D]`, emitting `logits[256]`.
    pub fn stepByte(self: *const HxhModel, gpa: std.mem.Allocator, h_state: []f32, byte: u8, logits_out: *[256]f32) !void {
        const D = self.D;
        const M = self.M;
        const x = try gpa.alloc(f32, D);
        defer gpa.free(x);
        const x_n = try gpa.alloc(f32, D);
        defer gpa.free(x_n);
        const ug = try gpa.alloc(f32, @max(2 * D, self.P));
        defer gpa.free(ug);
        const y = try gpa.alloc(f32, D);
        defer gpa.free(y);
        const a_buf = try gpa.alloc(f32, M);
        defer gpa.free(a_buf);
        const q_buf = try gpa.alloc(f32, M);
        defer gpa.free(q_buf);
        const kv = try gpa.alloc(f32, D);
        defer gpa.free(kv);
        const dlt = try gpa.alloc(f32, D);
        defer gpa.free(dlt);

        @memcpy(x, self.W[@as(usize, byte) * D ..][0..D]);
        for (0..self.L) |l| {
            _ = rmsNormFwd(x, x_n);
            const W_in = self.W[self.offWIn(l)..];
            const W_out = self.W[self.offWOut(l) .. self.offWOut(l) + D * D];
            const bg = self.W[self.offBG(l) .. self.offBG(l) + D];

            if ((l & 1) == 0) {
                const h_l = h_state[l * M * D ..][0..D];
                for (0..2 * D) |r| ug[r] = dotSimd(W_in[r * D ..][0..D], x_n);
                const qd = D >> 2;
                for (0..qd) |k| {
                    const g = ug[D + k] + bg[k];
                    const wx = ug[D + qd + k] + bg[qd + k];
                    const wy = ug[D + 2 * qd + k] + bg[2 * qd + k];
                    const wz = ug[D + 3 * qd + k] + bg[3 * qd + k];
                    const p_v = 1.0 + g * g;
                    const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                    const mr = 2.0 * p_v * inv - 1.0;
                    const mx = -2.0 * wx * inv;
                    const my = -2.0 * wy * inv;
                    const mz = -2.0 * wz * inv;
                    const mh = qMul(mr, mx, my, mz, h_l[4 * k], h_l[4 * k + 1], h_l[4 * k + 2], h_l[4 * k + 3]);
                    const omu = qMul(1.0 - mr, -mx, -my, -mz, ug[4 * k], ug[4 * k + 1], ug[4 * k + 2], ug[4 * k + 3]);
                    for (0..4) |c| {
                        h_l[4 * k + c] = mh[c] + omu[c];
                        y[4 * k + c] = h_l[4 * k + c];
                    }
                }
            } else {
                const H_l = h_state[l * M * D ..][0 .. M * D];
                const rows_act = D + 2 * M + 4;
                for (0..rows_act) |r| ug[r] = dotSimd(W_in[r * D ..][0..D], x_n);
                var a_sq: f32 = 0.0;
                var q_sq: f32 = 0.0;
                for (0..M) |mi| {
                    a_sq += ug[D + mi] * ug[D + mi];
                    q_sq += ug[D + M + mi] * ug[D + M + mi];
                }
                const a_rs = 1.0 / @sqrt(a_sq + L2_EPS);
                const q_rs = 1.0 / @sqrt(q_sq + L2_EPS);
                for (0..M) |mi| {
                    a_buf[mi] = ug[D + mi] * a_rs;
                    q_buf[mi] = ug[D + M + mi] * q_rs;
                }
                @memset(kv, 0.0);
                for (0..M) |mi| {
                    const am = a_buf[mi];
                    const row = H_l[mi * D ..][0..D];
                    for (0..D) |j| kv[j] = @mulAdd(f32, am, row[j], kv[j]);
                }
                const g = ug[D + 2 * M] + bg[0];
                const wx = ug[D + 2 * M + 1] + bg[1];
                const wy = ug[D + 2 * M + 2] + bg[2];
                const wz = ug[D + 2 * M + 3] + bg[3];
                const p_v = 1.0 + g * g;
                const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                const br = 2.0 - 2.0 * p_v * inv;
                const bx = 2.0 * wx * inv;
                const by = 2.0 * wy * inv;
                const bz = 2.0 * wz * inv;
                const qd = D >> 2;
                for (0..qd) |k| {
                    const qv = qMul(br, bx, by, bz, ug[4 * k] - kv[4 * k], ug[4 * k + 1] - kv[4 * k + 1], ug[4 * k + 2] - kv[4 * k + 2], ug[4 * k + 3] - kv[4 * k + 3]);
                    for (0..4) |c| dlt[4 * k + c] = qv[c];
                }
                @memset(y, 0.0);
                for (0..M) |mi| {
                    const am = a_buf[mi];
                    const qm = q_buf[mi];
                    const row = H_l[mi * D ..][0..D];
                    for (0..D) |j| {
                        row[j] = @mulAdd(f32, am, dlt[j], row[j]);
                        y[j] = @mulAdd(f32, qm, row[j], y[j]);
                    }
                }
            }
            for (0..D) |r| x[r] += dotSimd(W_out[r * D ..][0..D], y);
        }
        _ = rmsNormFwd(x, x_n);
        for (0..256) |v| logits_out[v] = dotSimd(self.W[v * D ..][0..D], x_n);
    }

    /// Generate `out_bytes.len` bytes from `prompt` (starting from `h_init`), recording `logp_old[t]`.
    pub fn rollout(
        self: *const HxhModel,
        gpa: std.mem.Allocator,
        prompt: []const u8,
        out_bytes: []u8,
        out_logps: []f32,
        temp: f32,
        rng: std.Random,
    ) !void {
        const h_state = try gpa.alloc(f32, self.L * self.M * self.D);
        defer gpa.free(h_state);
        @memcpy(h_state, self.h_init);

        var logits: [256]f32 = undefined;
        for (prompt) |b| try self.stepByte(gpa, h_state, b, &logits);

        const inv_t = 1.0 / @max(temp, 1.0e-4);
        for (0..out_bytes.len) |t| {
            var max_l: f32 = logits[0];
            for (logits[1..]) |v| if (v > max_l) {
                max_l = v;
            };
            var probs: [256]f32 = undefined;
            var sum_p: f32 = 0.0;
            var max_s: f32 = logits[0] * inv_t;
            for (logits[1..]) |v| if (v * inv_t > max_s) {
                max_s = v * inv_t;
            };
            var sum_s: f32 = 0.0;
            var sum_raw: f32 = 0.0;
            for (0..256) |i| {
                const p_s = @exp(logits[i] * inv_t - max_s);
                probs[i] = p_s;
                sum_s += p_s;
                sum_raw += @exp(logits[i] - max_l);
            }
            const u = rng.float(f32) * sum_s;
            var cdf: f32 = 0.0;
            var chosen: u8 = 255;
            for (0..256) |i| {
                cdf += probs[i];
                if (u <= cdf) {
                    chosen = @intCast(i);
                    break;
                }
            }
            out_bytes[t] = chosen;
            out_logps[t] = (logits[chosen] - max_l) - @log(sum_raw);
            sum_p = sum_raw;
            if (t + 1 < out_bytes.len) {
                try self.stepByte(gpa, h_state, chosen, &logits);
            }
        }
    }

    /// Exact analytical forward + BPTT backward for GRPO (or standard CE when `ce_mode == true`).
    /// For `seq = prompt ++ completion`, predicts `seq[t+1]` from `seq[t]`.
    /// Completion targets are `t` in `[prompt_len - 1 .. seq.len - 2]` (length = `completion.len`).
    /// Accumulates into `self.grad` and returns scalar loss (mean NLL on completion when `ce_mode`, or GRPO objective).
    pub fn accumulateBackward(
        self: *HxhModel,
        gpa: std.mem.Allocator,
        seq: []const u8,
        prompt_len: usize,
        logp_old: ?[]const f32,
        advantage: f32,
        clip_eps: f32,
        scale: f32,
        ce_mode: bool,
    ) !f64 {
        std.debug.assert(seq.len >= 2 and prompt_len >= 1 and prompt_len < seq.len);
        const T = seq.len - 1;
        const D = self.D;
        const L = self.L;
        const M = self.M;
        const P_max = @max(2 * D, self.P);

        // Per-step saved activations for exact BPTT
        const xs = try gpa.alloc(f32, T * (L + 1) * D);
        defer gpa.free(xs);
        const xns = try gpa.alloc(f32, T * (L + 1) * D);
        defer gpa.free(xns);
        const rstds = try gpa.alloc(f32, T * (L + 1));
        defer gpa.free(rstds);
        const ugs = try gpa.alloc(f32, T * L * P_max);
        defer gpa.free(ugs);
        const ys = try gpa.alloc(f32, T * L * D);
        defer gpa.free(ys);
        const h1d_prev = try gpa.alloc(f32, T * L * D);
        defer gpa.free(h1d_prev);
        const a_all = try gpa.alloc(f32, T * L * M);
        defer gpa.free(a_all);
        const q_all = try gpa.alloc(f32, T * L * M);
        defer gpa.free(q_all);
        const a_rs_all = try gpa.alloc(f32, T * L);
        defer gpa.free(a_rs_all);
        const q_rs_all = try gpa.alloc(f32, T * L);
        defer gpa.free(q_rs_all);
        const kv_all = try gpa.alloc(f32, T * L * D);
        defer gpa.free(kv_all);
        const H2d_prev = try gpa.alloc(f32, T * L * M * D);
        defer gpa.free(H2d_prev);
        // Snapshot pre-chunk O(D) Unitary-UORO traces for zero-double-counting handoff at t=0
        const uoro_a_pre: []f32 = if (self.uoro_a != null) try gpa.alloc(f32, L * D) else &.{};
        defer if (self.uoro_a != null) gpa.free(uoro_a_pre);
        const uoro_b_pre: []f32 = if (self.uoro_b != null) try gpa.alloc(f32, L * D) else &.{};
        defer if (self.uoro_b != null) gpa.free(uoro_b_pre);
        if (self.uoro_a) |ua| @memcpy(uoro_a_pre, ua);
        if (self.uoro_b) |ub| @memcpy(uoro_b_pre, ub);
        const uoro_ma: []f32 = if (self.uoro_a != null) try gpa.alloc(f32, D) else &.{};
        defer if (self.uoro_a != null) gpa.free(uoro_ma);
        const uoro_om: []f32 = if (self.uoro_a != null) try gpa.alloc(f32, D) else &.{};
        defer if (self.uoro_a != null) gpa.free(uoro_om);
        const uoro_a2d_pre: []f32 = if (self.uoro_a2d != null) try gpa.alloc(f32, L * M * D) else &.{};
        defer if (self.uoro_a2d != null) gpa.free(uoro_a2d_pre);
        const uoro_b2d_pre: []f32 = if (self.uoro_b2d != null) try gpa.alloc(f32, L * D) else &.{};
        defer if (self.uoro_b2d != null) gpa.free(uoro_b2d_pre);
        if (self.uoro_a2d) |ua2| @memcpy(uoro_a2d_pre, ua2);
        if (self.uoro_b2d) |ub2| @memcpy(uoro_b2d_pre, ub2);
        const uoro_ka2: []f32 = if (self.uoro_a2d != null) try gpa.alloc(f32, D) else &.{};
        defer if (self.uoro_a2d != null) gpa.free(uoro_ka2);
        const H2d_post = try gpa.alloc(f32, T * L * M * D);
        defer gpa.free(H2d_post);

        const h_state = try gpa.alloc(f32, L * M * D);
        defer gpa.free(h_state);
        @memcpy(h_state, self.h_init);

        const d_logits = try gpa.alloc(f32, T * 256);
        defer gpa.free(d_logits);
        @memset(d_logits, 0.0);

        var loss_sum: f64 = 0.0;
        const comp_start = prompt_len - 1;
        const comp_len: f32 = @floatFromInt(T - comp_start);

        // 1. Forward pass over t = 0..T-1
        for (0..T) |t| {
            const x0 = xs[(t * (L + 1)) * D ..][0..D];
            @memcpy(x0, self.W[@as(usize, seq[t]) * D ..][0..D]);

            for (0..L) |l| {
                const x_in = xs[(t * (L + 1) + l) * D ..][0..D];
                const xn = xns[(t * (L + 1) + l) * D ..][0..D];
                rstds[t * (L + 1) + l] = rmsNormFwd(x_in, xn);

                const W_in = self.W[self.offWIn(l)..];
                const W_out = self.W[self.offWOut(l) .. self.offWOut(l) + D * D];
                const bg = self.W[self.offBG(l) .. self.offBG(l) + D];
                const ug = ugs[(t * L + l) * P_max ..][0..P_max];
                const y = ys[(t * L + l) * D ..][0..D];

                if ((l & 1) == 0) {
                    const h_l = h_state[l * M * D ..][0..D];
                    @memcpy(h1d_prev[(t * L + l) * D ..][0..D], h_l);
                    for (0..2 * D) |r| ug[r] = dotSimd(W_in[r * D ..][0..D], xn);
                    const qd = D >> 2;
                    const do_uoro = (self.uoro_a != null and self.uoro_b != null);
                    var nu: f32 = 1.0;
                    var na_sq: f32 = 1.0e-8;
                    var nk_sq: f32 = 1.0e-8;
                    if (do_uoro) {
                        self.uoro_rng = self.uoro_rng *% 6364136223846793005 +% 1442695040888963407;
                        nu = if ((self.uoro_rng >> 63) == 0) 1.0 else -1.0;
                    }
                    for (0..qd) |k| {
                        const g = ug[D + k] + bg[k];
                        const wx = ug[D + qd + k] + bg[qd + k];
                        const wy = ug[D + 2 * qd + k] + bg[2 * qd + k];
                        const wz = ug[D + 3 * qd + k] + bg[3 * qd + k];
                        const p_v = 1.0 + g * g;
                        const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * p_v * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;
                        const mh = qMul(mr, mx, my, mz, h_l[4 * k], h_l[4 * k + 1], h_l[4 * k + 2], h_l[4 * k + 3]);
                        const omu = qMul(1.0 - mr, -mx, -my, -mz, ug[4 * k], ug[4 * k + 1], ug[4 * k + 2], ug[4 * k + 3]);
                        for (0..4) |c| {
                            h_l[4 * k + c] = mh[c] + omu[c];
                            y[4 * k + c] = h_l[4 * k + c];
                        }
                        if (do_uoro) {
                            const al = self.uoro_a.?[l * D ..][0..D];
                            const ma = qMul(mr, mx, my, mz, al[4 * k], al[4 * k + 1], al[4 * k + 2], al[4 * k + 3]);
                            const om = [4]f32{ 1.0 - mr, -mx, -my, -mz };
                            for (0..4) |c| {
                                uoro_ma[4 * k + c] = ma[c];
                                uoro_om[4 * k + c] = om[c];
                                na_sq += ma[c] * ma[c];
                                nk_sq += om[c] * om[c];
                            }
                        }
                    }
                    if (do_uoro) {
                        const al = self.uoro_a.?[l * D ..][0..D];
                        const bl = self.uoro_b.?[l * D ..][0..D];
                        var nb_sq: f32 = 1.0e-8;
                        var nx_sq: f32 = 1.0e-8;
                        for (0..D) |j| {
                            nb_sq += bl[j] * bl[j];
                            nx_sq += xn[j] * xn[j];
                        }
                        const rho0 = @sqrt(@sqrt(nb_sq / na_sq));
                        const rho1 = @sqrt(@sqrt(nx_sq / nk_sq));
                        const ir0 = 1.0 / rho0;
                        const ir1 = 1.0 / rho1;
                        for (0..D) |j| {
                            al[j] = rho0 * uoro_ma[j] + rho1 * nu * uoro_om[j];
                            bl[j] = ir0 * bl[j] + ir1 * nu * xn[j];
                        }
                    }
                } else {
                    const H_l = h_state[l * M * D ..][0 .. M * D];
                    @memcpy(H2d_prev[(t * L + l) * M * D ..][0 .. M * D], H_l);
                    const rows_act = D + 2 * M + 4;
                    for (0..rows_act) |r| ug[r] = dotSimd(W_in[r * D ..][0..D], xn);
                    var a_sq: f32 = 0.0;
                    var q_sq: f32 = 0.0;
                    for (0..M) |mi| {
                        a_sq += ug[D + mi] * ug[D + mi];
                        q_sq += ug[D + M + mi] * ug[D + M + mi];
                    }
                    const a_rs = 1.0 / @sqrt(a_sq + L2_EPS);
                    const q_rs = 1.0 / @sqrt(q_sq + L2_EPS);
                    a_rs_all[t * L + l] = a_rs;
                    q_rs_all[t * L + l] = q_rs;
                    const a_buf = a_all[(t * L + l) * M ..][0..M];
                    const q_buf = q_all[(t * L + l) * M ..][0..M];
                    for (0..M) |mi| {
                        a_buf[mi] = ug[D + mi] * a_rs;
                        q_buf[mi] = ug[D + M + mi] * q_rs;
                    }
                    const kv = kv_all[(t * L + l) * D ..][0..D];
                    @memset(kv, 0.0);
                    for (0..M) |mi| {
                        const am = a_buf[mi];
                        const row = H_l[mi * D ..][0..D];
                        for (0..D) |j| kv[j] = @mulAdd(f32, am, row[j], kv[j]);
                    }
                    const g = ug[D + 2 * M] + bg[0];
                    const wx = ug[D + 2 * M + 1] + bg[1];
                    const wy = ug[D + 2 * M + 2] + bg[2];
                    const wz = ug[D + 2 * M + 3] + bg[3];
                    const p_v = 1.0 + g * g;
                    const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                    const br = 2.0 - 2.0 * p_v * inv;
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;
                    const qd = D >> 2;
                    @memset(y, 0.0);
                    for (0..M) |mi| {
                        const am = a_buf[mi];
                        const qm = q_buf[mi];
                        const row = H_l[mi * D ..][0..D];
                        for (0..qd) |k| {
                            const dlt = qMul(br, bx, by, bz, ug[4 * k] - kv[4 * k], ug[4 * k + 1] - kv[4 * k + 1], ug[4 * k + 2] - kv[4 * k + 2], ug[4 * k + 3] - kv[4 * k + 3]);
                            for (0..4) |c| {
                                row[4 * k + c] = @mulAdd(f32, am, dlt[c], row[4 * k + c]);
                                y[4 * k + c] = @mulAdd(f32, qm, row[4 * k + c], y[4 * k + c]);
                            }
                        }
                    }
                    @memcpy(H2d_post[(t * L + l) * M * D ..][0 .. M * D], H_l);
                    if (self.uoro_a2d != null and self.uoro_b2d != null) {
                        const a2l = self.uoro_a2d.?[l * M * D ..][0 .. M * D];
                        const b2l = self.uoro_b2d.?[l * D ..][0..D];
                        self.uoro_rng = self.uoro_rng *% 6364136223846793005 +% 1442695040888963407;
                        const nu2: f32 = if ((self.uoro_rng >> 63) == 0) 1.0 else -1.0;
                        // ka2[j] = sum_m a_m * a2l[m, j]
                        @memset(uoro_ka2, 0.0);
                        for (0..M) |mi| {
                            const am = a_buf[mi];
                            const r2 = a2l[mi * D ..][0..D];
                            for (0..D) |j| uoro_ka2[j] = @mulAdd(f32, am, r2[j], uoro_ka2[j]);
                        }
                        // b_ka2 = beta * ka2 (in-place in uoro_ka2)
                        for (0..qd) |k| {
                            const bk = qMul(br, bx, by, bz, uoro_ka2[4 * k], uoro_ka2[4 * k + 1], uoro_ka2[4 * k + 2], uoro_ka2[4 * k + 3]);
                            for (0..4) |c| uoro_ka2[4 * k + c] = bk[c];
                        }
                        // Contract a2l in-place: a2l[m, j] -= a_m * b_ka2[j], compute ||a2l||^2
                        var na2_sq: f32 = 1.0e-8;
                        for (0..M) |mi| {
                            const am = a_buf[mi];
                            const r2 = a2l[mi * D ..][0..D];
                            for (0..D) |j| {
                                const v = r2[j] - am * uoro_ka2[j];
                                r2[j] = v;
                                na2_sq += v * v;
                            }
                        }
                        var nb2_sq: f32 = 1.0e-8;
                        var nx2_sq: f32 = 1.0e-8;
                        for (0..D) |j| {
                            nb2_sq += b2l[j] * b2l[j];
                            nx2_sq += xn[j] * xn[j];
                        }
                        // ||a_m * beta||^2 summed over m,k = qd * |beta|^2 since ||a||=1
                        const nk2_sq: f32 = @as(f32, @floatFromInt(qd)) * (br * br + bx * bx + by * by + bz * bz) + 1.0e-8;
                        const rho0 = @sqrt(@sqrt(nb2_sq / na2_sq));
                        const rho1 = @sqrt(@sqrt(nx2_sq / nk2_sq));
                        const ir0 = 1.0 / rho0;
                        const ir1 = 1.0 / rho1;
                        const bt_arr = [4]f32{ br, bx, by, bz };
                        for (0..M) |mi| {
                            const am_nu = rho1 * nu2 * a_buf[mi];
                            const r2 = a2l[mi * D ..][0..D];
                            for (0..qd) |k| {
                                for (0..4) |c| {
                                    r2[4 * k + c] = rho0 * r2[4 * k + c] + am_nu * bt_arr[c];
                                }
                            }
                        }
                        for (0..D) |j| b2l[j] = ir0 * b2l[j] + ir1 * nu2 * xn[j];
                    }
                }

                const x_next = xs[(t * (L + 1) + l + 1) * D ..][0..D];
                for (0..D) |r| x_next[r] = x_in[r] + dotSimd(W_out[r * D ..][0..D], y);
            }

            // Final RMSNorm + Softmax loss on completion tokens
            const xL = xs[(t * (L + 1) + L) * D ..][0..D];
            const xnL = xns[(t * (L + 1) + L) * D ..][0..D];
            rstds[t * (L + 1) + L] = rmsNormFwd(xL, xnL);

            if (t >= comp_start) {
                var logits: [256]f32 = undefined;
                for (0..256) |v| logits[v] = dotSimd(self.W[v * D ..][0..D], xnL);
                var max_l = logits[0];
                for (logits[1..]) |v| if (v > max_l) {
                    max_l = v;
                };
                var probs: [256]f32 = undefined;
                var sum_e: f32 = 0.0;
                for (0..256) |v| {
                    probs[v] = @exp(logits[v] - max_l);
                    sum_e += probs[v];
                }
                const inv_s = 1.0 / sum_e;
                for (0..256) |v| probs[v] *= inv_s;

                const tgt = seq[t + 1];
                const logp_new = (logits[tgt] - max_l) - @log(sum_e);

                var coeff: f32 = 0.0;
                if (ce_mode) {
                    loss_sum += -@as(f64, logp_new) / @as(f64, comp_len);
                    coeff = scale / comp_len;
                } else {
                    const lp_old = if (logp_old) |lo| lo[t - comp_start] else logp_new;
                    const ratio: f32 = @exp(std.math.clamp(logp_new - lp_old, -20.0, 20.0));
                    const unclipped = ratio * advantage;
                    const clipped = std.math.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage;
                    // Minimize `-min(unclipped, clipped)`
                    const active_grad = !((advantage > 0.0 and ratio > 1.0 + clip_eps) or (advantage < 0.0 and ratio < 1.0 - clip_eps));
                    loss_sum += -@as(f64, @min(unclipped, clipped)) / @as(f64, comp_len);
                    if (active_grad) coeff = (scale * ratio * advantage) / comp_len;
                }

                if (coeff != 0.0) {
                    const dl = d_logits[t * 256 ..][0..256];
                    for (0..256) |v| {
                        const ind: f32 = if (v == tgt) 1.0 else 0.0;
                        dl[v] = coeff * (probs[v] - ind);
                    }
                }
            }
        }

        // 2. Exact analytical BPTT backward pass (t = T-1 .. 0)
        const dh_1d = try gpa.alloc(f32, L * D);
        defer gpa.free(dh_1d);
        @memset(dh_1d, 0.0);
        const dH_2d = try gpa.alloc(f32, L * M * D);
        defer gpa.free(dH_2d);
        @memset(dH_2d, 0.0);

        const d_x = try gpa.alloc(f32, D);
        defer gpa.free(d_x);
        const d_xn = try gpa.alloc(f32, D);
        defer gpa.free(d_xn);
        const d_y = try gpa.alloc(f32, D);
        defer gpa.free(d_y);
        const d_ug = try gpa.alloc(f32, P_max);
        defer gpa.free(d_ug);
        const d_dlt = try gpa.alloc(f32, D);
        defer gpa.free(d_dlt);
        const d_kv = try gpa.alloc(f32, D);
        defer gpa.free(d_kv);
        const d_a = try gpa.alloc(f32, M);
        defer gpa.free(d_a);
        const d_q = try gpa.alloc(f32, M);
        defer gpa.free(d_q);

        var t_idx: usize = T;
        while (t_idx > 0) {
            t_idx -= 1;
            const t = t_idx;

            // Output head backward: logits = E @ xnL
            @memset(d_xn, 0.0);
            const xnL = xns[(t * (L + 1) + L) * D ..][0..D];
            const dl = d_logits[t * 256 ..][0..256];
            for (0..256) |v| {
                const g = dl[v];
                if (g == 0.0) continue;
                const e_row = self.W[v * D ..][0..D];
                const ge_row = self.grad[v * D ..][0..D];
                for (0..D) |j| {
                    ge_row[j] = @mulAdd(f32, g, xnL[j], ge_row[j]);
                    d_xn[j] = @mulAdd(f32, g, e_row[j], d_xn[j]);
                }
            }
            @memset(d_x, 0.0);
            rmsNormBwdAdd(xs[(t * (L + 1) + L) * D ..][0..D], rstds[t * (L + 1) + L], d_xn, d_x);

            // Reverse through layers L-1 .. 0
            var l_idx: usize = L;
            while (l_idx > 0) {
                l_idx -= 1;
                const l = l_idx;
                const W_in = self.W[self.offWIn(l)..];
                const gW_in = self.grad[self.offWIn(l)..];
                const W_out = self.W[self.offWOut(l) .. self.offWOut(l) + D * D];
                const gW_out = self.grad[self.offWOut(l) .. self.offWOut(l) + D * D];
                const bg = self.W[self.offBG(l) .. self.offBG(l) + D];
                const gbg = self.grad[self.offBG(l) .. self.offBG(l) + D];
                const xn = xns[(t * (L + 1) + l) * D ..][0..D];
                const ug = ugs[(t * L + l) * P_max ..][0..P_max];
                const y = ys[(t * L + l) * D ..][0..D];

                // Residual + W_out backward
                @memset(d_y, 0.0);
                for (0..D) |r| {
                    const dxr = d_x[r];
                    const wrow = W_out[r * D ..][0..D];
                    const grow = gW_out[r * D ..][0..D];
                    for (0..D) |c| {
                        grow[c] = @mulAdd(f32, dxr, y[c], grow[c]);
                        d_y[c] = @mulAdd(f32, dxr, wrow[c], d_y[c]);
                    }
                }

                if ((l & 1) == 0) {
                    @memset(d_ug[0 .. 2 * D], 0.0);
                    const dh = dh_1d[l * D ..][0..D];
                    const hp = h1d_prev[(t * L + l) * D ..][0..D];
                    const qd = D >> 2;
                    for (0..qd) |k| {
                        const g = ug[D + k] + bg[k];
                        const wx = ug[D + qd + k] + bg[qd + k];
                        const wy = ug[D + 2 * qd + k] + bg[2 * qd + k];
                        const wz = ug[D + 3 * qd + k] + bg[3 * qd + k];
                        const p_v = 1.0 + g * g;
                        const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * p_v * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;

                        const dhr = d_y[4 * k] + dh[4 * k];
                        const dhx = d_y[4 * k + 1] + dh[4 * k + 1];
                        const dhy = d_y[4 * k + 2] + dh[4 * k + 2];
                        const dhz = d_y[4 * k + 3] + dh[4 * k + 3];

                        // h_new = m * h_prev + (1 - m) * u = m * (h_prev - u) + u
                        const b1 = qMulBwd(mr, mx, my, mz, hp[4 * k] - ug[4 * k], hp[4 * k + 1] - ug[4 * k + 1], hp[4 * k + 2] - ug[4 * k + 2], hp[4 * k + 3] - ug[4 * k + 3], dhr, dhx, dhy, dhz);
                        const dm = b1.da;
                        const d_diff = b1.db;

                        for (0..4) |c| {
                            dh[4 * k + c] = d_diff[c];
                            d_ug[4 * k + c] = (if (c == 0) dhr else if (c == 1) dhx else if (c == 2) dhy else dhz) - d_diff[c];
                        }

                        // m = (2*p*inv - 1, -2*wx*inv, -2*wy*inv, -2*wz*inv)
                        const d_inv = 2.0 * p_v * dm[0] - 2.0 * wx * dm[1] - 2.0 * wy * dm[2] - 2.0 * wz * dm[3];
                        const d_denom = -d_inv * inv * inv;
                        const d_p = 2.0 * inv * dm[0] + 2.0 * p_v * d_denom;
                        const dg = 2.0 * g * d_p;
                        const dwx = -2.0 * inv * dm[1] + 2.0 * wx * d_denom;
                        const dwy = -2.0 * inv * dm[2] + 2.0 * wy * d_denom;
                        const dwz = -2.0 * inv * dm[3] + 2.0 * wz * d_denom;

                        d_ug[D + k] = dg;
                        d_ug[D + qd + k] = dwx;
                        d_ug[D + 2 * qd + k] = dwy;
                        d_ug[D + 3 * qd + k] = dwz;
                        gbg[k] += dg;
                        gbg[qd + k] += dwx;
                        gbg[2 * qd + k] += dwy;
                        gbg[3 * qd + k] += dwz;
                    }
                    // W_in backward (2*D x D)
                    @memset(d_xn, 0.0);
                    for (0..2 * D) |r| {
                        const gr = d_ug[r];
                        const wrow = W_in[r * D ..][0..D];
                        const grow = gW_in[r * D ..][0..D];
                        for (0..D) |c| {
                            grow[c] = @mulAdd(f32, gr, xn[c], grow[c]);
                            d_xn[c] = @mulAdd(f32, gr, wrow[c], d_xn[c]);
                        }
                    }
                } else {
                    const rows_act = D + 2 * M + 4;
                    @memset(d_ug[0..rows_act], 0.0);
                    const dH = dH_2d[l * M * D ..][0 .. M * D];
                    const Hp = H2d_prev[(t * L + l) * M * D ..][0 .. M * D];
                    const Hpost = H2d_post[(t * L + l) * M * D ..][0 .. M * D];
                    const a_buf = a_all[(t * L + l) * M ..][0..M];
                    const q_buf = q_all[(t * L + l) * M ..][0..M];
                    const kv = kv_all[(t * L + l) * D ..][0..D];

                    // 1. y = q^T H_post -> d_q, dH += q * d_y^T
                    for (0..M) |mi| {
                        const hrow = Hpost[mi * D ..][0..D];
                        const dhrow = dH[mi * D ..][0..D];
                        const qm = q_buf[mi];
                        var dq_acc: f32 = 0.0;
                        for (0..D) |j| {
                            dq_acc = @mulAdd(f32, hrow[j], d_y[j], dq_acc);
                            dhrow[j] = @mulAdd(f32, qm, d_y[j], dhrow[j]);
                        }
                        d_q[mi] = dq_acc;
                    }

                    // 2. H_post = H_prev + a * dlt^T -> d_a, d_dlt
                    const g = ug[D + 2 * M] + bg[0];
                    const wx = ug[D + 2 * M + 1] + bg[1];
                    const wy = ug[D + 2 * M + 2] + bg[2];
                    const wz = ug[D + 2 * M + 3] + bg[3];
                    const p_v = 1.0 + g * g;
                    const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                    const br = 2.0 - 2.0 * p_v * inv;
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;
                    const qd = D >> 2;

                    @memset(d_dlt, 0.0);
                    for (0..M) |mi| {
                        const am = a_buf[mi];
                        const dhrow = dH[mi * D ..][0..D];
                        var da_acc: f32 = 0.0;
                        for (0..qd) |k| {
                            const dlt = qMul(br, bx, by, bz, ug[4 * k] - kv[4 * k], ug[4 * k + 1] - kv[4 * k + 1], ug[4 * k + 2] - kv[4 * k + 2], ug[4 * k + 3] - kv[4 * k + 3]);
                            for (0..4) |c| {
                                da_acc = @mulAdd(f32, dhrow[4 * k + c], dlt[c], da_acc);
                                d_dlt[4 * k + c] = @mulAdd(f32, am, dhrow[4 * k + c], d_dlt[4 * k + c]);
                            }
                        }
                        d_a[mi] = da_acc;
                    }

                    // 3. dlt = qMul(bt, u - kv) -> d_bt, d_u, d_kv
                    var dbr: f32 = 0.0;
                    var dbx: f32 = 0.0;
                    var dby: f32 = 0.0;
                    var dbz: f32 = 0.0;
                    for (0..qd) |k| {
                        const bq = qMulBwd(br, bx, by, bz, ug[4 * k] - kv[4 * k], ug[4 * k + 1] - kv[4 * k + 1], ug[4 * k + 2] - kv[4 * k + 2], ug[4 * k + 3] - kv[4 * k + 3], d_dlt[4 * k], d_dlt[4 * k + 1], d_dlt[4 * k + 2], d_dlt[4 * k + 3]);
                        dbr += bq.da[0];
                        dbx += bq.da[1];
                        dby += bq.da[2];
                        dbz += bq.da[3];
                        for (0..4) |c| {
                            d_ug[4 * k + c] = bq.db[c];
                            d_kv[4 * k + c] = -bq.db[c];
                        }
                    }

                    // bt = (2 - 2*p*inv, 2*wx*inv, 2*wy*inv, 2*wz*inv)
                    const d_inv = -2.0 * p_v * dbr + 2.0 * wx * dbx + 2.0 * wy * dby + 2.0 * wz * dbz;
                    const d_denom = -d_inv * inv * inv;
                    const d_p = -2.0 * inv * dbr + 2.0 * p_v * d_denom;
                    const dg = 2.0 * g * d_p;
                    const dwx = 2.0 * inv * dbx + 2.0 * wx * d_denom;
                    const dwy = 2.0 * inv * dby + 2.0 * wy * d_denom;
                    const dwz = 2.0 * inv * dbz + 2.0 * wz * d_denom;
                    d_ug[D + 2 * M] = dg;
                    d_ug[D + 2 * M + 1] = dwx;
                    d_ug[D + 2 * M + 2] = dwy;
                    d_ug[D + 2 * M + 3] = dwz;
                    gbg[0] += dg;
                    gbg[1] += dwx;
                    gbg[2] += dwy;
                    gbg[3] += dwz;

                    // 4. kv = a^T H_prev -> d_a += H_prev @ d_kv, dH += a * d_kv^T
                    for (0..M) |mi| {
                        const hprow = Hp[mi * D ..][0..D];
                        const dhrow = dH[mi * D ..][0..D];
                        const am = a_buf[mi];
                        var da_kv: f32 = 0.0;
                        for (0..D) |j| {
                            da_kv = @mulAdd(f32, hprow[j], d_kv[j], da_kv);
                            dhrow[j] = @mulAdd(f32, am, d_kv[j], dhrow[j]);
                        }
                        d_a[mi] += da_kv;
                    }

                    // 5. L2 norm backward for a and q
                    var da_dot: f32 = 0.0;
                    var dq_dot: f32 = 0.0;
                    for (0..M) |mi| {
                        da_dot += a_buf[mi] * d_a[mi];
                        dq_dot += q_buf[mi] * d_q[mi];
                    }
                    const a_rs = a_rs_all[t * L + l];
                    const q_rs = q_rs_all[t * L + l];
                    for (0..M) |mi| {
                        d_ug[D + mi] = a_rs * (d_a[mi] - a_buf[mi] * da_dot);
                        d_ug[D + M + mi] = q_rs * (d_q[mi] - q_buf[mi] * dq_dot);
                    }

                    // W_in backward
                    @memset(d_xn, 0.0);
                    for (0..rows_act) |r| {
                        const gr = d_ug[r];
                        const wrow = W_in[r * D ..][0..D];
                        const grow = gW_in[r * D ..][0..D];
                        for (0..D) |c| {
                            grow[c] = @mulAdd(f32, gr, xn[c], grow[c]);
                            d_xn[c] = @mulAdd(f32, gr, wrow[c], d_xn[c]);
                        }
                    }
                }

                // RMSNorm backward + add to residual d_x
                rmsNormBwdAdd(xs[(t * (L + 1) + l) * D ..][0..D], rstds[t * (L + 1) + l], d_xn, d_x);
            }

            // Input embedding backward: x0 = E[seq[t]]
            const ge_in = self.grad[@as(usize, seq[t]) * D ..][0..D];
            for (0..D) |j| ge_in[j] += d_x[j];
        }

        if (self.uoro_a != null and self.uoro_b != null) {
            const qd = D >> 2;
            for (0..L) |l| {
                if ((l & 1) != 0) continue;
                const gW_in = self.grad[self.offWIn(l)..];
                const dh = dh_1d[l * D ..][0..D];
                const al = uoro_a_pre[l * D ..][0..D];
                const bl = uoro_b_pre[l * D ..][0..D];
                for (0..qd) |k| {
                    const d0 = dh[4 * k + 0];
                    const d1 = dh[4 * k + 1];
                    const d2 = dh[4 * k + 2];
                    const d3 = dh[4 * k + 3];
                    const ar = al[4 * k + 0];
                    const ax = al[4 * k + 1];
                    const ay = al[4 * k + 2];
                    const az = al[4 * k + 3];
                    const s0 = d0 * ar + d1 * ax + d2 * ay + d3 * az;
                    const s1 = -d0 * ax + d1 * ar + d2 * az - d3 * ay;
                    const s2 = -d0 * ay - d1 * az + d2 * ar + d3 * ax;
                    const s3 = -d0 * az + d1 * ay - d2 * ax + d3 * ar;
                    for (0..D) |j| {
                        const bj = bl[j];
                        gW_in[(4 * k + 0) * D + j] += s0 * bj;
                        gW_in[(4 * k + 1) * D + j] += s1 * bj;
                        gW_in[(4 * k + 2) * D + j] += s2 * bj;
                        gW_in[(4 * k + 3) * D + j] += s3 * bj;
                    }
                }
            }
        }
        if (self.uoro_a2d != null and self.uoro_b2d != null) {
            const qd = D >> 2;
            for (0..L) |l| {
                if ((l & 1) == 0) continue;
                const gW_in = self.grad[self.offWIn(l)..];
                const dHl = dH_2d[l * M * D ..][0 .. M * D];
                const a2l = uoro_a2d_pre[l * M * D ..][0 .. M * D];
                const b2l = uoro_b2d_pre[l * D ..][0..D];
                for (0..qd) |k| {
                    var s0: f32 = 0.0;
                    var s1: f32 = 0.0;
                    var s2: f32 = 0.0;
                    var s3: f32 = 0.0;
                    for (0..M) |mi| {
                        const base = mi * D + 4 * k;
                        const d0 = dHl[base + 0];
                        const d1 = dHl[base + 1];
                        const d2 = dHl[base + 2];
                        const d3 = dHl[base + 3];
                        const ar = a2l[base + 0];
                        const ax = a2l[base + 1];
                        const ay = a2l[base + 2];
                        const az = a2l[base + 3];
                        s0 += d0 * ar + d1 * ax + d2 * ay + d3 * az;
                        s1 += -d0 * ax + d1 * ar + d2 * az - d3 * ay;
                        s2 += -d0 * ay - d1 * az + d2 * ar + d3 * ax;
                        s3 += -d0 * az + d1 * ay - d2 * ax + d3 * ar;
                    }
                    for (0..D) |j| {
                        const bj = b2l[j];
                        gW_in[(4 * k + 0) * D + j] += s0 * bj;
                        gW_in[(4 * k + 1) * D + j] += s1 * bj;
                        gW_in[(4 * k + 2) * D + j] += s2 * bj;
                        gW_in[(4 * k + 3) * D + j] += s3 * bj;
                    }
                }
            }
        }
        if (self.persist_h_after_bwd) @memcpy(self.h_init, h_state);
        if (self.out_dh1d_start) |dst| @memcpy(dst, dh_1d);
        return loss_sum;
    }

    /// Clean AdamW step with global L2 gradient clip, then zeros `self.grad`.
    pub fn stepAdamW(self: *HxhModel, lr: f32, wd: f32, max_grad_norm: f32) f32 {
        self.opt_step += 1;
        self.adam_step += 1;
        var sq: f64 = 0.0;
        for (self.grad) |g| sq += @as(f64, g) * @as(f64, g);
        const gnorm: f32 = @floatCast(@sqrt(sq));
        const gscale: f32 = if (max_grad_norm > 0.0 and gnorm > max_grad_norm) max_grad_norm / gnorm else 1.0;

        const beta1: f32 = 0.9;
        const beta2: f32 = 0.999;
        const eps: f32 = 1.0e-8;
        const t_f: f64 = @floatFromInt(self.adam_step);
        const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, beta1, t_f));
        const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, beta2, t_f));
        const step_lr = lr / bc1;
        const inv_sqrt_bc2 = 1.0 / @sqrt(bc2);

        for (0..self.n_total) |i| {
            const g = self.grad[i] * gscale;
            self.grad[i] = 0.0;
            const m = beta1 * self.m_opt[i] + (1.0 - beta1) * g;
            const v = beta2 * self.v_opt[i] + (1.0 - beta2) * g * g;
            self.m_opt[i] = m;
            self.v_opt[i] = v;
            var w = self.W[i];
            if (i < self.n_decay) w -= lr * wd * w;
            w -= step_lr * m / (@sqrt(v) * inv_sqrt_bc2 + eps);
            self.W[i] = w;
        }
        return gnorm;
    }
};

test "HxhModel analytical BPTT matches central finite differences (< 2e-3 rel err)" {
    const gpa = std.testing.allocator;
    var mod = try HxhModel.initRandom(gpa, 16, 2, 4, 12345);
    defer mod.deinit(gpa);

    const seq = "if (a && (b))";
    _ = try mod.accumulateBackward(gpa, seq, 4, null, 1.0, 0.2, 1.0, true);

    // Check gradients across E, 1D W_in, 1D b_g, 1D W_out, 2D W_in (u/a/q/g), 2D b_g, 2D W_out
    const probe_indices = [_]usize{
        @as(usize, 'i') * 16 + 3,
        mod.offWIn(0) + 5,
        mod.offWIn(0) + 16 * 16 + 2,
        mod.offWOut(0) + 11,
        mod.offBG(0) + 1,
        mod.offWIn(1) + 7,
        mod.offWIn(1) + 16 * 16 + 2, // 2D a
        mod.offWIn(1) + 20 * 16 + 3, // 2D q
        mod.offWIn(1) + 24 * 16 + 4, // 2D g/w
        mod.offWOut(1) + 9,
        mod.offBG(1) + 0,
        mod.offBG(1) + 2,
    };

    const eps: f32 = 2.0e-3;
    for (probe_indices) |idx| {
        const ana: f64 = mod.grad[idx];
        const orig = mod.W[idx];

        mod.W[idx] = orig + eps;
        const lp = try mod.accumulateBackward(gpa, seq, 4, null, 1.0, 0.2, 0.0, true);
        mod.W[idx] = orig - eps;
        const lm = try mod.accumulateBackward(gpa, seq, 4, null, 1.0, 0.2, 0.0, true);
        mod.W[idx] = orig;

        const num: f64 = (lp - lm) / (2.0 * @as(f64, eps));
        const denom = @max(@as(f64, 1.0e-3), @max(@abs(ana), @abs(num)));
        const rel = @abs(ana - num) / denom;
        if (rel >= 1.0e-2) {
            std.debug.print("GRAD MISMATCH idx={d}: ana={e:.6} num={e:.6} rel={e:.3}\n", .{ idx, ana, num, rel });
        }
        try std.testing.expect(rel < 1.0e-2);
    }
}
