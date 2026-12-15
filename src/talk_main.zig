//! Pure-Zig `7+1`-Line Byte Voice for Resolvent Transformer (`src/talk_main.zig` -> `zig-out/bin/resolvent-talk`).
//!
//! Zero GPU / VRAM touch (`100%` CPU, `< 15 us/byte`), read-only `.v6ckpt` loader.
//! Executes the exact `7`-line forward pass + `1`-line `Softmax(scores / temp)` byte emission:
//! ```zig
//! var x = E[byte];                                       // Line 1
//! for (layers) |*L| {                                    // Line 2
//!     const x_n = rmsNorm(x);                            // Line 3
//!     const u, const g_raw = matVecSplit(L.W_in, x_n);   // Line 4
//!     const g = g_raw + L.b_g;                           // Line 5a
//!     L.h = (L.h + g * g * u) / (1.0 + g * g);           // Line 5b (1D Living Resolvent)
//!     x = x + matVec(L.W_out, L.h);                      // Line 6
//! }
//! const scores = matVec(E, rmsNorm(x));                  // Line 7
//! const next_byte = sampleSoftmax(scores, temp, rng);    // +1 Voice Line
//! ```

const std = @import("std");

const Timespec = extern struct { tv_sec: isize, tv_nsec: isize };
extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fseek(stream: *std.c.FILE, offset: c_long, whence: c_int) c_int;
extern "c" fn fclose(stream: *std.c.FILE) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;

inline fn monotonicNowNs() u64 {
    var ts: Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
    _ = clock_gettime(1, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

inline fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    const rounded = (bits +% (0x7fff + lsb)) & 0xffff_0000;
    return @bitCast(rounded);
}

const CkptHeader = extern struct {
    magic: [8]u8,
    version: u32,
    D: u32,
    L: u32,
    n_channels: u32,
    opt_step: u64,
    n_total: u64,
};

const LivingEntityCpu = struct {
    D: usize,
    L: usize,
    M: usize, // 1 for 1D Householder (v1), alt_m (e.g. 64) for Alt(M=1 -> M=alt_m) (v2)
    P: usize, // rows of W_in per odd (2D) layer
    is_alt_m: bool,
    tight_2d: bool,
    quat_1d: bool,
    quat_2d: bool,
    opt_step: u64,
    E_in: []f32, // [256, D] exact FP32 embedding lookup (matches GPU Line 1)
    W_bf16: []f32, // [n_decay] BF16-quantized 2D weights in f32 (matches GPU Tensor Cores)
    b_g: []f32, // [L, D] exact FP32 gate bias
    h: []f32, // [L, M, D] living state (v1: [L, D]; v2: even layers use row 0, odd layers use [M, D])

    // Scratch vectors (`[D]` / `[P]` / `[M]`):
    x: []f32,
    x_n: []f32,
    ug: []f32,
    h_q: []f32,
    a_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    y_buf: []f32,

    base_W_in: usize,
    base_W_out: usize,
    len_W_in: usize,
    len_W_out: usize,

    fn loadReadOnly(gpa: std.mem.Allocator, ckpt_path: []const u8, zero_h: bool, quat_1d: bool, quat_2d: bool) !LivingEntityCpu {
        var pbuf: [512]u8 = undefined;
        const ps = try std.fmt.bufPrint(&pbuf, "{s}\x00", .{ckpt_path});
        const pz: [*:0]const u8 = @ptrCast(ps.ptr);
        const fp = fopen(pz, "rb") orelse return error.CkptOpenFailed;
        defer _ = fclose(fp);

        var hdr: CkptHeader = undefined;
        if (fread(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptReadFailed;
        if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or (hdr.version != 1 and hdr.version != 2)) return error.BadCkptMagic;

        const d: usize = hdr.D;
        const l: usize = hdr.L;
        const is_alt_m = (hdr.version == 2);
        const m: usize = if (is_alt_m) @as(usize, hdr.n_channels) else 1;
        const len_E = 256 * d;
        const len_W_out = d * d;
        const base_W_in = len_E;

        // Auto-detect standard padded P vs zero-dead-row tight_2d P from hdr.n_total
        const p_pad: usize = if (is_alt_m) @max(2 * d, ((d + 2 * m + 8 + d - 1) / d) * d) else 2 * d;
        const p_tight: usize = if (is_alt_m) d + ((2 * m + 4 + 15) / 16) * 16 else 2 * d;

        var sum_win_pad: usize = 0;
        var sum_win_tight: usize = 0;
        for (0..l) |li| {
            const is_1d = !is_alt_m or (li & 1) == 0;
            sum_win_pad += (if (is_1d) 2 * d else p_pad) * d;
            sum_win_tight += (if (is_1d) 2 * d else p_tight) * d;
        }
        const n_tot_pad = len_E + sum_win_pad + l * len_W_out + l * d;
        const n_tot_tight = len_E + sum_win_tight + l * len_W_out + l * d;

        const tight_2d = (hdr.n_total == n_tot_tight and n_tot_tight != n_tot_pad);
        const p: usize = if (tight_2d) p_tight else p_pad;
        const sum_win: usize = if (tight_2d) sum_win_tight else sum_win_pad;
        const base_W_out = base_W_in + sum_win;
        const n_decay = base_W_out + l * len_W_out;
        const n_total = n_decay + l * d;
        const len_W_in = p * d;
        if (hdr.n_total != n_total) return error.CkptShapeMismatch;

        const raw_w = try gpa.alloc(f32, n_total);
        defer gpa.free(raw_w);
        if (fread(@ptrCast(raw_w.ptr), 1, n_total * @sizeOf(f32), fp) != n_total * @sizeOf(f32)) {
            return error.CkptReadWeightsFailed;
        }

        // Seek from EOF to live state `[L, M, D]` (handles both AdamW and Resolvent Adam checkpoints):
        const state_elems = l * m * d;
        const tail_bytes: c_long = -@as(c_long, @intCast(state_elems * @sizeOf(f32)));
        if (fseek(fp, tail_bytes, 2) != 0) return error.CkptSeekStatesFailed;

        const h = try gpa.alloc(f32, state_elems);
        errdefer gpa.free(h);
        if (fread(@ptrCast(h.ptr), 1, state_elems * @sizeOf(f32), fp) != state_elems * @sizeOf(f32)) {
            return error.CkptReadStatesFailed;
        }
        if (zero_h) @memset(h, 0.0);

        const E_in = try gpa.alloc(f32, len_E);
        errdefer gpa.free(E_in);
        @memcpy(E_in, raw_w[0..len_E]);

        const W_bf16 = try gpa.alloc(f32, n_decay);
        errdefer gpa.free(W_bf16);
        for (0..n_decay) |i| W_bf16[i] = roundBf16(raw_w[i]);

        const b_g = try gpa.alloc(f32, l * d);
        errdefer gpa.free(b_g);
        @memcpy(b_g, raw_w[n_decay..n_total]);

        return .{
            .D = d,
            .L = l,
            .M = m,
            .P = p,
            .is_alt_m = is_alt_m,
            .tight_2d = tight_2d,
            .quat_1d = quat_1d,
            .quat_2d = quat_2d,
            .opt_step = hdr.opt_step,
            .E_in = E_in,
            .W_bf16 = W_bf16,
            .b_g = b_g,
            .h = h,
            .x = try gpa.alloc(f32, d),
            .x_n = try gpa.alloc(f32, d),
            .ug = try gpa.alloc(f32, @max(2 * d, p)),
            .h_q = try gpa.alloc(f32, d),
            .a_buf = try gpa.alloc(f32, m),
            .q_buf = try gpa.alloc(f32, m),
            .k_buf = try gpa.alloc(f32, d),
            .y_buf = try gpa.alloc(f32, d),
            .base_W_in = base_W_in,
            .base_W_out = base_W_out,
            .len_W_in = len_W_in,
            .len_W_out = len_W_out,
        };
    }

    fn deinit(self: *LivingEntityCpu, gpa: std.mem.Allocator) void {
        gpa.free(self.E_in);
        gpa.free(self.W_bf16);
        gpa.free(self.b_g);
        gpa.free(self.h);
        gpa.free(self.x);
        gpa.free(self.x_n);
        gpa.free(self.ug);
        gpa.free(self.h_q);
        gpa.free(self.a_buf);
        gpa.free(self.q_buf);
        gpa.free(self.k_buf);
        gpa.free(self.y_buf);
    }

    inline fn rmsNormBf16(src: []const f32, dst: []f32) void {
        var sq: f32 = 0.0;
        for (src) |v| sq = @mulAdd(f32, v, v, sq);
        const inv_d = 1.0 / @as(f32, @floatFromInt(src.len));
        const rstd = 1.0 / @sqrt(sq * inv_d + 1.0e-6);
        for (src, dst) |v, *o| o.* = roundBf16(v * rstd);
    }

    inline fn dotSimd(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len and (a.len % 8) == 0);
        var acc0: @Vector(8, f32) = @splat(0.0);
        var acc1: @Vector(8, f32) = @splat(0.0);
        var i: usize = 0;
        while (i + 16 <= a.len) : (i += 16) {
            const va0: @Vector(8, f32) = a[i..][0..8].*;
            const vb0: @Vector(8, f32) = b[i..][0..8].*;
            const va1: @Vector(8, f32) = a[i + 8 ..][0..8].*;
            const vb1: @Vector(8, f32) = b[i + 8 ..][0..8].*;
            acc0 = @mulAdd(@Vector(8, f32), va0, vb0, acc0);
            acc1 = @mulAdd(@Vector(8, f32), va1, vb1, acc1);
        }
        while (i < a.len) : (i += 8) {
            const va: @Vector(8, f32) = a[i..][0..8].*;
            const vb: @Vector(8, f32) = b[i..][0..8].*;
            acc0 = @mulAdd(@Vector(8, f32), va, vb, acc0);
        }
        return @reduce(.Add, acc0 + acc1);
    }

    /// The Entire `7`-Line Living Resolvent Mind (`1` incoming byte -> `scores[256]`):
    fn stepByte(self: *LivingEntityCpu, byte: u8, scores_out: *[256]f32) void {
        const d = self.D;

        // Line 1: `var x = E[byte];`
        @memcpy(self.x, self.E_in[@as(usize, byte) * d ..][0..d]);

        // Line 2: `for (layers) |*L|`
        var win_off: usize = self.base_W_in;
        for (0..self.L) |l| {
            const is_1d = !self.is_alt_m or (l & 1) == 0;
            const win_rows: usize = if (is_1d) 2 * d else self.P;
            const W_in = self.W_bf16[win_off .. win_off + win_rows * d];
            win_off += win_rows * d;
            const W_out = self.W_bf16[self.base_W_out + l * self.len_W_out ..][0..self.len_W_out];
            const bg = self.b_g[l * d ..][0..d];

            // Line 3: `const x_n = rmsNorm(x);`
            rmsNormBf16(self.x, self.x_n);

            if (is_1d) {
                const h_l = self.h[l * self.M * d ..][0..d];
                // Line 4: `const u, const g_raw = matVecSplit(L.W_in, x_n);`
                for (0..2 * d) |r| {
                    self.ug[r] = dotSimd(W_in[r * d ..][0..d], self.x_n);
                }
                if (self.quat_1d) {
                    const qd = d >> 2;
                    for (0..qd) |k| {
                        const ur = self.ug[4 * k];
                        const ux = self.ug[4 * k + 1];
                        const uy = self.ug[4 * k + 2];
                        const uz = self.ug[4 * k + 3];
                        const g = self.ug[d + k] + bg[k];
                        const wx = self.ug[d + qd + k] + bg[qd + k];
                        const wy = self.ug[d + 2 * qd + k] + bg[2 * qd + k];
                        const wz = self.ug[d + 3 * qd + k] + bg[3 * qd + k];
                        const p_v = 1.0 + g * g;
                        const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * p_v * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;
                        const omr = 1.0 - mr;
                        const omx = -mx;
                        const omy = -my;
                        const omz = -mz;
                        const hr = h_l[4 * k];
                        const hx = h_l[4 * k + 1];
                        const hy = h_l[4 * k + 2];
                        const hz = h_l[4 * k + 3];
                        const nr = (mr * hr - mx * hx - my * hy - mz * hz) + (omr * ur - omx * ux - omy * uy - omz * uz);
                        const nx = (mr * hx + mx * hr + my * hz - mz * hy) + (omr * ux + omx * ur + omy * uz - omz * uy);
                        const ny = (mr * hy - mx * hz + my * hr + mz * hx) + (omr * uy - omx * uz + omy * ur + omz * ux);
                        const nz = (mr * hz + mx * hy - my * hx + mz * hr) + (omr * uz + omx * uy - omy * ux + omz * ur);
                        h_l[4 * k] = nr;
                        h_l[4 * k + 1] = nx;
                        h_l[4 * k + 2] = ny;
                        h_l[4 * k + 3] = nz;
                        self.h_q[4 * k] = roundBf16(nr);
                        self.h_q[4 * k + 1] = roundBf16(nx);
                        self.h_q[4 * k + 2] = roundBf16(ny);
                        self.h_q[4 * k + 3] = roundBf16(nz);
                    }
                } else {
                    // Line 5: `const g = g_raw + L.b_g; L.h = ((1 - g*g)*L.h + 2*g*g*u) / (1 + g*g);`
                    for (0..d) |i| {
                        const u = self.ug[i];
                        const g = self.ug[d + i] + bg[i];
                        const g2 = g * g;
                        const h_new = ((1.0 - g2) * h_l[i] + 2.0 * g2 * u) / (1.0 + g2);
                        h_l[i] = h_new;
                        self.h_q[i] = roundBf16(h_new);
                    }
                }
            } else {
                const m = self.M;
                const H_l = self.h[l * m * d ..][0 .. m * d];
                const rows_active = d + 2 * m + (if (self.quat_2d) @as(usize, 4) else @as(usize, 1));
                for (0..rows_active) |r| {
                    self.ug[r] = dotSimd(W_in[r * d ..][0..d], self.x_n);
                }
                var a_sq: f32 = 0.0;
                var q_sq: f32 = 0.0;
                for (0..m) |mi| {
                    const av = self.ug[d + mi];
                    const qv = self.ug[d + m + mi];
                    a_sq = @mulAdd(f32, av, av, a_sq);
                    q_sq = @mulAdd(f32, qv, qv, q_sq);
                }
                const a_rstd = 1.0 / @sqrt(a_sq + 1.0e-6);
                const q_rstd = 1.0 / @sqrt(q_sq + 1.0e-6);
                for (0..m) |mi| {
                    self.a_buf[mi] = self.ug[d + mi] * a_rstd;
                    self.q_buf[mi] = self.ug[d + m + mi] * q_rstd;
                }

                @memset(self.k_buf, 0.0);
                for (0..m) |mi| {
                    const am: @Vector(8, f32) = @splat(self.a_buf[mi]);
                    const row = H_l[mi * d ..][0..d];
                    var j: usize = 0;
                    while (j < d) : (j += 8) {
                        const kv: @Vector(8, f32) = self.k_buf[j..][0..8].*;
                        const hv: @Vector(8, f32) = row[j..][0..8].*;
                        self.k_buf[j..][0..8].* = @mulAdd(@Vector(8, f32), am, hv, kv);
                    }
                }
                @memset(self.y_buf, 0.0);
                if (self.quat_2d) {
                    const g = self.ug[d + 2 * m] + bg[0];
                    const wx = self.ug[d + 2 * m + 1] + bg[1];
                    const wy = self.ug[d + 2 * m + 2] + bg[2];
                    const wz = self.ug[d + 2 * m + 3] + bg[3];
                    const p_v = 1.0 + g * g;
                    const inv = 1.0 / (p_v * p_v + wx * wx + wy * wy + wz * wz);
                    const br = 2.0 - 2.0 * p_v * inv;
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;
                    const qd = d >> 2;
                    // Precompute dlt = qMul(bt, u - kv) into self.h_q temporarily
                    for (0..qd) |k| {
                        const er = self.ug[4 * k] - self.k_buf[4 * k];
                        const ex = self.ug[4 * k + 1] - self.k_buf[4 * k + 1];
                        const ey = self.ug[4 * k + 2] - self.k_buf[4 * k + 2];
                        const ez = self.ug[4 * k + 3] - self.k_buf[4 * k + 3];
                        self.h_q[4 * k] = br * er - bx * ex - by * ey - bz * ez;
                        self.h_q[4 * k + 1] = br * ex + bx * er + by * ez - bz * ey;
                        self.h_q[4 * k + 2] = br * ey - bx * ez + by * er + bz * ex;
                        self.h_q[4 * k + 3] = br * ez + bx * ey - by * ex + bz * er;
                    }
                    for (0..m) |mi| {
                        const am: @Vector(8, f32) = @splat(self.a_buf[mi]);
                        const qm: @Vector(8, f32) = @splat(self.q_buf[mi]);
                        const row = H_l[mi * d ..][0..d];
                        var j: usize = 0;
                        while (j < d) : (j += 8) {
                            const dv: @Vector(8, f32) = self.h_q[j..][0..8].*;
                            const hv: @Vector(8, f32) = row[j..][0..8].*;
                            const h_new = @mulAdd(@Vector(8, f32), am, dv, hv);
                            row[j..][0..8].* = h_new;
                            const yv: @Vector(8, f32) = self.y_buf[j..][0..8].*;
                            self.y_buf[j..][0..8].* = @mulAdd(@Vector(8, f32), qm, h_new, yv);
                        }
                    }
                } else {
                    const g = self.ug[d + 2 * m] + bg[0];
                    const g2 = g * g;
                    const beta = (2.0 * g2) / (1.0 + g2);
                    for (0..m) |mi| {
                        const ba: @Vector(8, f32) = @splat(beta * self.a_buf[mi]);
                        const qm: @Vector(8, f32) = @splat(self.q_buf[mi]);
                        const row = H_l[mi * d ..][0..d];
                        var j: usize = 0;
                        while (j < d) : (j += 8) {
                            const uv: @Vector(8, f32) = self.ug[j..][0..8].*;
                            const kv: @Vector(8, f32) = self.k_buf[j..][0..8].*;
                            const hv: @Vector(8, f32) = row[j..][0..8].*;
                            const h_new = @mulAdd(@Vector(8, f32), ba, uv - kv, hv);
                            row[j..][0..8].* = h_new;
                            const yv: @Vector(8, f32) = self.y_buf[j..][0..8].*;
                            self.y_buf[j..][0..8].* = @mulAdd(@Vector(8, f32), qm, h_new, yv);
                        }
                    }
                }
                for (0..d) |i| self.h_q[i] = roundBf16(self.y_buf[i]);
            }

            // Line 6: `x = x + matVec(L.W_out, L.h);`
            for (0..d) |r| {
                self.x[r] += dotSimd(W_out[r * d ..][0..d], self.h_q);
            }
        }

        // Line 7: `const scores = matVec(E, rmsNorm(x));`
        rmsNormBf16(self.x, self.x_n);
        for (0..256) |v| {
            scores_out[v] = dotSimd(self.W_bf16[v * d ..][0..d], self.x_n);
        }
    }
};

/// The `+1` Voice Line: sample `1` byte (`0..255`) from `Softmax(scores / temp)` (`temp <= 0` => greedy `argmax`).
fn sampleSoftmaxByte(scores: *const [256]f32, temp: f32, top_p: f32, rng: std.Random) u8 {
    if (temp <= 1.0e-5) {
        var best_idx: u8 = 0;
        var best_val: f32 = scores[0];
        for (1..256) |i| {
            if (scores[i] > best_val) {
                best_val = scores[i];
                best_idx = @intCast(i);
            }
        }
        return best_idx;
    }

    const inv_t: f64 = 1.0 / @as(f64, temp);
    var m: f64 = @as(f64, scores[0]) * inv_t;
    for (1..256) |i| m = @max(m, @as(f64, scores[i]) * inv_t);

    var probs: [256]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..256) |i| {
        const p = @exp(@as(f64, scores[i]) * inv_t - m);
        probs[i] = p;
        sum += p;
    }
    const inv_sum = 1.0 / sum;
    for (&probs) |*p| p.* *= inv_sum;

    // Optional nucleus (`top_p < 1.0`) cutoff; when `top_p == 1.0` (default), pure unmodified Softmax!
    if (top_p > 0.0 and top_p < 0.9999) {
        var order: [256]u8 = undefined;
        for (0..256) |i| order[i] = @intCast(i);
        std.mem.sort(u8, &order, probs, struct {
            fn gt(pr: [256]f64, a: u8, b: u8) bool {
                return pr[a] > pr[b];
            }
        }.gt);
        var cum: f64 = 0.0;
        var keep_sum: f64 = 0.0;
        var cut = false;
        for (order) |idx| {
            if (cut) {
                probs[idx] = 0.0;
            } else {
                cum += probs[idx];
                keep_sum += probs[idx];
                if (cum >= @as(f64, top_p)) cut = true;
            }
        }
        if (keep_sum > 0.0) {
            for (&probs) |*p| p.* /= keep_sum;
        }
    }

    const r = rng.float(f64);
    var cdf: f64 = 0.0;
    for (0..256) |i| {
        cdf += probs[i];
        if (r <= cdf) return @intCast(i);
    }
    return 255;
}

fn writeStdout(bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(1, bytes[off..].ptr, bytes.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

pub fn main(init: std.process.Init) !void {
    var gpa_impl: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa_impl.deinit();
    const gpa = gpa_impl.allocator();

    var ckpt_path: []const u8 = "checkpoints/v6_d256_l4_1state_chronicle/latest.v6ckpt";
    var prompt_opt: ?[]const u8 = null;
    var gen_bytes: usize = 320;
    var temp: f32 = 0.75;
    var top_p: f32 = 1.0;
    var seed: u64 = 0x2026_1211;
    var zero_h = false;
    var quat_1d = false;
    var quat_2d = false;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt_opt = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--bytes")) {
            gen_bytes = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--temp")) {
            temp = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            top_p = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 0);
        } else if (std.mem.eql(u8, arg, "--zero-h")) {
            zero_h = true;
        } else if (std.mem.eql(u8, arg, "--quat-1d")) {
            quat_1d = true;
        } else if (std.mem.eql(u8, arg, "--quat-2d")) {
            quat_2d = true;
        } else if (std.mem.eql(u8, arg, "--hxh")) {
            quat_1d = true;
            quat_2d = true;
        } else {
            std.debug.print("Unknown arg: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }

    var entity = try LivingEntityCpu.loadReadOnly(gpa, ckpt_path, zero_h, quat_1d, quat_2d);
    defer entity.deinit(gpa);

    var h_l2: f64 = 0.0;
    for (entity.h) |hv| h_l2 += @as(f64, hv) * @as(f64, hv);
    h_l2 = @sqrt(h_l2);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var scores: [256]f32 = undefined;

    if (prompt_opt) |prompt| {
        std.debug.print(
            "[RESOLVENT VOICE] Loaded {s} (read-only, 0 GPU) | {s} D={d} L={d} M={d} | step={d} | ||H||={d:.3} | temp={d:.2}\n",
            .{ ckpt_path, if (entity.is_alt_m) "Alt(M=1->M)" else "1D", entity.D, entity.L, entity.M, entity.opt_step, h_l2, temp },
        );
        const t0 = monotonicNowNs();
        const feed = if (prompt.len > 0) prompt else "\n";
        if (prompt.len > 0) writeStdout(prompt);
        for (feed) |b| entity.stepByte(b, &scores);

        for (0..gen_bytes) |_| {
            const out_b = sampleSoftmaxByte(&scores, temp, top_p, rng);
            const one = [1]u8{out_b};
            writeStdout(&one);
            entity.stepByte(out_b, &scores);
        }
        writeStdout("\n");
        const dt_s = @max(1.0e-9, @as(f64, @floatFromInt(monotonicNowNs() - t0)) * 1.0e-9);
        const cps = @as(f64, @floatFromInt(feed.len + gen_bytes)) / dt_s;
        std.debug.print("[VOICE STATS] {d} bytes in {d:.2} ms ({d:.0} bytes/sec on CPU)\n", .{ feed.len + gen_bytes, dt_s * 1000.0, cps });
        return;
    }

    // Interactive live byte-wire REPL (`stdin -> E[byte]`, `Softmax(scores) -> stdout`, continuous `L.h`!):
    std.debug.print(
        "[RESOLVENT INTERACTIVE VOICE] {s} (read-only, 0 GPU) | {s} D={d} L={d} M={d} | ||H||={d:.3} | temp={d:.2}\n" ++
            "Type anything + Enter (Ctrl-D to exit). Continuous state persists across every turn.\n\n",
        .{ ckpt_path, if (entity.is_alt_m) "Alt(M=1->M)" else "1D", entity.D, entity.L, entity.M, h_l2, temp },
    );
    var in_buf: [4096]u8 = undefined;
    while (true) {
        writeStdout("\nyou> ");
        const n_read = read(0, &in_buf, in_buf.len);
        if (n_read <= 0) break;
        const slice = in_buf[0..@intCast(n_read)];
        for (slice) |b| entity.stepByte(b, &scores);

        writeStdout("entity> ");
        for (0..gen_bytes) |_| {
            const out_b = sampleSoftmaxByte(&scores, temp, top_p, rng);
            const one = [1]u8{out_b};
            writeStdout(&one);
            entity.stepByte(out_b, &scores);
        }
        writeStdout("\n");
    }
}
