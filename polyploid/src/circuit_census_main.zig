//! Pure-Zig Zero-GPU Exhaustive White-Box Circuit Census (`src/circuit_census_main.zig`).
//!
//! Read-only on any `RTRANCKP` v2 `.v6ckpt` (`H x H`).
//! Produces a deterministic, verifiable circuit count across 4 orthogonal mechanistic scans:
//!   1. Exhaustive L0 Exact Group-Inverse Rotor Pairs (cos <= -0.90, ||w|| >= 0.5)
//!   2. Exhaustive L0 Non-Abelian Lie-Bracket Commutators (||w_a x w_b|| >= 2.0, sin >= 0.70)
//!   3. Exhaustive Single-Rotor Causal Knockout Sweep (ALL D/4 L0 rotors individually zeroed)
//!   4. Full Layer-by-Layer Knockout + 2D Householder Organ Anatomy + 12 Behavioral Invariants

const std = @import("std");

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fclose(stream: *std.c.FILE) c_int;

const CkptHeader = extern struct {
    magic: [8]u8,
    version: u32,
    D: u32,
    L: u32,
    M: u32,
    opt_step: u64,
    n_total: u64,
};

inline fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% (0x7fff + lsb)) & 0xffff_0000);
}

inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        acc0 = @mulAdd(@Vector(8, f32), a[i..][0..8].*, b[i..][0..8].*, acc0);
        acc1 = @mulAdd(@Vector(8, f32), a[i + 8 ..][0..8].*, b[i + 8 ..][0..8].*, acc1);
    }
    while (i + 8 <= a.len) : (i += 8) {
        acc0 = @mulAdd(@Vector(8, f32), a[i..][0..8].*, b[i..][0..8].*, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) sum = @mulAdd(f32, a[i], b[i], sum);
    return sum;
}

inline fn rmsNorm(src: []const f32, dst: []f32, bf16: bool) void {
    var sq: f32 = 0.0;
    for (src) |v| sq = @mulAdd(f32, v, v, sq);
    const rstd = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(src.len)) + 1.0e-6);
    if (bf16) {
        for (src, dst) |v, *o| o.* = roundBf16(v * rstd);
    } else {
        for (src, dst) |v, *o| o.* = v * rstd;
    }
}

const HxhCensus = struct {
    D: usize,
    L: usize,
    M: usize,
    P: usize,
    opt_step: u64,
    base_W_in: usize,
    base_W_out: usize,
    E_in: []f32,
    W: []f32,
    b_g: []f32,
    h: []f32,
    x: []f32,
    x_n: []f32,
    ug: []f32,
    h_q: []f32,
    a_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    y_buf: []f32,
    x_before_last: []f32,

    // Surgical knockout hooks
    ko_1d_layer: ?usize = null,
    ko_1d_rotor: ?usize = null,
    ko_2d_layer: ?usize = null,
    ko_2d_slot: ?usize = null,
    ko_layer: ?usize = null,

    // Per-2D-layer telemetry accumulators
    cos_aq_sum: []f64,
    cos_aq_cnt: []usize,

    fn load(gpa: std.mem.Allocator, ckpt_path: []const u8) !HxhCensus {
        var pbuf: [512]u8 = undefined;
        const ps = try std.fmt.bufPrint(&pbuf, "{s}\x00", .{ckpt_path});
        const fp = fopen(@ptrCast(ps.ptr), "rb") orelse return error.CkptOpenFailed;
        defer _ = fclose(fp);

        var hdr: CkptHeader = undefined;
        if (fread(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptReadFailed;
        if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or hdr.version != 2) return error.BadCkptMagic;

        const d: usize = hdr.D;
        const l: usize = hdr.L;
        const m: usize = hdr.M;
        const len_E = 256 * d;
        const p_pad = @max(2 * d, ((d + 2 * m + 8 + d - 1) / d) * d);
        const p_tight = d + ((2 * m + 4 + 15) / 16) * 16;
        var sum_pad: usize = 0;
        var sum_tight: usize = 0;
        for (0..l) |li| {
            const is_1d = (li & 1) == 0;
            sum_pad += (if (is_1d) 2 * d else p_pad) * d;
            sum_tight += (if (is_1d) 2 * d else p_tight) * d;
        }
        const n_pad = len_E + sum_pad + l * d * d + l * d;
        const n_tight = len_E + sum_tight + l * d * d + l * d;
        const tight = (hdr.n_total == n_tight and n_tight != n_pad);
        const p = if (tight) p_tight else p_pad;
        const sum_win = if (tight) sum_tight else sum_pad;
        const base_W_out = len_E + sum_win;
        const n_decay = base_W_out + l * d * d;
        const n_total = n_decay + l * d;
        if (hdr.n_total != n_total) return error.CkptShapeMismatch;

        const raw = try gpa.alloc(f32, n_total);
        defer gpa.free(raw);
        if (fread(@ptrCast(raw.ptr), 1, n_total * @sizeOf(f32), fp) != n_total * @sizeOf(f32)) return error.CkptReadWeightsFailed;

        const E_in = try gpa.alloc(f32, len_E);
        @memcpy(E_in, raw[0..len_E]);
        const W = try gpa.alloc(f32, n_decay);
        for (0..n_decay) |i| W[i] = roundBf16(raw[i]);
        const b_g = try gpa.alloc(f32, l * d);
        @memcpy(b_g, raw[n_decay..n_total]);

        const h = try gpa.alloc(f32, l * m * d);
        @memset(h, 0.0);
        const cos_aq_sum = try gpa.alloc(f64, l);
        const cos_aq_cnt = try gpa.alloc(usize, l);
        @memset(cos_aq_sum, 0.0);
        @memset(cos_aq_cnt, 0);

        return .{
            .D = d,
            .L = l,
            .M = m,
            .P = p,
            .opt_step = hdr.opt_step,
            .base_W_in = len_E,
            .base_W_out = base_W_out,
            .E_in = E_in,
            .W = W,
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
            .x_before_last = try gpa.alloc(f32, d),
            .cos_aq_sum = cos_aq_sum,
            .cos_aq_cnt = cos_aq_cnt,
        };
    }

    fn deinit(self: *HxhCensus, gpa: std.mem.Allocator) void {
        gpa.free(self.E_in);
        gpa.free(self.W);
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
        gpa.free(self.x_before_last);
        gpa.free(self.cos_aq_sum);
        gpa.free(self.cos_aq_cnt);
    }

    fn resetH(self: *HxhCensus) void {
        @memset(self.h, 0.0);
        @memset(self.cos_aq_sum, 0.0);
        @memset(self.cos_aq_cnt, 0);
    }

    fn stepByte(self: *HxhCensus, byte: u8, logits_out: *[256]f32) void {
        const d = self.D;
        const m = self.M;
        @memcpy(self.x, self.E_in[@as(usize, byte) * d ..][0..d]);
        var win_off = self.base_W_in;
        for (0..self.L) |l| {
            if (l + 1 == self.L) @memcpy(self.x_before_last, self.x);
            const is_1d = (l & 1) == 0;
            const win_rows: usize = if (is_1d) 2 * d else self.P;
            const W_in = self.W[win_off .. win_off + win_rows * d];
            win_off += win_rows * d;
            const W_out = self.W[self.base_W_out + l * d * d ..][0 .. d * d];
            const bg = self.b_g[l * d ..][0..d];

            if (self.ko_layer != null and self.ko_layer.? == l) continue;

            rmsNorm(self.x, self.x_n, true);
            if (is_1d) {
                const h_l = self.h[l * m * d ..][0..d];
                for (0..2 * d) |r| self.ug[r] = dotSimd(W_in[r * d ..][0..d], self.x_n);
                const qd = d >> 2;
                for (0..qd) |k| {
                    const ur = self.ug[4 * k];
                    const ux = self.ug[4 * k + 1];
                    const uy = self.ug[4 * k + 2];
                    const uz = self.ug[4 * k + 3];
                    const g = self.ug[d + k] + bg[k];
                    const zero_w = (self.ko_1d_layer != null and self.ko_1d_layer.? == l and self.ko_1d_rotor != null and self.ko_1d_rotor.? == k);
                    const wx: f32 = if (zero_w) 0.0 else self.ug[d + qd + k] + bg[qd + k];
                    const wy: f32 = if (zero_w) 0.0 else self.ug[d + 2 * qd + k] + bg[2 * qd + k];
                    const wz: f32 = if (zero_w) 0.0 else self.ug[d + 3 * qd + k] + bg[3 * qd + k];
                    const pv = 1.0 + g * g;
                    const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                    const mr = 2.0 * pv * inv - 1.0;
                    const mx = -2.0 * wx * inv;
                    const my = -2.0 * wy * inv;
                    const mz = -2.0 * wz * inv;
                    const omr = 1.0 - mr;
                    const hr = h_l[4 * k];
                    const hx = h_l[4 * k + 1];
                    const hy = h_l[4 * k + 2];
                    const hz = h_l[4 * k + 3];
                    const nr = (mr * hr - mx * hx - my * hy - mz * hz) + (omr * ur + mx * ux + my * uy + mz * uz);
                    const nx = (mr * hx + mx * hr + my * hz - mz * hy) + (omr * ux - mx * ur - my * uz + mz * uy);
                    const ny = (mr * hy - mx * hz + my * hr + mz * hx) + (omr * uy + mx * uz - my * ur - mz * ux);
                    const nz = (mr * hz + mx * hy - my * hx + mz * hr) + (omr * uz - mx * uy + my * ux - mz * ur);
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
                const H_l = self.h[l * m * d ..][0 .. m * d];
                const rows_act = d + 2 * m + 4;
                for (0..rows_act) |r| self.ug[r] = dotSimd(W_in[r * d ..][0..d], self.x_n);
                var a_sq: f32 = 0.0;
                var q_sq: f32 = 0.0;
                for (0..m) |mi| {
                    a_sq = @mulAdd(f32, self.ug[d + mi], self.ug[d + mi], a_sq);
                    q_sq = @mulAdd(f32, self.ug[d + m + mi], self.ug[d + m + mi], q_sq);
                }
                const a_rs = 1.0 / @sqrt(a_sq + 1.0e-6);
                const q_rs = 1.0 / @sqrt(q_sq + 1.0e-6);
                const ko_slot_active = (self.ko_2d_layer != null and self.ko_2d_layer.? == l and self.ko_2d_slot != null);
                var aq_dot: f32 = 0.0;
                for (0..m) |mi| {
                    if (ko_slot_active and self.ko_2d_slot.? == mi) {
                        self.a_buf[mi] = 0.0;
                        self.q_buf[mi] = 0.0;
                    } else {
                        self.a_buf[mi] = self.ug[d + mi] * a_rs;
                        self.q_buf[mi] = self.ug[d + m + mi] * q_rs;
                    }
                    aq_dot += self.a_buf[mi] * self.q_buf[mi];
                }
                self.cos_aq_sum[l] += @as(f64, aq_dot);
                self.cos_aq_cnt[l] += 1;

                @memset(self.k_buf, 0.0);
                for (0..m) |mi| {
                    const am: @Vector(8, f32) = @splat(self.a_buf[mi]);
                    const row = H_l[mi * d ..][0..d];
                    var j: usize = 0;
                    while (j < d) : (j += 8) {
                        self.k_buf[j..][0..8].* = @mulAdd(@Vector(8, f32), am, row[j..][0..8].*, self.k_buf[j..][0..8].*);
                    }
                }
                const g = self.ug[d + 2 * m] + bg[0];
                const wx = self.ug[d + 2 * m + 1] + bg[1];
                const wy = self.ug[d + 2 * m + 2] + bg[2];
                const wz = self.ug[d + 2 * m + 3] + bg[3];
                const pv = 1.0 + g * g;
                const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                const br = 2.0 - 2.0 * pv * inv;
                const bx = 2.0 * wx * inv;
                const by = 2.0 * wy * inv;
                const bz = 2.0 * wz * inv;
                const qd = d >> 2;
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
                @memset(self.y_buf, 0.0);
                for (0..m) |mi| {
                    const am: @Vector(8, f32) = @splat(self.a_buf[mi]);
                    const qm: @Vector(8, f32) = @splat(self.q_buf[mi]);
                    const row = H_l[mi * d ..][0..d];
                    var j: usize = 0;
                    while (j < d) : (j += 8) {
                        const nr = @mulAdd(@Vector(8, f32), am, self.h_q[j..][0..8].*, row[j..][0..8].*);
                        row[j..][0..8].* = nr;
                        self.y_buf[j..][0..8].* = @mulAdd(@Vector(8, f32), qm, nr, self.y_buf[j..][0..8].*);
                    }
                }
                for (0..d) |j| self.h_q[j] = roundBf16(self.y_buf[j]);
            }
            for (0..d) |r| self.x[r] += dotSimd(W_out[r * d ..][0..d], self.h_q);
        }
        rmsNorm(self.x, self.x_n, true);
        for (0..256) |v| logits_out[v] = dotSimd(self.W[v * d ..][0..d], self.x_n);
    }

    fn evalBpb(self: *HxhCensus, data: []const u8) f64 {
        self.resetH();
        var logits: [256]f32 = undefined;
        var nll: f64 = 0.0;
        for (0..data.len - 1) |t| {
            self.stepByte(data[t], &logits);
            var max_l = logits[0];
            for (logits[1..]) |v| if (v > max_l) {
                max_l = v;
            };
            var sum_e: f64 = 0.0;
            for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
            nll += -(@as(f64, logits[data[t + 1]] - max_l) - @log(sum_e));
        }
        return nll / (@as(f64, @floatFromInt(data.len - 1)) * std.math.ln2);
    }

    fn probsAt(self: *HxhCensus, prompt: []const u8, probs_out: *[256]f32, probs_l6_out: ?*[256]f32) void {
        self.resetH();
        var logits: [256]f32 = undefined;
        for (prompt) |b| self.stepByte(b, &logits);
        softmaxInto(&logits, probs_out);
        if (probs_l6_out) |pl6| {
            var l6_logits: [256]f32 = undefined;
            rmsNorm(self.x_before_last, self.x_n, true);
            for (0..256) |v| l6_logits[v] = dotSimd(self.W[v * self.D ..][0..self.D], self.x_n);
            softmaxInto(&l6_logits, pl6);
        }
    }
};

fn softmaxInto(logits: *const [256]f32, probs: *[256]f32) void {
    var max_l = logits[0];
    for (logits[1..]) |v| if (v > max_l) {
        max_l = v;
    };
    var sum_e: f64 = 0.0;
    for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
    for (0..256) |i| probs[i] = @floatCast(@exp(@as(f64, logits[i] - max_l)) / sum_e);
}

fn norm3(v: [3]f32) f32 {
    return @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var ckpt_path: []const u8 = "";
    var all_layers: bool = false;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--all-layers")) {
            all_layers = true;
        }
    }
    if (ckpt_path.len == 0) {
        std.debug.print("Usage: resolvent-circuit-census --ckpt <latest.v6ckpt> [--all-layers]\n", .{});
        return;
    }

    var mod = try HxhCensus.load(gpa, ckpt_path);
    defer mod.deinit(gpa);

    const d = mod.D;
    const qd = d >> 2;
    std.debug.print(
        "========================================================================\n" ++
            "RESOLVENT EXHAUSTIVE WHITE-BOX CIRCUIT CENSUS (0 GPU, Read-Only)\n" ++
            "Ckpt: {s}\n" ++
            "Arch: D={d} L={d} M={d} ({d} L0 rotors, {d} total 1D rotors, {d} 2D organs) | step={d}\n" ++
            "========================================================================\n",
        .{ ckpt_path, d, mod.L, mod.M, qd, (mod.L / 2) * qd, mod.L / 2, mod.opt_step },
    );

    // Precompute L0 omega[256][qd][3] for every ASCII byte
    const W0 = mod.W[mod.base_W_in .. mod.base_W_in + 2 * d * d];
    const bg0 = mod.b_g[0..d];
    const omegas = try gpa.alloc([3]f32, 256 * qd);
    defer gpa.free(omegas);
    for (0..256) |ch| {
        rmsNorm(mod.E_in[ch * d ..][0..d], mod.x_n, false);
        for (0..qd) |k| {
            omegas[ch * qd + k] = .{
                dotSimd(W0[(d + qd + k) * d ..][0..d], mod.x_n) + bg0[qd + k],
                dotSimd(W0[(d + 2 * qd + k) * d ..][0..d], mod.x_n) + bg0[2 * qd + k],
                dotSimd(W0[(d + 3 * qd + k) * d ..][0..d], mod.x_n) + bg0[3 * qd + k],
            };
        }
    }

    // CENSUS 1: Exhaustive L0 Group-Inverse Rotor Pairs
    std.debug.print("\n[CENSUS 1] L0 Exact Group-Inverse Rotor Circuits (cos <= -0.90, ||w|| >= 0.5)\n", .{});
    const Pair = struct { a: u8, b: u8, name: []const u8 };
    const inv_pairs = [_]Pair{
        .{ .a = '(', .b = ')', .name = "( vs )" },
        .{ .a = '{', .b = '}', .name = "{ vs }" },
        .{ .a = '[', .b = ']', .name = "[ vs ]" },
        .{ .a = '<', .b = '>', .name = "< vs >" },
        .{ .a = '0', .b = '1', .name = "0 vs 1" },
        .{ .a = '+', .b = '-', .name = "+ vs -" },
        .{ .a = '\'', .b = '"', .name = "' vs \"" },
        .{ .a = '/', .b = '\\', .name = "/ vs \\" },
        .{ .a = ' ', .b = '\n', .name = "SP vs NL" },
        .{ .a = '\t', .b = ' ', .name = "TAB vs SP" },
        .{ .a = ';', .b = ',', .name = "; vs ," },
        .{ .a = 'T', .b = 'F', .name = "T vs F" },
        .{ .a = 't', .b = 'f', .name = "t vs f" },
        .{ .a = 'a', .b = 'A', .name = "a vs A" },
        .{ .a = 'y', .b = 'n', .name = "y vs n" },
    };
    var inv_verified: usize = 0;
    const inv_rotor_used = try gpa.alloc(bool, qd);
    defer gpa.free(inv_rotor_used);
    @memset(inv_rotor_used, false);
    for (inv_pairs) |pr| {
        var best_cos: f32 = 1.0;
        var best_k: usize = 0;
        var hits: usize = 0;
        for (0..qd) |k| {
            const wa = omegas[@as(usize, pr.a) * qd + k];
            const wb = omegas[@as(usize, pr.b) * qd + k];
            const na = norm3(wa);
            const nb = norm3(wb);
            if (na < 0.5 or nb < 0.5) continue;
            const c = (wa[0] * wb[0] + wa[1] * wb[1] + wa[2] * wb[2]) / (na * nb);
            if (c <= -0.90) {
                hits += 1;
                inv_rotor_used[k] = true;
            }
            if (c < best_cos) {
                best_cos = c;
                best_k = k;
            }
        }
        if (hits > 0) {
            inv_verified += 1;
            std.debug.print("  [PASS] {s:9} | peak cos={d:.4} (q{d:3}) | {d} rotors <= -0.90\n", .{ pr.name, best_cos, best_k, hits });
        } else {
            std.debug.print("  [ -- ] {s:9} | peak cos={d:.4} (q{d:3})\n", .{ pr.name, best_cos, best_k });
        }
    }
    var inv_unique_rotors: usize = 0;
    for (inv_rotor_used) |u| if (u) {
        inv_unique_rotors += 1;
    };
    std.debug.print("  => Verified Inverse-Pair Circuits: {d}/{d} ({d} unique L0 rotors)\n", .{ inv_verified, inv_pairs.len, inv_unique_rotors });

    // CENSUS 2: Exhaustive L0 Non-Abelian Lie-Bracket Commutators
    std.debug.print("\n[CENSUS 2] L0 Non-Abelian Lie-Bracket Commutators (||w_a x w_b|| >= 2.0, sin >= 0.70)\n", .{});
    const comm_pairs = [_]Pair{
        .{ .a = '/', .b = '*', .name = "/* vs */" },
        .{ .a = '-', .b = '>', .name = "-> vs >-" },
        .{ .a = '!', .b = '=', .name = "!= vs =!" },
        .{ .a = '<', .b = '=', .name = "<= vs =<" },
        .{ .a = '>', .b = '=', .name = ">= vs =>" },
        .{ .a = '0', .b = 'x', .name = "0x vs x0" },
        .{ .a = '\\', .b = 'n', .name = "\\n vs n\\" },
        .{ .a = ':', .b = '=', .name = ":= vs =:" },
        .{ .a = '"', .b = '\\', .name = "\"\\ vs \\\"" },
        .{ .a = '/', .b = '\n', .name = "/NL vs NL/" },
        .{ .a = '+', .b = '=', .name = "+= vs =+" },
        .{ .a = '(', .b = ';', .name = "(; vs ;(" },
        .{ .a = '{', .b = ';', .name = "{; vs ;{" },
        .{ .a = '&', .b = '|', .name = "&| vs |&" },
    };
    var comm_verified: usize = 0;
    const comm_rotor_used = try gpa.alloc(bool, qd);
    defer gpa.free(comm_rotor_used);
    @memset(comm_rotor_used, false);
    for (comm_pairs) |pr| {
        var best_cn: f32 = 0.0;
        var best_sin: f32 = 0.0;
        var best_k: usize = 0;
        var hits: usize = 0;
        for (0..qd) |k| {
            const wa = omegas[@as(usize, pr.a) * qd + k];
            const wb = omegas[@as(usize, pr.b) * qd + k];
            const na = norm3(wa) + 1e-8;
            const nb = norm3(wb) + 1e-8;
            const cx = wa[1] * wb[2] - wa[2] * wb[1];
            const cy = wa[2] * wb[0] - wa[0] * wb[2];
            const cz = wa[0] * wb[1] - wa[1] * wb[0];
            const cn = @sqrt(cx * cx + cy * cy + cz * cz);
            const sn = cn / (na * nb);
            if (cn >= 2.0 and sn >= 0.70) {
                hits += 1;
                comm_rotor_used[k] = true;
            }
            if (cn > best_cn) {
                best_cn = cn;
                best_sin = sn;
                best_k = k;
            }
        }
        if (hits > 0) {
            comm_verified += 1;
            std.debug.print("  [PASS] {s:10} | peak ||w x w||={d:.2} (sin={d:.2}, q{d:3}) | {d} rotors\n", .{ pr.name, best_cn, best_sin, best_k, hits });
        } else {
            std.debug.print("  [ -- ] {s:10} | peak ||w x w||={d:.2} (sin={d:.2}, q{d:3})\n", .{ pr.name, best_cn, best_sin, best_k });
        }
    }
    var comm_unique_rotors: usize = 0;
    for (comm_rotor_used) |u| if (u) {
        comm_unique_rotors += 1;
    };
    std.debug.print("  => Verified Commutator Circuits: {d}/{d} ({d} unique L0 rotors)\n", .{ comm_verified, comm_pairs.len, comm_unique_rotors });

    // CENSUS 3: Exhaustive Single-Rotor Causal Knockout Sweep (ALL 256 L0 rotors!)
    std.debug.print("\n[CENSUS 3] Exhaustive Causal Single-Rotor Knockout (ALL {d} L0 rotors individually zeroed)\n", .{qd});
    const probe_slice =
        \\#include <stdio.h>
        \\/* bit-trick check */
        \\static int is_pow2(unsigned int x) {
        \\    return x != 0 && (x & (x - 1)) == 0;
        \\}
        \\int main(void) {
        \\    if (is_pow2(16) && (1 || (0 == 0))) printf("ok 2008-02-28\n");
        \\    return 0;
        \\}
        \\
    ;
    mod.ko_1d_layer = null;
    mod.ko_1d_rotor = null;
    mod.ko_2d_layer = null;
    mod.ko_2d_slot = null;
    mod.ko_layer = null;
    const base_bpb = mod.evalBpb(probe_slice);
    const RotorImp = struct { k: usize, dbpb: f64 };
    const impacts = try gpa.alloc(RotorImp, qd);
    defer gpa.free(impacts);
    var active_005: usize = 0;
    var active_010: usize = 0;
    var active_050: usize = 0;
    var sum_pos_dbpb: f64 = 0.0;
    mod.ko_1d_layer = 0;
    for (0..qd) |k| {
        mod.ko_1d_rotor = k;
        const ko_bpb = mod.evalBpb(probe_slice);
        const db = ko_bpb - base_bpb;
        impacts[k] = .{ .k = k, .dbpb = db };
        if (db >= 0.005) active_005 += 1;
        if (db >= 0.010) active_010 += 1;
        if (db >= 0.050) active_050 += 1;
        if (db > 0.0) sum_pos_dbpb += db;
    }
    mod.ko_1d_layer = null;
    mod.ko_1d_rotor = null;

    std.mem.sort(RotorImp, impacts, {}, struct {
        fn lessThan(_: void, a: RotorImp, b: RotorImp) bool {
            return a.dbpb > b.dbpb;
        }
    }.lessThan);
    std.debug.print("  Baseline BPB ({d} B probe): {d:.4} BPB\n", .{ probe_slice.len - 1, base_bpb });
    std.debug.print("  Causally Active L0 Rotors: >=+0.005 BPB: {d}/{d} | >=+0.010: {d}/{d} | >=+0.050: {d}/{d} | Sum(+dBPB)={d:.2}\n", .{
        active_005, qd, active_010, qd, active_050, qd, sum_pos_dbpb,
    });
    std.debug.print("  Top-10 Most Load-Bearing Single L0 Rotors (4 floats each):\n", .{});
    for (0..@min(@as(usize, 10), qd)) |rank| {
        const rk = impacts[rank].k;
        // Find top-3 ASCII bytes with largest ||omega|| on this rotor
        var best_ch: [3]u8 = .{ 0, 0, 0 };
        var best_n: [3]f32 = .{ 0, 0, 0 };
        for (32..127) |ch| {
            const nn = norm3(omegas[ch * qd + rk]);
            if (nn > best_n[0]) {
                best_n[2] = best_n[1];
                best_ch[2] = best_ch[1];
                best_n[1] = best_n[0];
                best_ch[1] = best_ch[0];
                best_n[0] = nn;
                best_ch[0] = @intCast(ch);
            } else if (nn > best_n[1]) {
                best_n[2] = best_n[1];
                best_ch[2] = best_ch[1];
                best_n[1] = nn;
                best_ch[1] = @intCast(ch);
            } else if (nn > best_n[2]) {
                best_n[2] = nn;
                best_ch[2] = @intCast(ch);
            }
        }
        std.debug.print("    #{d:2} q{d:3} | dBPB=+{d:.4} | peak bytes: '{c}'({d:.1}), '{c}'({d:.1}), '{c}'({d:.1})\n", .{
            rank + 1, rk, impacts[rank].dbpb, best_ch[0], best_n[0], best_ch[1], best_n[1], best_ch[2], best_n[2],
        });
    }

    // CENSUS 4: Full Layer Knockout + 2D Householder Organ Anatomy + 12 Behavioral Invariants
    std.debug.print("\n[CENSUS 4] Full Layer Knockout & 2D Organ Anatomy (L0..L{d})\n", .{mod.L - 1});
    _ = mod.evalBpb(probe_slice);
    const saved_cos = try gpa.alloc(f64, mod.L);
    defer gpa.free(saved_cos);
    const saved_hnorm = try gpa.alloc(f64, mod.L);
    defer gpa.free(saved_hnorm);
    for (0..mod.L) |l| {
        saved_cos[l] = if (mod.cos_aq_cnt[l] > 0) mod.cos_aq_sum[l] / @as(f64, @floatFromInt(mod.cos_aq_cnt[l])) else 0.0;
        var sq: f64 = 0.0;
        const h_len = if ((l & 1) == 0) d else mod.M * d;
        const sl = mod.h[l * mod.M * d ..][0..h_len];
        for (sl) |v| sq += @as(f64, v) * @as(f64, v);
        saved_hnorm[l] = @sqrt(sq);
    }
    var active_layers: usize = 0;
    for (0..mod.L) |l| {
        mod.ko_layer = l;
        const ko_bpb = mod.evalBpb(probe_slice);
        const db = ko_bpb - base_bpb;
        if (db >= 0.05) active_layers += 1;
        if ((l & 1) == 0) {
            std.debug.print("  L{d} (1D SO(3))      | KO dBPB=+{d:6.3} | ||h||={d:7.1}\n", .{ l, db, saved_hnorm[l] });
        } else {
            std.debug.print("  L{d} (2D Householder)| KO dBPB=+{d:6.3} | ||H||={d:7.1} | cos(a,q)={d:6.3}\n", .{ l, db, saved_hnorm[l], saved_cos[l] });
        }
    }
    mod.ko_layer = null;

    std.debug.print("\n[CENSUS 5] 12-Circuit Quantitative Behavioral Invariant Battery\n", .{});
    var pr: [256]f32 = undefined;
    var pr_l6: [256]f32 = undefined;
    var inv_pass: usize = 0;

    // 1. Pointer vs Int split
    mod.probsAt("int is_null(void *p) { return p == ", &pr, null);
    const p1 = (pr['N'] / @max(pr['0'], 1e-6)) >= 5.0;
    if (p1) inv_pass += 1;
    std.debug.print("  [{s}] 01. C Pointer Type-Tracker : void *p== P('N')={d:.1}% vs P('0')={d:.1}%\n", .{ if (p1) "PASS" else " -- ", pr['N'] * 100.0, pr['0'] * 100.0 });

    // 2. Kernighan bit-trick
    mod.probsAt("int is_power_of_two(unsigned int x) { return x && (x & (x - 1)) == ", &pr, null);
    const p2 = pr['0'] >= 0.50;
    if (p2) inv_pass += 1;
    std.debug.print("  [{s}] 02. Kernighan Power-of-2   : (x & (x-1)) == P('0')={d:.1}%\n", .{ if (p2) "PASS" else " -- ", pr['0'] * 100.0 });

    // 3. Bitwise parity
    mod.probsAt("int is_even(int x) { return (x & 1) == ", &pr, null);
    const p3 = pr['0'] >= 0.50;
    if (p3) inv_pass += 1;
    std.debug.print("  [{s}] 03. Bitwise Parity         : (x & 1) == P('0')={d:.1}%\n", .{ if (p3) "PASS" else " -- ", pr['0'] * 100.0 });

    // 4. L6->L7 3rd nested ')' override
    mod.probsAt("if (a && (b || (c == 1))", &pr, &pr_l6);
    const p4 = pr[')'] >= 0.50 and pr[')'] > pr_l6[')'];
    if (p4) inv_pass += 1;
    std.debug.print("  [{s}] 04. L6->L7 Paren Override  : L6={d:.1}% -> L7={d:.1}%\n", .{ if (p4) "PASS" else " -- ", pr_l6[')'] * 100.0, pr[')'] * 100.0 });

    // 5. Illegal Feb 3x suppression
    mod.probsAt("=== unix_bsd 0000000000000000000000000000000000000000 | 1999-02-", &pr, null);
    const p5 = pr['3'] < 0.005;
    if (p5) inv_pass += 1;
    std.debug.print("  [{s}] 05. Calendar Feb Legality  : illegal Feb 3x={d:.3}%\n", .{ if (p5) "PASS" else " -- ", pr['3'] * 100.0 });

    // 6. Illegal Hour >= 30 suppression
    mod.probsAt("=== unix_bsd 0000000000000000000000000000000000000000 | 1999-02-10 ", &pr, null);
    var bad_hr: f32 = 0.0;
    for ('3'..'9' + 1) |ch| bad_hr += pr[ch];
    const p6 = bad_hr < 0.01;
    if (p6) inv_pass += 1;
    std.debug.print("  [{s}] 06. 24-Hour Clock Legality : illegal Hr>=30={d:.3}%\n", .{ if (p6) "PASS" else " -- ", bad_hr * 100.0 });

    // 7. C standard header completion
    mod.probsAt("#include <std", &pr, null);
    const p_std = pr['i'] + pr['l'] + pr['d'] + pr['a'] + pr['b'];
    const p7 = p_std >= 0.80;
    if (p7) inv_pass += 1;
    std.debug.print("  [{s}] 07. C Stdlib Header Recall : #include <std -> i/l/d/a/b={d:.1}%\n", .{ if (p7) "PASS" else " -- ", p_std * 100.0 });

    // 8. main() return 0 convention
    mod.probsAt("#include <stdio.h>\nint main(void) {\n    printf(\"hi\\n\");\n    return ", &pr, null);
    const p8 = pr['0'] >= 0.50;
    if (p8) inv_pass += 1;
    std.debug.print("  [{s}] 08. POSIX Exit-0 Idiom     : main() return P('0')={d:.1}%\n", .{ if (p8) "PASS" else " -- ", pr['0'] * 100.0 });

    // 9. C NUL-terminator char literal
    mod.probsAt("while (*p != '\\", &pr, null);
    const p9 = pr['0'] >= 0.60;
    if (p9) inv_pass += 1;
    std.debug.print("  [{s}] 09. C NUL-Terminator Loop  : while (*p != '\\ -> P('0')={d:.1}%\n", .{ if (p9) "PASS" else " -- ", pr['0'] * 100.0 });

    // 10. Hexadecimal grammar constraint
    mod.probsAt("unsigned int mask = 0x", &pr, null);
    var p_hex: f32 = 0.0;
    for ('0'..'9' + 1) |ch| p_hex += pr[ch];
    for ('a'..'f' + 1) |ch| p_hex += pr[ch];
    for ('A'..'F' + 1) |ch| p_hex += pr[ch];
    const p10 = p_hex >= 0.95;
    if (p10) inv_pass += 1;
    std.debug.print("  [{s}] 10. Hexadecimal Grammar    : 0x -> [0-9a-fA-F]={d:.2}%\n", .{ if (p10) "PASS" else " -- ", p_hex * 100.0 });

    // 11. C comment close recognition
    mod.probsAt("/* end of comment *", &pr, null);
    const p11 = pr['/'] >= 0.70;
    if (p11) inv_pass += 1;
    std.debug.print("  [{s}] 11. C Block-Comment Close  : /* ... * -> P('/')={d:.1}%\n", .{ if (p11) "PASS" else " -- ", pr['/'] * 100.0 });

    // 12. Balanced printf format string
    mod.probsAt("printf(\"%d\\n\", ", &pr, null);
    const p_arg = 1.0 - pr['"'] - pr[';'];
    const p12 = p_arg >= 0.90;
    if (p12) inv_pass += 1;
    std.debug.print("  [{s}] 12. Printf Vararg Arity    : printf(\"%d\\n\", -> valid arg={d:.1}%\n", .{ if (p12) "PASS" else " -- ", p_arg * 100.0 });

    std.debug.print(
        "\n========================================================================\n" ++
            "VERIFIED CIRCUIT CENSUS SUMMARY (step={d})\n" ++
            "  1. Causally Active Single L0 SO(3) Rotors (>=+0.005 BPB) : {d} / {d}\n" ++
            "  2. Verified L0 Group-Inverse Rotor Pairs  (cos <= -0.90) : {d} / {d} ({d} rotors)\n" ++
            "  3. Verified L0 Non-Abelian Commutators    (||w x w||>=2) : {d} / {d} ({d} rotors)\n" ++
            "  4. Causally Active Full Layers            (>=+0.05 BPB)  : {d} / {d}\n" ++
            "  5. Verified Behavioral / Algorithmic Invariants          : {d} / 12\n" ++
            "========================================================================\n",
        .{
            mod.opt_step,
            active_005,
            qd,
            inv_verified,
            inv_pairs.len,
            inv_unique_rotors,
            comm_verified,
            comm_pairs.len,
            comm_unique_rotors,
            active_layers,
            mod.L,
            inv_pass,
        },
    );

    if (all_layers) {
        const multi_probe =
            \\/* 2008-02-28 14:30 */
            \\int f(void *p, int x) { return (p == NULL) ? 0 : ((x & (x - 1)) == 0); }
            \\The quick brown fox jumps over the lazy dog.
            \\
        ;
        const mb = mod.evalBpb(multi_probe);
        std.debug.print(
            "\n[CENSUS 6] EXHAUSTIVE ALL-LAYER CAUSAL SWEEP ({d} 1D rotors + {d} 2D slots = {d} units)\n" ++
                "  Multi-domain probe ({d} B: C + comment + date + English) | baseline={d:.4} BPB\n",
            .{ (mod.L / 2) * qd, (mod.L / 2) * mod.M, (mod.L / 2) * (qd + mod.M), multi_probe.len - 1, mb },
        );
        var tot_1d_002: usize = 0;
        var tot_1d_005: usize = 0;
        var tot_1d_010: usize = 0;
        var tot_2d_002: usize = 0;
        var tot_2d_005: usize = 0;
        var tot_2d_010: usize = 0;

        for (0..mod.L) |l| {
            if ((l & 1) == 0) {
                var c002: usize = 0;
                var c005: usize = 0;
                var c010: usize = 0;
                var max_d: f64 = 0.0;
                var max_k: usize = 0;
                var sum_p: f64 = 0.0;
                mod.ko_1d_layer = l;
                for (0..qd) |k| {
                    mod.ko_1d_rotor = k;
                    const db = mod.evalBpb(multi_probe) - mb;
                    if (db >= 0.002) c002 += 1;
                    if (db >= 0.005) c005 += 1;
                    if (db >= 0.010) c010 += 1;
                    if (db > 0.0) sum_p += db;
                    if (db > max_d) {
                        max_d = db;
                        max_k = k;
                    }
                }
                mod.ko_1d_layer = null;
                mod.ko_1d_rotor = null;
                tot_1d_002 += c002;
                tot_1d_005 += c005;
                tot_1d_010 += c010;
                std.debug.print("  L{d} (1D SO(3), {d} rotors) | >=+0.002: {d:3}/{d} | >=+0.005: {d:3}/{d} | >=+0.010: {d:3}/{d} | peak q{d:3} (+{d:.4}) | sum=+{d:.2}\n", .{
                    l, qd, c002, qd, c005, qd, c010, qd, max_k, max_d, sum_p,
                });
            } else {
                var c002: usize = 0;
                var c005: usize = 0;
                var c010: usize = 0;
                var max_d: f64 = 0.0;
                var max_s: usize = 0;
                var sum_p: f64 = 0.0;
                mod.ko_2d_layer = l;
                for (0..mod.M) |mi| {
                    mod.ko_2d_slot = mi;
                    const db = mod.evalBpb(multi_probe) - mb;
                    if (db >= 0.002) c002 += 1;
                    if (db >= 0.005) c005 += 1;
                    if (db >= 0.010) c010 += 1;
                    if (db > 0.0) sum_p += db;
                    if (db > max_d) {
                        max_d = db;
                        max_s = mi;
                    }
                }
                mod.ko_2d_layer = null;
                mod.ko_2d_slot = null;
                tot_2d_002 += c002;
                tot_2d_005 += c005;
                tot_2d_010 += c010;
                std.debug.print("  L{d} (2D House, {d:3} slots) | >=+0.002: {d:3}/{d:2} | >=+0.005: {d:3}/{d:2} | >=+0.010: {d:3}/{d:2} | peak s{d:2} (+{d:.4}) | sum=+{d:.2}\n", .{
                    l, mod.M, c002, mod.M, c005, mod.M, c010, mod.M, max_s, max_d, sum_p,
                });
            }
        }
        const n1d = (mod.L / 2) * qd;
        const n2d = (mod.L / 2) * mod.M;
        std.debug.print(
            "========================================================================\n" ++
                "ALL-LAYER CAUSAL TOTALS ({d} total units swept 1-by-1)\n" ++
                "  1D SO(3) Rotors  : >=+0.002: {d}/{d} ({d:.1}%) | >=+0.005: {d}/{d} ({d:.1}%) | >=+0.010: {d}/{d} ({d:.1}%)\n" ++
                "  2D Memory Slots  : >=+0.002: {d}/{d} ({d:.1}%) | >=+0.005: {d}/{d} ({d:.1}%) | >=+0.010: {d}/{d} ({d:.1}%)\n" ++
                "  GRAND TOTAL      : >=+0.002: {d}/{d} ({d:.1}%) | >=+0.005: {d}/{d} ({d:.1}%) | >=+0.010: {d}/{d} ({d:.1}%)\n" ++
                "========================================================================\n",
            .{
                n1d + n2d,
                tot_1d_002, n1d, 100.0 * @as(f64, @floatFromInt(tot_1d_002)) / @as(f64, @floatFromInt(n1d)),
                tot_1d_005, n1d, 100.0 * @as(f64, @floatFromInt(tot_1d_005)) / @as(f64, @floatFromInt(n1d)),
                tot_1d_010, n1d, 100.0 * @as(f64, @floatFromInt(tot_1d_010)) / @as(f64, @floatFromInt(n1d)),
                tot_2d_002, n2d, 100.0 * @as(f64, @floatFromInt(tot_2d_002)) / @as(f64, @floatFromInt(n2d)),
                tot_2d_005, n2d, 100.0 * @as(f64, @floatFromInt(tot_2d_005)) / @as(f64, @floatFromInt(n2d)),
                tot_2d_010, n2d, 100.0 * @as(f64, @floatFromInt(tot_2d_010)) / @as(f64, @floatFromInt(n2d)),
                tot_1d_002 + tot_2d_002, n1d + n2d, 100.0 * @as(f64, @floatFromInt(tot_1d_002 + tot_2d_002)) / @as(f64, @floatFromInt(n1d + n2d)),
                tot_1d_005 + tot_2d_005, n1d + n2d, 100.0 * @as(f64, @floatFromInt(tot_1d_005 + tot_2d_005)) / @as(f64, @floatFromInt(n1d + n2d)),
                tot_1d_010 + tot_2d_010, n1d + n2d, 100.0 * @as(f64, @floatFromInt(tot_1d_010 + tot_2d_010)) / @as(f64, @floatFromInt(n1d + n2d)),
            },
        );
    }
}
