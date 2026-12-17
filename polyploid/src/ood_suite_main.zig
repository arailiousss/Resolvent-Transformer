//! Pure-Zig Zero-GPU 5-Pillar OOD & Mechanistic Evaluation Suite (`src/ood_suite_main.zig`).
//!
//! Read-only on any `RTRANCKP` v2 `.v6ckpt` (`H x H` `1D` `SU(2)` Cayley + `2D` Unitary Quaternion Householder).
//! Runs 5 standardized, reproducible probes without touching any GPU:
//!   1. `enwik8` official Hutter Prize Wikipedia XML test split (BPB)
//!   2. Unseen modern formats: `Lean 4`, `TypeScript`, and nested `JSON` (BPB)
//!   3. Long-horizon Needle-in-a-Haystack (`4K -> 16K` bytes, `O(1)` flat RAM recall lift)
//!   4. Functional `gcc` C compiler + unit-test `pass@1` & `pass@4` + nested bracket stack
//!   5. Emergent invariants & `SU(2)` quaternion circuits (`L6->L7` override, `int` vs `void*`,
//!      calendar/clock legality probability mass, `/*` vs `*/` Lie-bracket commutator, inverse rotors)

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

const HxhCpu = struct {
    D: usize,
    L: usize,
    M: usize,
    P: usize,
    opt_step: u64,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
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

    fn load(gpa: std.mem.Allocator, ckpt_path: []const u8) !HxhCpu {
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

        return .{
            .D = d,
            .L = l,
            .M = m,
            .P = p,
            .opt_step = hdr.opt_step,
            .base_W_in = len_E,
            .base_W_out = base_W_out,
            .n_decay = n_decay,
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
        };
    }

    fn deinit(self: *HxhCpu, gpa: std.mem.Allocator) void {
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
    }

    fn resetH(self: *HxhCpu) void {
        @memset(self.h, 0.0);
    }

    fn stepByte(self: *HxhCpu, byte: u8, logits_out: *[256]f32) void {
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
                    const wx = self.ug[d + qd + k] + bg[qd + k];
                    const wy = self.ug[d + 2 * qd + k] + bg[2 * qd + k];
                    const wz = self.ug[d + 3 * qd + k] + bg[3 * qd + k];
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
                for (0..m) |mi| {
                    self.a_buf[mi] = self.ug[d + mi] * a_rs;
                    self.q_buf[mi] = self.ug[d + m + mi] * q_rs;
                }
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

    fn evalBpb(self: *HxhCpu, data: []const u8) f64 {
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
            const logp = @as(f64, logits[data[t + 1]] - max_l) - @log(sum_e);
            nll += -logp;
        }
        return nll / (@as(f64, @floatFromInt(data.len - 1)) * std.math.ln2);
    }

    fn probsAt(self: *HxhCpu, prompt: []const u8, probs_out: *[256]f32, probs_l6_out: ?*[256]f32) void {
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

    fn generate(self: *HxhCpu, prompt: []const u8, out: []u8, temp: f32, rng: std.Random) void {
        self.resetH();
        var logits: [256]f32 = undefined;
        for (prompt) |b| self.stepByte(b, &logits);
        const inv_t = 1.0 / @max(temp, 1.0e-4);
        for (0..out.len) |t| {
            var max_s = logits[0] * inv_t;
            for (logits[1..]) |v| if (v * inv_t > max_s) {
                max_s = v * inv_t;
            };
            var sum_s: f32 = 0.0;
            var ps: [256]f32 = undefined;
            for (0..256) |i| {
                ps[i] = @exp(logits[i] * inv_t - max_s);
                sum_s += ps[i];
            }
            const u = rng.float(f32) * sum_s;
            var cdf: f32 = 0.0;
            var ch: u8 = 255;
            for (0..256) |i| {
                cdf += ps[i];
                if (u <= cdf) {
                    ch = @intCast(i);
                    break;
                }
            }
            out[t] = ch;
            if (t + 1 < out.len) self.stepByte(ch, &logits);
        }
    }
};

fn softmaxInto(logits: *const [256]f32, probs: *[256]f32) void {
    var max_l = logits[0];
    for (logits[1..]) |v| if (v > max_l) {
        max_l = v;
    };
    var sum: f32 = 0.0;
    for (0..256) |i| {
        probs[i] = @exp(logits[i] - max_l);
        sum += probs[i];
    }
    const inv = 1.0 / sum;
    for (0..256) |i| probs[i] *= inv;
}

const SAMPLE_LEAN4 =
    \\import Mathlib.Data.Nat.Basic
    \\import Mathlib.Tactic.Ring
    \\
    \\namespace ResolventProofs
    \\
    \\theorem sum_comm_assoc (a b c : Nat) : a + (b + c) = c + (a + b) := by
    \\  ring
    \\
    \\theorem double_eq_add_self (n : Nat) : 2 * n = n + n := by
    \\  induction n with
    \\  | zero => rfl
    \\  | succ k ih =>
    \\    simp [Nat.mul_succ, ih]
    \\    omega
    \\
    \\structure UnitaryState (n : Nat) where
    \\  norm_sq : Float
    \\  slots : Array Float
    \\  h_size : slots.size = n
    \\
    \\end ResolventProofs
    \\
;

const SAMPLE_TS =
    \\export interface InferenceConfig {
    \\  readonly modelDim: number;
    \\  readonly layers: number;
    \\  readonly slots: number;
    \\  readonly temperature: number;
    \\}
    \\
    \\export async function streamCompletion(
    \\  endpoint: string,
    \\  prompt: string,
    \\  cfg: InferenceConfig,
    \\): Promise<{ text: string; bytesPerSec: number }> {
    \\  const t0 = performance.now();
    \\  const res = await fetch(endpoint, {
    \\    method: "POST",
    \\    headers: { "Content-Type": "application/json" },
    \\    body: JSON.stringify({ prompt, ...cfg }),
    \\  });
    \\  if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    \\  const payload = (await res.json()) as { output: string };
    \\  const elapsedSec = Math.max(1e-6, (performance.now() - t0) / 1000);
    \\  return { text: payload.output, bytesPerSec: payload.output.length / elapsedSec };
    \\}
    \\
;

const SAMPLE_JSON =
    \\{
    \\  "architecture": "Resolvent-Transformer",
    \\  "algebra": "H x H",
    \\  "precision": { "train": "MXFP8", "scale_mode": "VEC32_UE8M0", "state": "FP32" },
    \\  "dimensions": { "D": 1024, "L": 8, "M": 64, "params": 21831680 },
    \\  "benchmarks": [
    \\    { "name": "S5_3x_OOD", "accuracy": 99.98, "state_bytes": 2097152 },
    \\    { "name": "Dyck3_4x_OOD", "accuracy": 97.62, "state_bytes": 2097152 },
    \\    { "name": "MQAR_24", "accuracy": 99.51, "state_bytes": 2097152 }
    \\  ],
    \\  "verified": true
    \\}
    \\
;

const HAYSTACK_CHUNK =
    \\static int check_frame_header(const unsigned char *buf, int len) {
    \\    if (len < 16 || buf == 0) return -1;
    \\    return (buf[0] == 0x7f && buf[1] == 'E') ? 0 : -2;
    \\}
    \\
;

fn checkGccPass(gpa: std.mem.Allocator, io: std.Io, prompt: []const u8, comp: []const u8, suffix: []const u8) bool {
    const src_p = "/tmp/ood_suite_gcc.c";
    const bin_p = "/tmp/ood_suite_gcc_bin";
    {
        const f = std.Io.Dir.cwd().createFile(io, src_p, .{}) catch return false;
        defer f.close(io);
        var buf: [2048]u8 = undefined;
        var w = f.writer(io, &buf);
        w.interface.writeAll(prompt) catch return false;
        w.interface.writeAll(comp) catch return false;
        w.interface.writeAll(suffix) catch return false;
        w.interface.flush() catch return false;
    }
    defer std.Io.Dir.cwd().deleteFile(io, src_p) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, bin_p) catch {};

    const c = std.process.run(gpa, io, .{ .argv = &.{ "gcc", "-O0", "-o", bin_p, src_p } }) catch return false;
    defer gpa.free(c.stdout);
    defer gpa.free(c.stderr);
    if (c.term != .exited or c.term.exited != 0) return false;

    const r = std.process.run(gpa, io, .{ .argv = &.{ "timeout", "1", bin_p } }) catch return false;
    defer gpa.free(r.stdout);
    defer gpa.free(r.stderr);
    return (r.term == .exited and r.term.exited == 0);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_path: []const u8 = "checkpoints/hxh_muon_d1024_l8_chronicle/latest.v6ckpt";
    var enwik8_path: []const u8 = "eval_data/enwik8_test_64k.bin";
    var enwik8_bytes: usize = 8192;
    var niah_max: usize = 16384;

    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--enwik8")) {
            enwik8_path = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--enwik8-bytes")) {
            enwik8_bytes = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--niah-max")) {
            niah_max = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArg, 10);
        }
    }

    var mod = try HxhCpu.load(gpa, ckpt_path);
    defer mod.deinit(gpa);
    const state_mib = @as(f64, @floatFromInt(mod.L * mod.M * mod.D * @sizeOf(f32))) / (1024.0 * 1024.0);
    std.debug.print(
        "====================================================================\n" ++
            "RESOLVENT OOD & MECHANISTIC SUITE (0 GPU, Pure CPU, Read-Only)\n" ++
            "Ckpt: {s}\n" ++
            "Dims: D={d} L={d} M={d} P={d} | step={d} | H={d:.2} MiB (O(1))\n" ++
            "====================================================================\n",
        .{ ckpt_path, mod.D, mod.L, mod.M, mod.P, mod.opt_step, state_mib },
    );

    // PROBE 1: Official enwik8 test split
    std.debug.print("\n[PROBE 1] Official enwik8 (Hutter Prize Wikipedia XML, 100% OOD)\n", .{});
    if (std.Io.Dir.cwd().openFile(io, enwik8_path, .{})) |ef| {
        defer ef.close(io);
        const fsize: usize = @intCast((try ef.stat(io)).size);
        const n_use = @min(enwik8_bytes, fsize);
        const ebuf = try gpa.alloc(u8, n_use);
        defer gpa.free(ebuf);
        var er = ef.reader(io, &.{});
        try er.interface.readSliceAll(ebuf);
        const bpb = mod.evalBpb(ebuf);
        std.debug.print("  enwik8 ({d} B test slice): {d:.4} BPB\n", .{ n_use, bpb });
    } else |_| {
        std.debug.print("  enwik8 file not found at {s} (skipped)\n", .{enwik8_path});
    }

    // PROBE 2: Unseen Modern Formats (Lean 4, TypeScript, JSON)
    std.debug.print("\n[PROBE 2] Unseen Modern Languages & Formats (BPB)\n", .{});
    std.debug.print("  Lean 4 (Mathlib4) : {d:.4} BPB ({d} B)\n", .{ mod.evalBpb(SAMPLE_LEAN4), SAMPLE_LEAN4.len });
    std.debug.print("  TypeScript        : {d:.4} BPB ({d} B)\n", .{ mod.evalBpb(SAMPLE_TS), SAMPLE_TS.len });
    std.debug.print("  Nested JSON       : {d:.4} BPB ({d} B)\n", .{ mod.evalBpb(SAMPLE_JSON), SAMPLE_JSON.len });

    // PROBE 3: Long-Horizon Needle-in-a-Haystack (O(1) flat RAM)
    std.debug.print("\n[PROBE 3] Long-Horizon Needle-in-a-Haystack (O(1) State H = {d:.2} MiB flat)\n", .{state_mib});
    const needle = "#define MAGIC_PORT 7391\n";
    const query = "int port = MAGIC_PORT; /* ";
    const target_val = "7391";
    const depths = [_]usize{ 4096, niah_max };
    for (depths) |depth| {
        if (depth == 0) continue;
        // Measure NLL of "7391" with needle vs without needle
        var bpb_with: f64 = 0.0;
        var bpb_no: f64 = 0.0;
        for ([_]bool{ true, false }) |has_needle| {
            mod.resetH();
            var logits: [256]f32 = undefined;
            if (has_needle) {
                for (needle) |b| mod.stepByte(b, &logits);
            }
            var streamed: usize = 0;
            while (streamed < depth) {
                for (HAYSTACK_CHUNK) |b| {
                    mod.stepByte(b, &logits);
                    streamed += 1;
                    if (streamed >= depth) break;
                }
            }
            for (query) |b| mod.stepByte(b, &logits);
            var nll: f64 = 0.0;
            for (target_val, 0..) |tb, ti| {
                var max_l = logits[0];
                for (logits[1..]) |v| if (v > max_l) {
                    max_l = v;
                };
                var sum_e: f64 = 0.0;
                for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
                nll += -(@as(f64, logits[tb] - max_l) - @log(sum_e));
                if (ti + 1 < target_val.len) mod.stepByte(tb, &logits);
            }
            const bpb = nll / (@as(f64, @floatFromInt(target_val.len)) * std.math.ln2);
            if (has_needle) bpb_with = bpb else bpb_no = bpb;
        }
        std.debug.print("  Depth {d:5} B | with_needle={d:.3} BPB vs no_needle={d:.3} BPB (recall lift = {d:.3} BPB)\n", .{ depth, bpb_with, bpb_no, bpb_no - bpb_with });
    }

    // PROBE 4: Functional GCC C Compiler Pass@1 & Pass@4
    std.debug.print("\n[PROBE 4] Functional GCC C Compiler Pass@1 / Pass@4 (5 held-out C tasks)\n", .{});
    const CTask = struct { name: []const u8, prompt: []const u8, suffix: []const u8 };
    const c_tasks = [_]CTask{
        .{ .name = "is_zero", .prompt = "#include <assert.h>\nint is_zero(int x) { return x == ", .suffix = "\nint main(void){assert(is_zero(0)==1);assert(is_zero(5)==0);return 0;}\n" },
        .{ .name = "inc    ", .prompt = "#include <assert.h>\nint inc(int x) { return x + ", .suffix = "\nint main(void){assert(inc(0)==1);assert(inc(41)==42);return 0;}\n" },
        .{ .name = "dec    ", .prompt = "#include <assert.h>\nint dec(int x) { return x - ", .suffix = "\nint main(void){assert(dec(1)==0);assert(dec(42)==41);return 0;}\n" },
        .{ .name = "dbl    ", .prompt = "#include <assert.h>\nint dbl(int x) { return x * ", .suffix = "\nint main(void){assert(dbl(3)==6);assert(dbl(0)==0);return 0;}\n" },
        .{ .name = "is_even", .prompt = "#include <assert.h>\nint is_even(int x) { return (x & 1) == ", .suffix = "\nint main(void){assert(is_even(4)==1);assert(is_even(3)==0);return 0;}\n" },
    };
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var p1_hits: usize = 0;
    var p4_hits: usize = 0;
    for (c_tasks) |ct| {
        var passed_any = false;
        var passed_first = false;
        var comp_buf: [6]u8 = undefined;
        for (0..4) |k| {
            mod.generate(ct.prompt, &comp_buf, if (k == 0) 0.1 else 0.7, rng);
            // Truncate right after '}' if present
            const end_idx = if (std.mem.indexOfScalar(u8, &comp_buf, '}')) |pos| pos + 1 else comp_buf.len;
            const ok = checkGccPass(gpa, io, ct.prompt, comp_buf[0..end_idx], ct.suffix);
            if (ok) {
                passed_any = true;
                if (k == 0) passed_first = true;
            }
        }
        if (passed_first) p1_hits += 1;
        if (passed_any) p4_hits += 1;
        std.debug.print("  {s}: pass@1={} | pass@4={}\n", .{ ct.name, passed_first, passed_any });
    }
    std.debug.print("  GCC Total: pass@1 = {d}/{d} | pass@4 = {d}/{d}\n", .{ p1_hits, c_tasks.len, p4_hits, c_tasks.len });

    // PROBE 5: Emergent Invariants & SU(2) Quaternion Circuits
    std.debug.print("\n[PROBE 5] Emergent Invariants & SU(2) Quaternion Circuits\n", .{});
    var pr: [256]f32 = undefined;
    var pr_l6: [256]f32 = undefined;

    mod.probsAt("int is_zero(int x) { return x == ", &pr, null);
    const p_int_0 = pr['0'] * 100.0;
    mod.probsAt("int is_null(void *p) { return p == ", &pr, null);
    const p_ptr_N = pr['N'] * 100.0;
    const p_ptr_0 = pr['0'] * 100.0;
    std.debug.print("  Type Split      : int x== P('0')={d:.1}% | void *p== P('N'/NULL)={d:.1}% P('0')={d:.1}%\n", .{ p_int_0, p_ptr_N, p_ptr_0 });

    mod.probsAt("int is_power_of_two(unsigned int x) { return x && (x & (x - 1)) == ", &pr, null);
    std.debug.print("  Kernighan Bit   : (x & (x-1)) == P('0')={d:.1}%\n", .{pr['0'] * 100.0});

    mod.probsAt("if (a && (b || (c == 1))", &pr, &pr_l6);
    std.debug.print("  L6->L7 Override : 3rd ')' prob after L6(1D)={d:.1}% -> after L7(2D Householder)={d:.1}%\n", .{ pr_l6[')'] * 100.0, pr[')'] * 100.0 });

    mod.probsAt("=== unix_bsd 0000000000000000000000000000000000000000 | 1999-02-", &pr, null);
    const p_feb_3x = pr['3'] * 100.0;
    mod.probsAt("=== unix_bsd 0000000000000000000000000000000000000000 | 1999-02-10 ", &pr, null);
    var p_bad_hr: f32 = 0.0;
    for ('3'..'9' + 1) |ch| p_bad_hr += pr[ch] * 100.0;
    std.debug.print("  Calendar/Clock  : illegal Feb 3x prob={d:.3}% | illegal Hour >=30 prob={d:.3}%\n", .{ p_feb_3x, p_bad_hr });

    // L0 SU(2) Commutator & Inverse Rotor Check
    const d = mod.D;
    const qd = d >> 2;
    const W0 = mod.W[mod.base_W_in .. mod.base_W_in + 2 * d * d];
    const bg0 = mod.b_g[0..d];
    const calcOmega = struct {
        fn get(m_ptr: *HxhCpu, w0: []const f32, b0: []const f32, ch: u8, out_w: [][3]f32) void {
            const dim = m_ptr.D;
            const qdim = dim >> 2;
            rmsNorm(m_ptr.E_in[@as(usize, ch) * dim ..][0..dim], m_ptr.x_n, false);
            for (0..qdim) |k| {
                out_w[k][0] = dotSimd(w0[(dim + qdim + k) * dim ..][0..dim], m_ptr.x_n) + b0[qdim + k];
                out_w[k][1] = dotSimd(w0[(dim + 2 * qdim + k) * dim ..][0..dim], m_ptr.x_n) + b0[2 * qdim + k];
                out_w[k][2] = dotSimd(w0[(dim + 3 * qdim + k) * dim ..][0..dim], m_ptr.x_n) + b0[3 * qdim + k];
            }
        }
    }.get;
    const wa = try gpa.alloc([3]f32, qd);
    defer gpa.free(wa);
    const wb = try gpa.alloc([3]f32, qd);
    defer gpa.free(wb);

    calcOmega(&mod, W0, bg0, '/', wa);
    calcOmega(&mod, W0, bg0, '*', wb);
    var max_comm: f32 = 0.0;
    var max_ch: usize = 0;
    for (0..qd) |k| {
        const cx = wa[k][1] * wb[k][2] - wa[k][2] * wb[k][1];
        const cy = wa[k][2] * wb[k][0] - wa[k][0] * wb[k][2];
        const cz = wa[k][0] * wb[k][1] - wa[k][1] * wb[k][0];
        const cn = @sqrt(cx * cx + cy * cy + cz * cz);
        if (cn > max_comm) {
            max_comm = cn;
            max_ch = k;
        }
    }
    calcOmega(&mod, W0, bg0, '(', wa);
    calcOmega(&mod, W0, bg0, ')', wb);
    var min_cos: f32 = 1.0;
    var inv_ch: usize = 0;
    for (0..qd) |k| {
        const na = @sqrt(wa[k][0] * wa[k][0] + wa[k][1] * wa[k][1] + wa[k][2] * wa[k][2]) + 1e-8;
        const nb = @sqrt(wb[k][0] * wb[k][0] + wb[k][1] * wb[k][1] + wb[k][2] * wb[k][2]) + 1e-8;
        const c = (wa[k][0] * wb[k][0] + wa[k][1] * wb[k][1] + wa[k][2] * wb[k][2]) / (na * nb);
        if (c < min_cos) {
            min_cos = c;
            inv_ch = k;
        }
    }
    std.debug.print("  SU(2) Circuits  : /* vs */ peak ||w x w||={d:.2} (q{d}) | ( vs ) inverse cos={d:.4} (q{d})\n", .{ max_comm, max_ch, min_cos, inv_ch });
    std.debug.print("====================================================================\n", .{});
}
