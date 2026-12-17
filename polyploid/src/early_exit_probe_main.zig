//! Pure-Zig Zero-GPU Per-Layer Early-Exit & Byte-Surprise Probe (`src/early_exit_probe_main.zig`).
//!
//! Read-only on any `RTRANCKP` v2 `.v6ckpt` (`H x H`).
//! Measures zero-parameter logit-lens early-exit readiness at every layer `l = 0..L-1`:
//!   - Layer-wise BPB (`E_out * RMSNorm(x_l)`)
//!   - Fraction of bytes reaching `p_max >= 0.90` / `0.95` and exact argmax agreement with final layer
//!   - Live byte-by-byte `FAST` vs `DEEP THINK` trace on C code and English prose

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

inline fn rmsNorm(src: []const f32, dst: []f32) void {
    var sq: f32 = 0.0;
    for (src) |v| sq = @mulAdd(f32, v, v, sq);
    const rstd = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(src.len)) + 1.0e-6);
    for (src, dst) |v, *o| o.* = roundBf16(v * rstd);
}

const LayerPred = struct {
    argmax: u8,
    p_max: f32,
    nll_bits: f64,
};

const HxhProbe = struct {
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
    x_lens: []f32,
    ug: []f32,
    h_q: []f32,
    a_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    y_buf: []f32,

    fn load(gpa: std.mem.Allocator, ckpt_path: []const u8) !HxhProbe {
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
            .E_in = E_in,
            .W = W,
            .b_g = b_g,
            .h = h,
            .x = try gpa.alloc(f32, d),
            .x_n = try gpa.alloc(f32, d),
            .x_lens = try gpa.alloc(f32, d),
            .ug = try gpa.alloc(f32, @max(2 * d, p)),
            .h_q = try gpa.alloc(f32, d),
            .a_buf = try gpa.alloc(f32, m),
            .q_buf = try gpa.alloc(f32, m),
            .k_buf = try gpa.alloc(f32, d),
            .y_buf = try gpa.alloc(f32, d),
        };
    }

    fn deinit(self: *HxhProbe, gpa: std.mem.Allocator) void {
        gpa.free(self.E_in);
        gpa.free(self.W);
        gpa.free(self.b_g);
        gpa.free(self.h);
        gpa.free(self.x);
        gpa.free(self.x_n);
        gpa.free(self.x_lens);
        gpa.free(self.ug);
        gpa.free(self.h_q);
        gpa.free(self.a_buf);
        gpa.free(self.q_buf);
        gpa.free(self.k_buf);
        gpa.free(self.y_buf);
    }

    fn resetH(self: *HxhProbe) void {
        @memset(self.h, 0.0);
    }

    fn evalLens(self: *HxhProbe, target: u8) LayerPred {
        const d = self.D;
        rmsNorm(self.x, self.x_lens);
        var logits: [256]f32 = undefined;
        var max_l: f32 = -1.0e30;
        var argmax: u8 = 0;
        for (0..256) |v| {
            const lv = dotSimd(self.W[v * d ..][0..d], self.x_lens);
            logits[v] = lv;
            if (lv > max_l) {
                max_l = lv;
                argmax = @intCast(v);
            }
        }
        var sum_e: f64 = 0.0;
        for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
        const p_max: f32 = @floatCast(1.0 / sum_e);
        const nll_nats = -(@as(f64, logits[target] - max_l) - @log(sum_e));
        return .{ .argmax = argmax, .p_max = p_max, .nll_bits = nll_nats / std.math.ln2 };
    }

    fn stepByteAllLayers(self: *HxhProbe, byte: u8, target: u8, out_preds: []LayerPred) void {
        const d = self.D;
        const m = self.M;
        @memcpy(self.x, self.E_in[@as(usize, byte) * d ..][0..d]);
        var win_off = self.base_W_in;
        for (0..self.L) |l| {
            const is_1d = (l & 1) == 0;
            const win_rows: usize = if (is_1d) 2 * d else self.P;
            const W_in = self.W[win_off .. win_off + win_rows * d];
            win_off += win_rows * d;
            const W_out = self.W[self.base_W_out + l * d * d ..][0 .. d * d];
            const bg = self.b_g[l * d ..][0..d];

            rmsNorm(self.x, self.x_n);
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
            out_preds[l] = self.evalLens(target);
        }
    }
};

fn runDomain(mod: *HxhProbe, gpa: std.mem.Allocator, label: []const u8, text: []const u8, show_trace: bool) !void {
    const L = mod.L;
    const preds = try gpa.alloc(LayerPred, L);
    defer gpa.free(preds);
    const bpb_sum = try gpa.alloc(f64, L);
    defer gpa.free(bpb_sum);
    const c90 = try gpa.alloc(usize, L);
    defer gpa.free(c90);
    const c90_match = try gpa.alloc(usize, L);
    defer gpa.free(c90_match);
    const c95 = try gpa.alloc(usize, L);
    defer gpa.free(c95);
    const c95_match = try gpa.alloc(usize, L);
    defer gpa.free(c95_match);
    @memset(bpb_sum, 0.0);
    @memset(c90, 0);
    @memset(c90_match, 0);
    @memset(c95, 0);
    @memset(c95_match, 0);

    var fast_bytes: usize = 0;
    var med_bytes: usize = 0;
    var deep_bytes: usize = 0;

    mod.resetH();
    const n = text.len - 1;
    std.debug.print("\n--- [{s}] ({d} bytes) ---\n", .{ label, n });
    if (show_trace) {
        std.debug.print("Trace ('.' = <0.3b autopilot | '+' = 0.3-2b | '!' = >2b DEEP THINK | layer=first L with p>=0.90):\n", .{});
    }

    for (0..n) |t| {
        const cur = text[t];
        const nxt = text[t + 1];
        mod.stepByteAllLayers(cur, nxt, preds);
        const fin = preds[L - 1];
        if (fin.nll_bits < 0.3) {
            fast_bytes += 1;
        } else if (fin.nll_bits < 2.0) {
            med_bytes += 1;
        } else {
            deep_bytes += 1;
        }
        var first_exit: usize = L - 1;
        for (0..L) |l| {
            bpb_sum[l] += preds[l].nll_bits;
            if (preds[l].p_max >= 0.90) {
                if (first_exit == L - 1) first_exit = l;
                c90[l] += 1;
                if (preds[l].argmax == fin.argmax) c90_match[l] += 1;
            }
            if (preds[l].p_max >= 0.95) {
                c95[l] += 1;
                if (preds[l].argmax == fin.argmax) c95_match[l] += 1;
            }
        }
        if (show_trace and t < 160) {
            const tag: u8 = if (fin.nll_bits < 0.3) '.' else if (fin.nll_bits < 2.0) '+' else '!';
            const disp: u8 = if (nxt >= 32 and nxt < 127) nxt else if (nxt == '\n') '\\' else '_';
            std.debug.print("  '{c}' [{c}] L{d} | bits={d:5.2} | p_fin={d:5.1}% (L5={d:5.1}%)\n", .{
                disp,
                tag,
                first_exit,
                fin.nll_bits,
                fin.p_max * 100.0,
                preds[@min(5, L - 1)].p_max * 100.0,
            });
        }
    }

    const nf: f64 = @floatFromInt(n);
    std.debug.print(
        "  Surprise split: Autopilot(<0.3b)={d:.1}% | Mid(0.3-2b)={d:.1}% | Deep(>2b)={d:.1}%\n",
        .{
            100.0 * @as(f64, @floatFromInt(fast_bytes)) / nf,
            100.0 * @as(f64, @floatFromInt(med_bytes)) / nf,
            100.0 * @as(f64, @floatFromInt(deep_bytes)) / nf,
        },
    );
    std.debug.print("  Layer | Logit-Lens BPB | p>=90% Exit | Agree w/ Final | p>=95% Exit | Agree w/ Final\n", .{});
    for (0..L) |l| {
        const pct90 = 100.0 * @as(f64, @floatFromInt(c90[l])) / nf;
        const ag90 = if (c90[l] > 0) 100.0 * @as(f64, @floatFromInt(c90_match[l])) / @as(f64, @floatFromInt(c90[l])) else 0.0;
        const pct95 = 100.0 * @as(f64, @floatFromInt(c95[l])) / nf;
        const ag95 = if (c95[l] > 0) 100.0 * @as(f64, @floatFromInt(c95_match[l])) / @as(f64, @floatFromInt(c95[l])) else 0.0;
        std.debug.print(
            "   L{d}   |     {d:6.3}     |   {d:5.1}%    |     {d:5.1}%     |   {d:5.1}%    |     {d:5.1}%\n",
            .{ l, bpb_sum[l] / nf, pct90, ag90, pct95, ag95 },
        );
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var ckpt_path: []const u8 = "";
    var show_trace: bool = false;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--trace")) {
            show_trace = true;
        }
    }
    if (ckpt_path.len == 0) {
        std.debug.print("Usage: resolvent-early-exit-probe --ckpt <latest.v6ckpt> [--trace]\n", .{});
        return;
    }

    var mod = try HxhProbe.load(gpa, ckpt_path);
    defer mod.deinit(gpa);

    std.debug.print(
        "========================================================================\n" ++
            "RESOLVENT EARLY-EXIT & BYTE-SURPRISE PROBE (0 GPU, Pure CPU, Read-Only)\n" ++
            "Ckpt: {s} | D={d} L={d} M={d} | step={d}\n" ++
            "========================================================================\n",
        .{ ckpt_path, mod.D, mod.L, mod.M, mod.opt_step },
    );

    const c_sample =
        \\#include <stdio.h>
        \\#include <stdlib.h>
        \\
        \\static int is_power_of_two(unsigned int x) {
        \\    return x != 0 && (x & (x - 1)) == 0;
        \\}
        \\
        \\static size_t my_strlen(const char *s) {
        \\    const char *p = s;
        \\    while (*p != '\0') {
        \\        p++;
        \\    }
        \\    return (size_t)(p - s);
        \\}
        \\
        \\int main(int argc, char **argv) {
        \\    if (argc < 2) {
        \\        fprintf(stderr, "usage: %s <string>\n", argv[0]);
        \\        return 1;
        \\    }
        \\    printf("len=%zu\n", my_strlen(argv[1]));
        \\    return 0;
        \\}
        \\
    ;

    const prose_sample =
        \\The history of computer science begins long before the modern discipline
        \\that emerged in the twentieth century. Mechanical calculating devices
        \\were constructed to automate arithmetic and navigation tables, while
        \\mathematicians formalized logic, recursion, and computation itself.
        \\By the mid-twentieth century, stored-program digital computers turned
        \\abstract algorithms into working machines capable of compiling code,
        \\managing operating systems, and communicating across global networks.
        \\
    ;

    try runDomain(&mod, gpa, "C Source Code", c_sample, show_trace);
    try runDomain(&mod, gpa, "English Prose", prose_sample, false);
}
