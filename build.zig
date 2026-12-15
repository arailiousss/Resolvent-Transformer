const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });
    const gpu_arch = b.option([]const u8, "arch", "Target CUDA SM architecture (default: sm_120a; e.g. sm_89, sm_90)") orelse "sm_120a";
    const arch_flag = b.fmt("-arch={s}", .{gpu_arch});

    const has_vendor_cuda = if (std.Io.Dir.cwd().access(b.graph.io, "vendor/cuda/ptxas", .{})) true else |_| false;
    const has_usr_local_ptxas = if (std.Io.Dir.accessAbsolute(b.graph.io, "/usr/local/cuda/bin/ptxas", .{})) true else |_| false;
    const ptxas_bin: []const u8 = if (has_vendor_cuda)
        "vendor/cuda/ptxas"
    else if (has_usr_local_ptxas)
        "/usr/local/cuda/bin/ptxas"
    else
        "ptxas";

    // 1. Pure-Zig `nvptx64-cuda` -> `ptxas -O3` -> Embedded Cubins
    const emit_ptx = b.addSystemCommand(&.{
        b.graph.zig_exe,
        "build-obj",
        "-target",
        "nvptx64-cuda",
        "-mcpu",
        gpu_arch,
        "-O",
        "ReleaseFast",
        "-fno-emit-bin",
    });
    emit_ptx.addFileArg(b.path("src/kernels_sm120a.zig"));
    const ptx_file = emit_ptx.addPrefixedOutputFileArg("-femit-asm=", "resolvent_sm120a.ptx");

    const install_ptx = b.addInstallFile(ptx_file, "resolvent_sm120a.ptx");
    b.getInstallStep().dependOn(&install_ptx.step);

    const assemble_cubin = b.addSystemCommand(&.{ ptxas_bin, arch_flag, "-O3" });
    assemble_cubin.addFileArg(ptx_file);
    assemble_cubin.addArg("-o");
    const cubin_file = assemble_cubin.addOutputFileArg("resolvent_sm120a.cubin");

    const emit_mslot_ptx = b.addSystemCommand(&.{
        b.graph.zig_exe,
        "build-obj",
        "-target",
        "nvptx64-cuda",
        "-mcpu",
        gpu_arch,
        "-O",
        "ReleaseFast",
        "-fno-emit-bin",
    });
    emit_mslot_ptx.addFileArg(b.path("src/kernels_mslot_sm120a.zig"));
    const mslot_ptx_file = emit_mslot_ptx.addPrefixedOutputFileArg("-femit-asm=", "mslot_sm120a.ptx");

    const assemble_mslot_cubin = b.addSystemCommand(&.{ ptxas_bin, arch_flag, "-O3" });
    assemble_mslot_cubin.addFileArg(mslot_ptx_file);
    assemble_mslot_cubin.addArg("-o");
    const mslot_cubin_file = assemble_mslot_cubin.addOutputFileArg("mslot_sm120a.cubin");

    const emit_pk_ptx = b.addSystemCommand(&.{
        b.graph.zig_exe,
        "build-obj",
        "-target",
        "nvptx64-cuda",
        "-mcpu",
        gpu_arch,
        "-O",
        "ReleaseFast",
        "-fno-emit-bin",
    });
    emit_pk_ptx.addFileArg(b.path("src/kernels_pk_sm120a.zig"));
    const pk_ptx_file = emit_pk_ptx.addPrefixedOutputFileArg("-femit-asm=", "pk_sm120a.ptx");

    const assemble_pk_cubin = b.addSystemCommand(&.{ ptxas_bin, arch_flag, "-O3" });
    assemble_pk_cubin.addFileArg(pk_ptx_file);
    assemble_pk_cubin.addArg("-o");
    const pk_cubin_file = assemble_pk_cubin.addOutputFileArg("pk_sm120a.cubin");

    const has_debian_lib = if (std.Io.Dir.accessAbsolute(b.graph.io, "/usr/lib/x86_64-linux-gnu", .{})) true else |_| false;
    const has_usr_local_cuda_lib = if (std.Io.Dir.accessAbsolute(b.graph.io, "/usr/local/cuda/lib64", .{})) true else |_| false;

    const addCudaDeps = struct {
        fn apply(mod: *std.Build.Module, cubin: std.Build.LazyPath, ptx: std.Build.LazyPath, vendor_cuda: bool, debian_lib: bool, cuda_lib: bool) void {
            mod.addAnonymousImport("resolvent_sm120a_cubin", .{ .root_source_file = cubin });
            mod.addAnonymousImport("resolvent_sm120a_ptx", .{ .root_source_file = ptx });
            mod.addLibraryPath(.{ .cwd_relative = "/usr/lib" });
            if (debian_lib) mod.addLibraryPath(.{ .cwd_relative = "/usr/lib/x86_64-linux-gnu" });
            if (cuda_lib) mod.addLibraryPath(.{ .cwd_relative = "/usr/local/cuda/lib64" });
            mod.linkSystemLibrary("cuda", .{});
            if (vendor_cuda) {
                mod.addLibraryPath(.{ .cwd_relative = "vendor/cuda" });
                mod.addRPath(.{ .cwd_relative = "$ORIGIN/../../vendor/cuda" });
                mod.addObjectFile(.{ .cwd_relative = "vendor/cuda/libcublas.so.13" });
                mod.addObjectFile(.{ .cwd_relative = "vendor/cuda/libcublasLt.so.13" });
            } else {
                if (cuda_lib) mod.addRPath(.{ .cwd_relative = "/usr/local/cuda/lib64" });
                mod.linkSystemLibrary("cublas", .{});
                mod.linkSystemLibrary("cublasLt", .{});
            }
        }
    }.apply;

    // 2. `resolvent-prove`: FP64 Finite-Difference Proof + sm_120a BF16 Tensor-Core Parity + PTX FFMA Audit + Overfit Proof
    const prove_mod = b.createModule(.{
        .root_source_file = b.path("src/prove_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(prove_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);

    const prove_exe = b.addExecutable(.{
        .name = "resolvent-prove",
        .root_module = prove_mod,
    });
    const install_prove = b.addInstallArtifact(prove_exe, .{});
    b.getInstallStep().dependOn(&install_prove.step);

    const run_prove = b.addRunArtifact(prove_exe);
    run_prove.step.dependOn(&install_prove.step);
    run_prove.addPassthruArgs();
    const prove_step = b.step("prove", "Run FP64 gradient proofs, sm_120a BF16 Tensor-Core parity, and throughput benchmarks");
    prove_step.dependOn(&run_prove.step);

    // 2b. `resolvent-adam-prove`: Resolvent Adam FP64 parity, per-synapse bound, determinism/resume, timing
    const radam_prove_mod = b.createModule(.{
        .root_source_file = b.path("src/resolvent_adam_prove_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(radam_prove_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);
    const radam_prove_exe = b.addExecutable(.{
        .name = "resolvent-adam-prove",
        .root_module = radam_prove_mod,
    });
    const install_radam_prove = b.addInstallArtifact(radam_prove_exe, .{});
    b.getInstallStep().dependOn(&install_radam_prove.step);

    // 3. `resolvent-train`: Exact-Minute 1962->2026 42-Stream Chronological 7-Line Resolvent Trainer
    const train_mod = b.createModule(.{
        .root_source_file = b.path("src/train_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(train_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);
    train_mod.addAnonymousImport("mslot_sm120a_cubin", .{ .root_source_file = mslot_cubin_file });
    train_mod.addAnonymousImport("pk_sm120a_cubin", .{ .root_source_file = pk_cubin_file });

    const train_exe = b.addExecutable(.{
        .name = "resolvent-train",
        .root_module = train_mod,
    });
    const install_train = b.addInstallArtifact(train_exe, .{});
    b.getInstallStep().dependOn(&install_train.step);

    const run_train = b.addRunArtifact(train_exe);
    run_train.step.dependOn(&install_train.step);
    run_train.addPassthruArgs();
    const train_step = b.step("train", "Run Exact-Minute 1962->2026 42-Stream Chronological 7-Line Resolvent Trainer");
    train_step.dependOn(&run_train.step);

    // 4. `resolvent-talk`: Pure-CPU Zero-GPU 7+1-Line Byte Voice (`E[byte]` <-> `Softmax(scores)`)
    const talk_mod = b.createModule(.{
        .root_source_file = b.path("src/talk_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const talk_exe = b.addExecutable(.{
        .name = "resolvent-talk",
        .root_module = talk_mod,
    });
    const install_talk = b.addInstallArtifact(talk_exe, .{});
    b.getInstallStep().dependOn(&install_talk.step);

    const run_talk = b.addRunArtifact(talk_exe);
    run_talk.step.dependOn(&install_talk.step);
    run_talk.addPassthruArgs();
    const talk_step = b.step("talk", "Talk directly to a saved .v6ckpt across raw bytes (0 GPU touch)");
    talk_step.dependOn(&run_talk.step);

    // 5. `resolvent-probes`: 6-Probe Mechanistic Expressivity Suite (Induction, MQAR, Selective Copy, Parity, S_5, Dyck-3)
    const probes_mod = b.createModule(.{
        .root_source_file = b.path("src/probes_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(probes_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);

    const probes_exe = b.addExecutable(.{
        .name = "resolvent-probes",
        .root_module = probes_mod,
    });
    const install_probes = b.addInstallArtifact(probes_exe, .{});
    b.getInstallStep().dependOn(&install_probes.step);

    const run_probes = b.addRunArtifact(probes_exe);
    run_probes.step.dependOn(&install_probes.step);
    run_probes.addPassthruArgs();
    const probes_step = b.step("probes", "Run 6-probe mechanistic expressivity benchmark suite on RTX 5090");
    probes_step.dependOn(&run_probes.step);

    // 6. `resolvent-mslot`: Uniform M-Slot Householder Resolvent (`H in R^{M x D}`) FP64 Proof + 6-Probe Suite
    const mslot_mod = b.createModule(.{
        .root_source_file = b.path("src/mslot_bench_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(mslot_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);
    mslot_mod.addAnonymousImport("mslot_sm120a_cubin", .{ .root_source_file = mslot_cubin_file });
    mslot_mod.addAnonymousImport("pk_sm120a_cubin", .{ .root_source_file = pk_cubin_file });

    const mslot_exe = b.addExecutable(.{
        .name = "resolvent-mslot",
        .root_module = mslot_mod,
    });
    const install_mslot = b.addInstallArtifact(mslot_exe, .{});
    b.getInstallStep().dependOn(&install_mslot.step);

    // 7. `resolvent-pk-prove`: `M = D^2` Product-Key Sparse Householder & Rational Depth-Res FP64 Proof
    const pk_prove_mod = b.createModule(.{
        .root_source_file = b.path("src/pk_prove_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addCudaDeps(pk_prove_mod, cubin_file, ptx_file, has_vendor_cuda, has_debian_lib, has_usr_local_cuda_lib);
    pk_prove_mod.addAnonymousImport("mslot_sm120a_cubin", .{ .root_source_file = mslot_cubin_file });
    pk_prove_mod.addAnonymousImport("pk_sm120a_cubin", .{ .root_source_file = pk_cubin_file });

    const pk_prove_exe = b.addExecutable(.{
        .name = "resolvent-pk-prove",
        .root_module = pk_prove_mod,
    });
    const install_pk_prove = b.addInstallArtifact(pk_prove_exe, .{});
    b.getInstallStep().dependOn(&install_pk_prove.step);

    // -------------------------------------------------------------------------
    // Convenience Zig Run Steps (no .sh wrappers required):
    //   `zig build prove-all | probes-hxh | train-hxh | talk-hxh`
    // -------------------------------------------------------------------------
    const prove_all_step = b.step("prove-all", "Run all 4 FP64 mathematical, PTX, and determinism proof suites");
    const run_radam_prove = b.addRunArtifact(radam_prove_exe);
    const run_mslot_prove = b.addRunArtifact(mslot_exe);
    run_mslot_prove.addArgs(&.{ "--alt", "--proof-only" });
    const run_pk_prove = b.addRunArtifact(pk_prove_exe);
    run_radam_prove.step.dependOn(&run_prove.step);
    run_mslot_prove.step.dependOn(&run_radam_prove.step);
    run_pk_prove.step.dependOn(&run_mslot_prove.step);
    prove_all_step.dependOn(&run_pk_prove.step);

    const probes_hxh_step = b.step("probes-hxh", "Run the H x H 6-probe mechanistic expressivity suite (0.85M params)");
    const run_probes_hxh = b.addRunArtifact(mslot_exe);
    run_probes_hxh.addArgs(&.{ "--alt", "--quat-1d", "--quat-2d", "--d", "256", "--l", "4", "--m", "64", "--lr", "2e-3", "--steps-mult", "2" });
    run_probes_hxh.addPassthruArgs();
    probes_hxh_step.dependOn(&run_probes_hxh.step);

    const train_hxh_step = b.step("train-hxh", "Train 1024xL8 H x H + Resolvent Muon flagship (lr=2.5e-4, wd=0.05)");
    const run_train_hxh = b.addRunArtifact(train_exe);
    run_train_hxh.addArgs(&.{
        "--alt-m", "64", "--quat-1d", "--quat-2d", "--optimizer", "muon",
        "--d", "1024", "--l", "8", "--batch-bytes", "4096",
        "--lr", "2.5e-4", "--wd", "0.05",
        "--eval-every", "2500", "--save-every", "2500",
        "--ckpt-dir", "checkpoints/hxh_muon_d1024_l8_chronicle",
    });
    run_train_hxh.addPassthruArgs();
    train_hxh_step.dependOn(&run_train_hxh.step);

    const talk_hxh_step = b.step("talk-hxh", "Zero-GPU pure-CPU byte inference on H x H checkpoints");
    const run_talk_hxh = b.addRunArtifact(talk_exe);
    run_talk_hxh.addArgs(&.{ "--hxh", "--ckpt", "checkpoints/hxh_muon_d1024_l8_chronicle/latest.v6ckpt" });
    run_talk_hxh.addPassthruArgs();
    talk_hxh_step.dependOn(&run_talk_hxh.step);
}
