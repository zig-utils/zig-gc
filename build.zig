const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // The importable module: `@import("gc")` once a consumer adds this package.
    // Omit `.target` / `.optimize` so downstream consumers inherit their own.
    const gc_mod = b.addModule("gc", .{
        .root_source_file = b.path("src/root.zig"),
    });

    // `-Dtsan` builds the unit tests under ThreadSanitizer — the concurrency
    // gate for the parallel/concurrent collector paths (issue #1 M3). The
    // parallel marking/allocation/sweep tests must stay race-free under it.
    const tsan = b.option(bool, "tsan", "Build unit tests with ThreadSanitizer") orelse false;
    const link_libc = b.option(bool, "link-libc", "Link libc when building unit tests") orelse true;
    const test_filter = b.option([]const u8, "test-filter", "Filter unit tests by name substring");

    // Unit tests over the collector core.
    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc or tsan,
            .sanitize_thread = tsan,
        }),
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run zig-gc unit tests");
    test_step.dependOn(&run_tests.step);

    // Install test binary on demand (useful for CI loops like TSan without rebuilding).
    const install_tests = b.addInstallArtifact(tests, .{});
    const build_tests_step = b.step("build-tests", "Compile and install the unit test binary");
    build_tests_step.dependOn(&install_tests.step);

    // Microbenchmark suite (defaults to ReleaseFast when `-Doptimize` is omitted).
    const bench_optimize: std.builtin.OptimizeMode = if (std.ascii.eqlIgnoreCase(@tagName(optimize), "debug"))
        @field(std.builtin.OptimizeMode, if (@hasField(std.builtin.OptimizeMode, "release_fast")) "release_fast" else "ReleaseFast")
    else
        optimize;
    const bench_exe = b.addExecutable(.{
        .name = "zig-gc-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench.zig"),
            .target = target,
            .optimize = bench_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "gc", .module = gc_mod },
            },
        }),
    });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run zig-gc microbenchmarks");
    bench_step.dependOn(&run_bench.step);

    // Formatting verification.
    const fmt_check = b.addFmt(.{
        .paths = &.{ b.path("src"), b.path("build.zig"), b.path("build.zig.zon") },
        .check = true,
    });
    const fmt_step = b.step("fmt", "Check Zig source formatting");
    fmt_step.dependOn(&fmt_check.step);
}
