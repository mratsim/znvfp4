// Baseline Fibonacci benchmark using std.Io.Threaded / Io.Future.
//
// See:
// - https://github.com/mratsim/weave/tree/master/benchmarks/fibonacci
// - https://github.com/mratsim/constantine/tree/master/benchmarks-threadpool/fibonacci
//
// Build:
//   zig build-exe -femit-bin=build/ -OReleaseFast pkgs/threadpool/bench/fib_std_io_threaded.zig
//   Z4_NUM_THREADS=16 ./build/fib_std_io_threaded

const std = @import("std");
const Io = std.Io;

fn fib(io: Io, n: u32) u64 {
    if (n < 2) return n;

    var x = io.async(fib, .{ io, n - 1 });
    const y = fib(io, n - 2);
    return x.await(io) + y;
}

pub fn main(init: std.process.Init) !void {
    var w = std.Io.File.stdout().writer(init.io, &.{});
    const stdout = &w.interface;

    var n: u32 = 40;
    var nthreads = std.Thread.getCpuCount() catch 1;

    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    const exeName = argv[0];

    if (argv.len == 1) {
        try stdout.print("Usage: {s} <n-th fibonacci number requested:{d}>\n", .{exeName, n});
        try stdout.print("Running with default n = {d}\n", .{n});
    } else if (argv.len == 2) {
        n = try std.fmt.parseInt(u32, argv[1], 10);
    } else {
        try stdout.print("Usage: {s} <n-th fibonacci number requested:{d}>\n", .{exeName, n});
        std.process.exit(1);
    }

    if (init.environ_map.get("Z4_NUM_THREADS")) |t| {
        nthreads = try std.fmt.parseInt(usize, t, 10);
        if (nthreads <= 0) nthreads = 1;
    }

    // Custom Io.Threaded backend with customized number of threads
    var threaded: Io.Threaded = .init(
        std.heap.smp_allocator,
        .{
            .async_limit = .limited(nthreads - 1),
        }
    );
    defer threaded.deinit();
    const io = threaded.io();

    const start = Io.Clock.Timestamp.now(io, .awake);
    const f = fib(io, n);
    const stop = Io.Clock.Timestamp.now(io, .awake);
    const ms = @as(f64, @floatFromInt(start.durationTo(stop).raw.nanoseconds)) / 1e6;

    std.debug.print("--------------------------------------------------------------------------\n", .{});
    std.debug.print("Scheduler:                                    std.Io.Threaded (Future)\n", .{});
    std.debug.print("Benchmark:                                    Fibonacci\n", .{});
    std.debug.print("Threads:                                      {d}\n", .{nthreads});
    std.debug.print("Time(ms)                                      {d:.3}\n", .{ms});
    std.debug.print("--------------------------------------------------------------------------\n", .{});
    std.debug.print("n requested:                                  {d}\n", .{n});
    std.debug.print("result:                                       {d}\n", .{f});
}
