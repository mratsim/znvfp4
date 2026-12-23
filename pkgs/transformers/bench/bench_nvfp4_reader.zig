// NVFP4MtReader throughput benchmark vs memcpy
//
// Run from repo root:
//   zig build-exe -OReleaseFast --dep transformers --dep tensors --dep safetensors --dep ring_buffers -Mroot=pkgs/transformers/bench/bench_nvfp4_reader.zig --dep tensors --dep safetensors --dep ring_buffers -Mtransformers=pkgs/transformers/src/transformers.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig -Msafetensors=pkgs/safetensors/src/safetensors.zig -Mtensors=pkgs/tensors/src/tensors.zig -femit-bin=build/bench_nvfp4_reader
//   ./build/bench_nvfp4_reader [samples]
//
// Zig defaults to -march=native if you don't pass a target triple
// so it will use the best SIMD available on the host CPU

const std = @import("std");
const Io = std.Io;
const safetensors = @import("safetensors");
const tensors = @import("tensors");
const ring_buffers = @import("ring_buffers");
const transformers = @import("transformers");
const quantizations = transformers.quantizations;

const DummyModel = struct {
    quantization_config: ?quantizations.QuantizationConfig = null,
};

const bench_dir = "pkgs/transformers/bench/bench_nvfp4_reader";
const model_path = bench_dir ++ "/model.safetensors";
const header_path = bench_dir ++ "/header.json";
const config_path = bench_dir ++ "/config.json";

const rows: usize = 434028;
const cols: usize = 4096;
const output_bytes = rows * cols * @sizeOf(tensors.bf16);
const total_blocks = rows * cols / 16;
const weight_bytes = total_blocks * 8;
const scale_bytes = total_blocks;
const input_bytes = weight_bytes + scale_bytes + @sizeOf(f32);

const chunk_sizes = [_]usize{ 4096, 16384, 65536 };
const num_extra_buffering_chunks: usize = 4;

// PCIe bandwidth uses 128b/130b encoding: GT/s * lanes * 128/130 / 8
const pcie_gen5_x4_gb_s = 32.0 * 4.0 * 128.0 / 130.0 / 8.0;
const pcie_gen4_x4_gb_s = 16.0 * 4.0 * 128.0 / 130.0 / 8.0;

const Benchmark = struct {
    allocator: std.mem.Allocator,
    io: Io,
    collection: *const safetensors.collections.SafetensorsCollection,
    config: DummyModel,
    source: []u8,
    output: []u8,
    chunk_buffer: []align(32) tensors.bf16,
    ring_storage: []align(ring_buffers.MemAlign) u8,
    num_workers: usize,
    chunk_size: usize,
};

fn bench(
    stdout: *Io.Writer,
    label: []const u8,
    n_samples: usize,
    op_input_bytes: usize,
    op_output_bytes: usize,
    ctx: *Benchmark,
    comptime op: fn (*Benchmark) anyerror!void,
) !f64 {
    var total_ns: f64 = 0;
    for (0..n_samples) |_| {
        const start = Io.Clock.Timestamp.now(ctx.io, .awake);
        try op(ctx);
        const stop = Io.Clock.Timestamp.now(ctx.io, .awake);
        total_ns += @as(f64, @floatFromInt(start.durationTo(stop).raw.nanoseconds));
    }
    const mean_s = total_ns / @as(f64, @floatFromInt(n_samples)) / 1e9;
    const input_gib_s = @as(f64, @floatFromInt(op_input_bytes)) / (1024.0 * 1024.0 * 1024.0) / mean_s;
    const output_gib_s = @as(f64, @floatFromInt(op_output_bytes)) / (1024.0 * 1024.0 * 1024.0) / mean_s;
    try stdout.print(
        "{s:<26} {d:>8.3}  {d:>11.2}  {d:>12.2}\n",
        .{ label, mean_s * 1e3, input_gib_s, output_gib_s },
    );
    return mean_s;
}

fn benchMemcpy(ctx: *Benchmark) !void {
    @memcpy(ctx.output, ctx.source);
    std.mem.doNotOptimizeAway(ctx.output);
}

fn runReader(ctx: *Benchmark, comptime getReader: anytype) !void {
    var ring = try ring_buffers.MpscRingBuffer.init(
        ctx.ring_storage,
        ctx.num_workers,
        num_extra_buffering_chunks,
        ctx.chunk_size,
    );
    const reader = (try getReader(
        ctx.allocator,
        ctx.io,
        &ring,
        ctx.collection,
        "nvfp4_weight",
        ctx.config,
        .{ .num_workers = ctx.num_workers },
    )) orelse @panic("missing tensor: nvfp4_weight");
    defer reader.deinit();
    try reader.interface.readSliceAll(ctx.output);
    std.mem.doNotOptimizeAway(ctx.output);
}

fn benchReader(ctx: *Benchmark) !void {
    try runReader(ctx, quantizations.getDequantMtReader);
}

fn benchReaderSimd(ctx: *Benchmark) !void {
    try runReader(ctx, quantizations.getDequantMtSimdReader);
}

fn benchReaderRef(ctx: *Benchmark) !void {
    var reader = (try quantizations.getDequantReaderRef(
        ctx.collection,
        "nvfp4_weight",
        ctx.config,
        ctx.chunk_buffer[0 .. ctx.chunk_size / @sizeOf(tensors.bf16)],
    )) orelse @panic("missing tensor: nvfp4_weight");
    try reader.interface.readSliceAll(ctx.output);
    std.mem.doNotOptimizeAway(ctx.output);
}

fn benchReaderSimdSerial(ctx: *Benchmark) !void {
    var reader = (try quantizations.getDequantSimdReader(
        ctx.collection,
        "nvfp4_weight",
        ctx.config,
        ctx.chunk_buffer[0 .. ctx.chunk_size / @sizeOf(tensors.bf16)],
    )) orelse @panic("missing tensor: nvfp4_weight");
    try reader.interface.readSliceAll(ctx.output);
    std.mem.doNotOptimizeAway(ctx.output);
}

fn genModel(allocator: std.mem.Allocator, io: Io) !void {
    const cwd = std.Io.Dir.cwd();
    const model_stat = cwd.statFile(io, model_path, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (model_stat != null) {
        return;
    }

    const header = try cwd.readFileAlloc(io, header_path, allocator, .limited(4096));
    defer allocator.free(header);
    const header_padded_len = std.mem.alignForward(usize, header.len, 8);

    const model_file = try cwd.createFile(io, model_path, .{});
    defer model_file.close(io);
    const write_buffer = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(write_buffer);
    var file_writer = model_file.writerStreaming(io, write_buffer);
    const writer = &file_writer.interface;

    try writer.writeInt(u64, @intCast(header_padded_len), .little);
    try writer.writeAll(header);
    try writer.splatByteAll(' ', header_padded_len - header.len);
    try writer.splatByteAll(0b0010_0001, weight_bytes);              // [high = 2 -> 1.0, low = 1 -> 0.5]
    try writer.splatByteAll(0x7e, scale_bytes);                      // 448 -> max scale
    try writer.writeInt(u32, @bitCast(@as(f32, 1.0)), .little);
    try writer.flush();
}

fn loadConfig(allocator: std.mem.Allocator, io: Io) !std.json.Parsed(DummyModel) {
    const cwd = std.Io.Dir.cwd();
    const config_file = try cwd.openFile(io, config_path, .{});
    defer config_file.close(io);

    const config_buffer = try allocator.alloc(u8, 4096);
    defer allocator.free(config_buffer);
    var file_reader = config_file.reader(io, config_buffer);
    var json_reader = std.json.Reader.init(allocator, &file_reader.interface);
    defer json_reader.deinit();

    return std.json.parseFromTokenSource(DummyModel, allocator, &json_reader, .{ .ignore_unknown_fields = true });
}

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    const io = init.io;

    var stdout_writer = std.Io.File.stdout().writer(io, &.{});
    const stdout = &stdout_writer.interface;

    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    var samples: usize = 3;
    if (argv.len > 2) {
        try stdout.print("Usage: {s} [samples]\n", .{argv[0]});
        std.process.exit(1);
    }
    if (argv.len == 2) {
        samples = try std.fmt.parseInt(usize, argv[1], 10);
    }

    try genModel(allocator, io);
    var collection = try safetensors.collections.SafetensorsCollection.open(allocator, io, bench_dir);
    defer collection.deinit(io);
    const parsed_config = try loadConfig(allocator, io);
    defer parsed_config.deinit();

    const source = try allocator.alloc(u8, output_bytes);
    defer allocator.free(source);
    const output = try allocator.alloc(u8, output_bytes);
    defer allocator.free(output);
    const chunk_buffer = try allocator.alignedAlloc(
        tensors.bf16,
        std.mem.Alignment.fromByteUnits(32),
        chunk_sizes[chunk_sizes.len - 1] / @sizeOf(tensors.bf16),
    );
    defer allocator.free(chunk_buffer);
    @memset(source, 0x42);

    const num_workers = @max((std.Thread.getCpuCount() catch 1) - 1, 1);
    const ring_storage = try allocator.alignedAlloc(
        u8,
        std.mem.Alignment.fromByteUnits(ring_buffers.MemAlign),
        ring_buffers.getRingBufferSize(num_workers, num_extra_buffering_chunks, chunk_sizes[chunk_sizes.len - 1]),
    );
    defer allocator.free(ring_storage);

    var ctx = Benchmark{
        .allocator = allocator,
        .io = io,
        .collection = &collection,
        .config = parsed_config.value,
        .source = source,
        .output = output,
        .chunk_buffer = chunk_buffer,
        .ring_storage = ring_storage,
        .num_workers = num_workers,
        .chunk_size = chunk_sizes[0],
    };

    try benchMemcpy(&ctx);
    for (chunk_sizes) |chunk_size| {
        ctx.chunk_size = chunk_size;
        try benchReaderRef(&ctx);
        try benchReaderSimdSerial(&ctx);
        try benchReader(&ctx);
        try benchReaderSimd(&ctx);
    }

    try stdout.print("=== NVFP4RefReader / NVFP4SimdReader / NVFP4MtReader / NVFP4MtSimdReader throughput ({d} samples x {d:.0}GB) ===\n", .{ samples, @as(f64, @floatFromInt(input_bytes)) / 1e9 });
    try stdout.print("Tensor: [{d}, {d}] NVFP4 {d} bytes -> {d} BF16 bytes\n\n", .{ rows, cols, input_bytes, output_bytes });
    try stdout.print("{s:<26} {s:>8}  {s:>11}  {s:>12}\n", .{ "Operation", "ms", "input GiB/s", "output GiB/s" });

    _ = try bench(stdout, "memcpy", samples, output_bytes, output_bytes, &ctx, benchMemcpy);
    for (chunk_sizes) |chunk_size| {
        ctx.chunk_size = chunk_size;
        var label_buffer: [32]u8 = undefined;

        const ref_label = try std.fmt.bufPrint(&label_buffer, "NVFP4RefReader {d}", .{chunk_size});
        _ = try bench(stdout, ref_label, samples, input_bytes, output_bytes, &ctx, benchReaderRef);

        const simd_label = try std.fmt.bufPrint(&label_buffer, "NVFP4SimdReader {d}", .{chunk_size});
        _ = try bench(stdout, simd_label, samples, input_bytes, output_bytes, &ctx, benchReaderSimdSerial);

        const mt_label = try std.fmt.bufPrint(&label_buffer, "NVFP4MtReader {d}", .{chunk_size});
        _ = try bench(stdout, mt_label, samples, input_bytes, output_bytes, &ctx, benchReader);

        const mt_simd_label = try std.fmt.bufPrint(&label_buffer, "NVFP4MtSimdReader {d}", .{chunk_size});
        _ = try bench(stdout, mt_simd_label, samples, input_bytes, output_bytes, &ctx, benchReaderSimd);
    }

    const gen5_read_ms = @as(f64, @floatFromInt(input_bytes)) / (pcie_gen5_x4_gb_s * 1e9) * 1e3;
    const gen4_read_ms = @as(f64, @floatFromInt(input_bytes)) / (pcie_gen4_x4_gb_s * 1e9) * 1e3;
    try stdout.print("\nNVMe PCIe reference\n", .{});
    try stdout.print("--------------------\n", .{});
    try stdout.print("PCIe Gen5 x4:{d:>8.3} GB/s raw  {d:>7.3} ms/tensor\n", .{ pcie_gen5_x4_gb_s, gen5_read_ms });
    try stdout.print("PCIe Gen4 x4:{d:>8.3} GB/s raw  {d:>7.3} ms/tensor\n", .{ pcie_gen4_x4_gb_s, gen4_read_ms });
}
