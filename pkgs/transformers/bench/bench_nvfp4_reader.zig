// NVFP4Reader throughput benchmark vs memcpy
//
// Run from repo root:
//   zig build-exe -OReleaseFast --dep transformers --dep tensors --dep safetensors -Mroot=pkgs/transformers/bench/bench_nvfp4_reader.zig --dep tensors --dep safetensors -Mtransformers=pkgs/transformers/src/transformers.zig -Msafetensors=pkgs/safetensors/src/safetensors.zig -Mtensors=pkgs/tensors/src/tensors.zig -femit-bin=build/bench_nvfp4_reader
//   ./build/bench_nvfp4_reader [samples]

const std = @import("std");
const Io = std.Io;
const safetensors = @import("safetensors");
const tensors = @import("tensors");
const transformers = @import("transformers");
const quantizations = transformers.quantizations;

const DummyModel = struct {
    quantization_config: ?quantizations.QuantizationConfig = null,
};

const bench_dir = "pkgs/transformers/bench/bench_nvfp4_reader";
const model_path = bench_dir ++ "/model.safetensors";
const header_path = bench_dir ++ "/header.json";
const config_path = bench_dir ++ "/config.json";

const rows: usize = 1024;
const cols: usize = 4096;
const output_bytes = rows * cols * @sizeOf(tensors.bf16);
const total_blocks = rows * cols / 16;
const weight_bytes = total_blocks * 8;
const scale_bytes = total_blocks;

const Benchmark = struct {
    allocator: std.mem.Allocator,
    io: Io,
    collection: *const safetensors.collections.SafetensorsCollection,
    config: DummyModel,
    source: []u8,
    output: []u8,
};

fn bench(
    stdout: *Io.Writer,
    label: []const u8,
    n_samples: usize,
    op_bytes: usize,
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
    const gb_s = @as(f64, @floatFromInt(op_bytes)) / 1e9 / mean_s;
    const gib_s = @as(f64, @floatFromInt(op_bytes)) / (1024.0 * 1024.0 * 1024.0) / mean_s;
    try stdout.print(
        "{s:<26} {d:>7.3} ms  {d:>7.3} GB/s  {d:>7.2} GiB/s\n",
        .{ label, mean_s * 1e3, gb_s, gib_s },
    );
    return mean_s;
}

fn benchMemcpy(ctx: *Benchmark) !void {
    @memcpy(ctx.output, ctx.source);
    std.mem.doNotOptimizeAway(ctx.output);
}

fn benchReader(ctx: *Benchmark) !void {
    var reader = (try quantizations.getDequantReader(
        ctx.allocator,
        ctx.collection,
        "nvfp4_weight",
        ctx.config,
        .{},
    )) orelse @panic("missing tensor: nvfp4_weight");
    defer reader.deinit();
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
    var samples: usize = 50;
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
    @memset(source, 0x42);

    var ctx = Benchmark{
        .allocator = allocator,
        .io = io,
        .collection = &collection,
        .config = parsed_config.value,
        .source = source,
        .output = output,
    };

    try benchMemcpy(&ctx);
    try benchReader(&ctx);

    try stdout.print("=== NVFP4Reader throughput ({d} samples) ===\n", .{samples});
    try stdout.print("Tensor: [{d}, {d}] NVFP4 -> {d} BF16 bytes\n\n", .{ rows, cols, output_bytes });

    const memcpy_s = try bench(stdout, "memcpy", samples, output_bytes, &ctx, benchMemcpy);
    const reader_s = try bench(stdout, "NVFP4Reader", samples, output_bytes, &ctx, benchReader);
    try stdout.print("\nMemcpy / NVFP4Reader: {d:.2}x\n", .{reader_s / memcpy_s});
}
