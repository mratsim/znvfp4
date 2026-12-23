// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// NVFP4 serial readers test
//
// Run from repo root:
//   zig test --dep transformers --dep tensors --dep safetensors -Mroot=pkgs/transformers/tests/quantizations/t_nvfp4_serial.zig --dep tensors --dep safetensors --dep ring_buffers -Mtransformers=pkgs/transformers/src/transformers.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig -Msafetensors=pkgs/safetensors/src/safetensors.zig -Mtensors=pkgs/tensors/src/tensors.zig

const std = @import("std");
const Io = std.Io;
const safetensors = @import("safetensors");
const tensors = @import("tensors");
const transformers = @import("transformers");
const quantizations = transformers.quantizations;

const DummyModel = struct {
    quantization_config: ?quantizations.QuantizationConfig = null,
};

pub fn testNvfp4SerialReader(comptime getReader: anytype) !void {
    const allocator = std.testing.allocator;
    var threaded: Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var collection = try safetensors.collections.SafetensorsCollection.open(
        allocator,
        io,
        "pkgs/transformers/tests/fixtures/nvfp4_blocks",
    );
    defer collection.deinit(io);

    const config_file = try std.Io.Dir.cwd().openFile(
        io,
        "pkgs/transformers/tests/fixtures/nvfp4_blocks/config.json",
        .{},
    );
    defer config_file.close(io);
    const config_buffer = try allocator.alloc(u8, 4096);
    defer allocator.free(config_buffer);
    var config_file_reader = config_file.reader(io, config_buffer);
    var json_reader = std.json.Reader.init(allocator, &config_file_reader.interface);
    defer json_reader.deinit();
    const parsed_config = try std.json.parseFromTokenSource(DummyModel, allocator, &json_reader, .{ .ignore_unknown_fields = true });
    defer parsed_config.deinit();

    const chunk_buffer = try allocator.alignedAlloc(
        tensors.bf16,
        std.mem.Alignment.fromByteUnits(32),
        48,
    );
    defer allocator.free(chunk_buffer);

    var reader = (try getReader(
        &collection,
        "nvfp4_weight",
        parsed_config.value,
        chunk_buffer,
    )) orelse @panic("missing tensor: nvfp4_weight");

    const expected = collection.getMmapView("nvfp4_weight_dequant_bf16") orelse @panic("missing tensor: nvfp4_weight_dequant_bf16");
    const output = try allocator.alloc(u8, expected.len);
    defer allocator.free(output);

    try reader.interface.readSliceAll(output);
    try std.testing.expectEqualSlices(u8, expected, output);
}

test "NVFP4 reference dequant std.Io.Reader" {
    try testNvfp4SerialReader(quantizations.getDequantReaderRef);
}

test "NVFP4 SIMD serial dequant std.Io.Reader" {
    try testNvfp4SerialReader(quantizations.getDequantSimdReader);
}
