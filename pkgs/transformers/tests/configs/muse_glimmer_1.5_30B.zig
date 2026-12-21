// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Muse Glimmer 1.5 30B config parsing from zstd stream
//
// Run from repo root:
//   zig test --dep transformers --dep tensors -Mroot=pkgs/transformers/tests/configs/muse_glimmer_1.5_30B.zig -Mtransformers=pkgs/transformers/src/transformers.zig -Mtensors=pkgs/tensors/src/tensors.zig

const std = @import("std");
const transformers = @import("transformers");
const MuseGlimmerConfig = transformers.muse_glimmer.MuseGlimmerConfig;
const AttentionKind = transformers.muse_glimmer.AttentionKind;

test "muse glimmer config parsing" {
    // We test pull-based stream readers chaining:
    //   File.Reader -> zstd.Decompress -> std.json.Reader
    // with fixed stack buffers

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const path = "pkgs/transformers/tests/configs/muse_glimmer_1.5_30B.json.zst";
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var file_buffer: [4096]u8 = undefined;
    var file_reader: std.Io.File.Reader = file.reader(io, &file_buffer);

    const window_len = 128 * 1024; // 128 KiB
    const zstd_buffer = try allocator.alloc(u8, window_len + std.compress.zstd.block_size_max);
    defer allocator.free(zstd_buffer);

    var zstd_stream: std.compress.zstd.Decompress = .init(
        &file_reader.interface,
        zstd_buffer,
        .{ .window_len = window_len }
    );

    const config = try MuseGlimmerConfig.parse(allocator, &zstd_stream.reader);
    defer allocator.free(config.layer_types);
    defer allocator.free(config.layer_rope_theta);

    try std.testing.expectEqual(@as(usize, 6656), config.hidden_size);
    try std.testing.expectEqual(@as(usize, 52), config.num_hidden_layers);
    try std.testing.expectEqual(@as(usize, 32), config.num_attention_heads);
    try std.testing.expectEqual(@as(usize, 2), config.num_key_value_heads);
    try std.testing.expectEqual(@as(usize, 128), config.head_dim);
    try std.testing.expectEqual(@as(usize, 19968), config.intermediate_size);
    try std.testing.expectEqual(@as(usize, 202048), config.vocab_size);
    try std.testing.expectEqual(@as(usize, 2048), config.sliding_window);

    try std.testing.expectEqual(@as(usize, 52), config.layer_types.len);
    try std.testing.expectEqual(@as(usize, 52), config.layer_rope_theta.len);
}
