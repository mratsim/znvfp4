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
    const allocator = std.testing.allocator;
    const compressed = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "pkgs/transformers/tests/configs/muse_glimmer_1.5_30B.json.zst",
        allocator,
        .limited(1 << 20), // 1 MiB, prevents decompression bombs
    );
    defer allocator.free(compressed);

    const window_len = 128 * 1024; // 128 KiB
    const zstd_buffer = try allocator.alloc(u8, window_len + std.compress.zstd.block_size_max);
    defer allocator.free(zstd_buffer);

    var input: std.Io.Reader = .fixed(compressed);
    var zstd_stream: std.compress.zstd.Decompress = .init(&input, zstd_buffer, .{
        .window_len = window_len,
    });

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
