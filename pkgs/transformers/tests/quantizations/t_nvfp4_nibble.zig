// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// NVFP4 nibble dequantization fixture test
//
// Run from repo root:
//   zig test --dep transformers --dep tensors --dep safetensors -Mroot=pkgs/transformers/tests/quantizations/t_nvfp4_nibble.zig --dep tensors --dep safetensors -Mtransformers=pkgs/transformers/src/transformers.zig -Msafetensors=pkgs/safetensors/src/safetensors.zig -Mtensors=pkgs/tensors/src/tensors.zig

const std = @import("std");
const safetensors = @import("safetensors");
const tensors = @import("tensors");
const quant_nvfp4 = @import("transformers").quant_nvfp4;

test "NVFP4 nibble dequantization from fixture" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const path = "pkgs/transformers/tests/fixtures/nvfp4_nibble.safetensors";
    var st = try safetensors.SafeTensor.open(allocator, io, path);
    defer st.deinit(io);

    const weight_view = st.getMmapView("nvfp4_weight") orelse @panic("missing tensor: nvfp4_weight");
    const weight: *const [8]u8 = weight_view[0..8];

    const block_scale_view = st.getMmapView("nvfp4_weight_scale") orelse @panic("missing tensor: nvfp4_weight_scale");
    const global_scale_view = st.getMmapView("nvfp4_weight_scale_2") orelse @panic("missing tensor: nvfp4_weight_scale_2");
    const global_scale: f32 = @bitCast(std.mem.readInt(u32, global_scale_view[0..4], .little));

    const expected_view = st.getMmapView("nvfp4_weight_dequant_bf16") orelse @panic("missing tensor: nvfp4_weight_dequant_bf16");

    var out: [16]tensors.bf16 = undefined;
    quant_nvfp4.dequantize_nvfp4_nibble(&out, weight, block_scale_view[0], global_scale);

    for (out, 0..) |computed, i| {
        const expected = std.mem.readInt(u16, expected_view[i * 2 ..][0..2], .little);
        try std.testing.expectEqual(expected, computed.bits);
    }
}
