// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Tensor metadata integration test
//
// Run from repo root:
//   zig test --dep tensors --dep engines -Mroot=pkgs/tensors/tests/t_tensors_metadata.zig -Mtensors=pkgs/tensors/src/tensors.zig -Mengines=pkgs/tensors/src/engines.zig

const std = @import("std");
const tensors = @import("tensors");
const engines = @import("engines");

test "tensor metadata" {
    const allocator = std.testing.allocator;
    const data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const engine = engines.CpuEngine{ .allocator = allocator };

    var tensor = try tensors.tensor(&engine, &data, &.{ 2, 3 });
    defer tensor.deinit();

    try std.testing.expectEqual(tensors.Dtype.kFp32, tensor.dtype);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, tensor.shape());
    try std.testing.expectEqualSlices(usize, &.{ 3, 1 }, tensor.strides());
    try std.testing.expectEqual(@as(usize, 0), tensor.offset());
}
