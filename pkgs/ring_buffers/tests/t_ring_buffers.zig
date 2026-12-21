// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Run from repo root:
//   zig test --dep ring_buffers -Mroot=pkgs/ring_buffers/tests/t_ring_buffers.zig -Mring_buffers=pkgs/ring_buffers/src/ring_buffers.zig

const std = @import("std");
const ring_buffers = @import("ring_buffers");

test "ring buffer slots" {
    const chunk_size = 256;
    const num_chunks = 2;
    const num_extra_buffering_chunks = 1;

    const total_size = ring_buffers.getRingBufferSize(
        num_chunks,
        num_extra_buffering_chunks,
        chunk_size,
    );
    try std.testing.expectEqual(@as(usize, 768), total_size);

    var storage: [768]u8 align(128) = undefined;
    const ring = try ring_buffers.RingBuffer.init(
        storage[0..],
        num_chunks,
        num_extra_buffering_chunks,
        chunk_size,
    );

    try std.testing.expectEqual(@as(usize, 3), ring.num_slots);
    try std.testing.expectEqual(@as(usize, chunk_size), (try ring.getSlot(0)).len);
    try std.testing.expectEqual(@as(usize, chunk_size), (try ring.getSlot(2)).len);

    (try ring.getSlot(1))[7] = 42;
    try std.testing.expectEqual(@as(u8, 42), (try ring.getSlot(1))[7]);

    try std.testing.expectError(error.InvalidChunkSize, ring_buffers.RingBuffer.init(storage[0..], num_chunks, num_extra_buffering_chunks, 0));
    try std.testing.expectError(error.InvalidBufferSize, ring_buffers.RingBuffer.init(storage[0..], num_chunks, num_extra_buffering_chunks, 512));
    try std.testing.expectError(error.InvalidSlotIndex, ring.getSlot(3));
}
