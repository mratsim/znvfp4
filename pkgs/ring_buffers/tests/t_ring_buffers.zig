// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Run from repo root:
//   zig test --dep ring_buffers -Mroot=pkgs/ring_buffers/tests/t_ring_buffers.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig

const std = @import("std");
const Io = std.Io;
const ring_buffers = @import("ring_buffers");

test "ring buffer slots and transfer" {
    const chunk_size = 256;
    const num_chunks = 2;
    const num_extra_buffering_chunks = 1;
    const total_size = ring_buffers.getRingBufferSize(
        num_chunks,
        num_extra_buffering_chunks,
        chunk_size,
    );
    try std.testing.expectEqual(@as(usize, 1152), total_size);

    var storage: [1152]u8 align(ring_buffers.MemAlign) = undefined;
    var ring = try ring_buffers.MpscRingBuffer.init(
        storage[0..],
        num_chunks,
        num_extra_buffering_chunks,
        chunk_size,
    );
    const io = std.testing.io;

    try std.testing.expectError(error.InvalidChunkSize, ring_buffers.MpscRingBuffer.init(storage[0..], num_chunks, num_extra_buffering_chunks, 0));
    try std.testing.expectError(error.InvalidChunkSize, ring_buffers.MpscRingBuffer.init(storage[0..], num_chunks, num_extra_buffering_chunks, 128 + 1));
    try std.testing.expectError(error.InvalidBufferSize, ring_buffers.MpscRingBuffer.init(storage[0..], num_chunks, num_extra_buffering_chunks, 512));
    try std.testing.expectError(error.InvalidChunkSize, ring.producerReserveBlocking(io, 0));
    try std.testing.expectError(error.InvalidChunkSize, ring.producerReserveBlocking(io, chunk_size + 1));

    const slot = try ring.producerReserveBlocking(io, chunk_size);
    try std.testing.expectEqual(chunk_size, slot.view.len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(slot.view.ptr) % 128);

    slot.view[0] = 1;
    slot.view[10] = 2;
    slot.view[255] = 3;
    ring.producerCommit(io, slot);

    const front = try ring.consumerReadBlocking(io);
    try std.testing.expectEqual(chunk_size, front.len);
    try std.testing.expectEqual(@as(u8, 1), front[0]);
    try ring.consumerCommit(io, 10); // Simulate consuming 10 bytes

    const rest = try ring.consumerReadBlocking(io);
    try std.testing.expectEqual(chunk_size - 10, rest.len); // consume the rest 256-10 bytes
    try std.testing.expectEqual(@as(u8, 2), rest[0]);
    try std.testing.expectEqual(@as(u8, 3), rest[chunk_size - 10 - 1]);
    try std.testing.expectError(error.InvalidConsumedBytes, ring.consumerCommit(io, rest.len + 1));
    try ring.consumerCommit(io, rest.len);
}
