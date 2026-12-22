// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Run from repo root:
//   zig test --dep ring_buffers -Mroot=pkgs/ring_buffers/tests/t_ring_buffers_mt.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig
//
// Run with Thread sanitizer:
//   zig test -fsanitize-thread --dep ring_buffers -Mroot=pkgs/ring_buffers/tests/t_ring_buffers_mt.zig -Mring_buffers=pkgs/ring_buffers/src/mpsc_ring_buffers.zig

const std = @import("std");
const Io = std.Io;
const ring_buffers = @import("ring_buffers");

test "MPSC concurrent producers and consumer" {
    const chunk_size = 128;
    const num_slots = 2;
    const num_producers = 4;

    const allocator = std.testing.allocator;
    var threaded: Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const total_size = ring_buffers.getRingBufferSize(num_slots, 0, chunk_size);
    const storage = try allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(ring_buffers.MemAlign), total_size);
    defer allocator.free(storage);
    var ring = try ring_buffers.MpscRingBuffer.init(storage, num_slots, 0, chunk_size);

    const ProducerContext = struct {
        ring: *ring_buffers.MpscRingBuffer,
        io: Io,
        cur_chunk_len: usize,

        fn run(ctx: *@This()) anyerror!void {
            const slot = try ctx.ring.producerReserveBlocking(ctx.io, ctx.cur_chunk_len);
            for (slot.view[0..ctx.cur_chunk_len], 0..) |*byte, i| {
                byte.* = @intCast(slot.index * ctx.cur_chunk_len + i);
            }
            ctx.ring.producerCommit(ctx.io, slot);
        }
    };

    const ConsumerContext = struct {
        ring: *ring_buffers.MpscRingBuffer,
        io: Io,

        fn run(ctx: *@This()) anyerror!void {
            var value: usize = 0;
            while (true) {
                const bytes = ctx.ring.consumerReadBlocking(ctx.io) catch |err| switch (err) {
                    error.EndOfStream => return,
                    else => return err,
                };
                for (bytes) |byte| {
                    const expected: u8 = @truncate(value);
                    try std.testing.expectEqual(expected, byte);
                    value += 1;
                }
                try ctx.ring.consumerCommit(ctx.io, bytes.len);
            }
        }
    };

    const producer_ctxs = try allocator.alloc(ProducerContext, num_producers);
    defer allocator.free(producer_ctxs);
    for (producer_ctxs) |*ctx| {
        ctx.* = .{
            .ring = &ring,
            .io = io,
            .cur_chunk_len = chunk_size,
        };
    }
    var consumer_ctx: ConsumerContext = .{
        .ring = &ring,
        .io = io,
    };

    const futures = try allocator.alloc(Io.Future(anyerror!void), num_producers);
    defer allocator.free(futures);
    var spawned: usize = 0;
    defer {
        for (futures[0..spawned]) |*future| {
            _ = future.cancel(io) catch {};
        }
    }
    for (futures, producer_ctxs) |*future, *ctx| {
        future.* = io.async(ProducerContext.run, .{ctx});
        spawned += 1;
    }

    var consumer = io.async(ConsumerContext.run, .{&consumer_ctx});
    defer consumer.cancel(io) catch {};

    for (futures[0..spawned]) |*future| {
        try future.await(io);
    }
    ring.producerFinalize(io);
    try consumer.await(io);
}
