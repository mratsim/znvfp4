// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Ring buffer over caller-provided storage
// -----------------------------------------------------------------------

const std = @import("std");
const Io = std.Io;

const SlotState = enum(u32) {
    available,
    wip,
    ready,
};

/// Readiness metadata for the ringbuffer slots
/// We keep them separated by a cache-line or two (64B on x86, 128B on ARM)
/// to avoid hammering the same cache-line by both producers and the consumer
/// align(128) means we don't need an explicit padding
const SlotMeta = struct {
    state: std.atomic.Value(SlotState) align(128) = .init(.available),
};

pub const Slot = struct {
    index: usize,
    view: []align(128) u8,
};

pub fn getRingBufferSize(
    num_chunks: usize,
    num_extra_buffering_chunks: usize,
    chunk_size: usize,
) usize {
    const num_slots = num_chunks + num_extra_buffering_chunks;
    return num_slots * (@sizeOf(SlotMeta) + chunk_size);
}

/// MPSC RingBuffer
/// Lifecycle:
///
/// Producers call
/// - producerReserveBlocking -> Slot{ .index: usize, view: []align(128) u8}
/// - producerPublish(Slot)
///
/// Consumer call
/// - consumerReadBlocking -> []u8
/// - consumerFinish(consumedBytes)
///
/// consumerReadBlocking awaits until a producer publishes the next slot
/// producerReserveBlocking awaits until a consumer finish reading the next slot
pub const MpscRingBuffer = struct {
    slot_states: []SlotMeta,
    buffer: []align(128) u8,
    chunk_size: usize,
    num_slots: usize,

    // Consumer cacheline
    front: usize align(128),
    consumed_len: usize,

    // Shared cacheline
    free_slots: Io.Semaphore align(128),
    occupied: std.atomic.Value(usize),
    processed_len: std.atomic.Value(usize),

    // Producer cache-line
    back: std.atomic.Value(usize) align(128),

    pub fn init(
        buffer: []align(128) u8,
        num_chunks: usize,
        num_extra_buffering_chunks: usize,
        chunk_size: usize,
    ) error{ InvalidChunkSize, InvalidBufferSize }!MpscRingBuffer {
        if (chunk_size == 0 or chunk_size % 128 != 0) {
            return error.InvalidChunkSize;
        }

        const num_slots = num_chunks + num_extra_buffering_chunks;
        if (buffer.len < getRingBufferSize(num_chunks, num_extra_buffering_chunks, chunk_size)) {
            return error.InvalidBufferSize;
        }

        const meta_bytes = num_slots * @sizeOf(SlotMeta);
        const slot_states: []SlotMeta = @ptrCast(@alignCast(buffer[0..meta_bytes]));
        for (slot_states) |*meta| {
            meta.* = .{};
        }

        return .{
            .slot_states = slot_states,
            .buffer = @as([]align(128) u8, @alignCast(buffer[meta_bytes..])),
            .chunk_size = chunk_size,
            .num_slots = num_slots,
            .front = 0,
            .consumed_len = 0,
            .free_slots = .{ .permits = num_slots },
            .occupied = .init(0),
            .processed_len = .init(0),
            .back = .init(0),
        };
    }

    /// Reserve a slot for writing in the ringbuffer.
    /// We assume that all chunks besides the tail use the full chunk_size
    pub fn producerReserveBlocking(
        self: *MpscRingBuffer,
        io: Io,
        chunk_len: usize,
    ) (Io.Cancelable || error{InvalidChunkSize})!Slot {
        if (chunk_len == 0 or chunk_len > self.chunk_size) {
            return error.InvalidChunkSize;
        }

        try self.free_slots.wait(io);

        const ticket = self.back.fetchAdd(1, .acq_rel);
        const slot_index = ticket % self.num_slots;
        const view: []align(128) u8 = @alignCast(self.buffer[slot_index * self.chunk_size ..][0..self.chunk_size]);

        self.slot_states[slot_index].state.store(.wip, .release);
        _ = self.occupied.fetchAdd(1, .monotonic);
        _ = self.processed_len.fetchAdd(chunk_len, .monotonic);

        return .{
            .index = slot_index,
            .view = view,
        };
    }

    pub fn producerPublish(self: *MpscRingBuffer, io: Io, slot: Slot) void {
        self.slot_states[slot.index].state.store(.ready, .release);
        Io.futexWake(io, SlotState, &self.slot_states[slot.index].state.raw, 1);
    }

    pub fn consumerReadBlocking(
        self: *MpscRingBuffer,
        io: Io,
    ) Io.Cancelable![]const u8 {
        const slot_index = self.front;
        const state = &self.slot_states[slot_index].state;
        while (true) {
            const current = state.load(.acquire);
            if (current == .ready) {
                break;
            }
            try Io.futexWait(io, SlotState, &state.raw, current);
        }

        const cursor = self.consumed_len % self.chunk_size;
        const processed_len = self.processed_len.load(.monotonic);
        const remaining = processed_len - self.consumed_len;
        const available = @min(self.chunk_size - cursor, remaining);
        const view: []const u8 = self.buffer[slot_index * self.chunk_size ..][0..self.chunk_size];

        return view[cursor..][0..available];
    }

    pub fn consumerFinish(
        self: *MpscRingBuffer,
        io: Io,
        consumed_bytes: usize,
    ) error{ InternalErrorNotReady, InvalidConsumedBytes }!void {
        const slot_index = self.front;
        const state = &self.slot_states[slot_index].state;

        // That shouldn't happen since consumerReadBlocking blocks until ready
        if (state.load(.acquire) != .ready) {
            return error.InternalErrorNotReady;
        }

        const cursor = self.consumed_len % self.chunk_size;
        const processed_len = self.processed_len.load(.monotonic);
        const remaining = processed_len - self.consumed_len;
        const available = @min(self.chunk_size - cursor, remaining);
        if (consumed_bytes > available) {
            return error.InvalidConsumedBytes;
        }

        self.consumed_len += consumed_bytes;

        // Ringbuffer slot has been fully consumed
        // make it available to producers.
        if (consumed_bytes == available) {
            state.store(.available, .release);
            self.front = slot_index + 1;
            if (self.front == self.num_slots) {
                self.front = 0;
            }
            _ = self.occupied.fetchSub(1, .monotonic);
            self.free_slots.post(io);
        }
    }
};
