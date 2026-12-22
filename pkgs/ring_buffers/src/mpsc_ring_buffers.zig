// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Ring buffer over caller-provided storage
// -----------------------------------------------------------------------

const std = @import("std");
const Io = std.Io;

pub const MemAlign = 128;

const SlotState = enum(u32) {
    available,
    wip,
    ready,
};

/// Readiness metadata for the ringbuffer slots
/// We keep them separated by a cache-line or two (64B on x86, 128B on ARM)
/// to avoid hammering the same cache-line by both producers and the consumer
/// align(MemAlign) means we don't need an explicit padding
const SlotMeta = struct {
    state: std.atomic.Value(SlotState) align(MemAlign) = .init(.available),
};

pub const Slot = struct {
    index: usize,
    view: []align(MemAlign) u8,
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
/// - producerReserveBlocking -> Slot{ .index: usize, view: []align(MemAlign) u8}
/// - producerCommit(Slot)
/// - producerFinalize
///
/// Consumer call
/// - consumerReadBlocking -> []u8 (or error.EndOfStream after producerFinalize)
/// - consumerCommit(consumedBytes)
///
/// consumerReadBlocking awaits until a producer publishes the next slot
/// producerReserveBlocking awaits until a consumer finish reading the next slot
pub const MpscRingBuffer = struct {
    slot_states: []SlotMeta,
    buffer: []align(MemAlign) u8,
    chunk_size: usize,
    num_slots: usize,

    // Consumer cacheline
    front: usize align(MemAlign),
    consumed_len: usize,

    // Shared cacheline
    free_slots: Io.Semaphore align(MemAlign),
    occupied: std.atomic.Value(usize),
    processed_len: std.atomic.Value(usize),
    producer_finalized: std.atomic.Value(bool),
    wake_epoch: std.atomic.Value(u32),

    // Producer cache-line
    back: std.atomic.Value(usize) align(MemAlign),

    pub fn init(
        buffer: []align(MemAlign) u8,
        num_chunks: usize,
        num_extra_buffering_chunks: usize,
        chunk_size: usize,
    ) error{ InvalidChunkSize, InvalidBufferSize }!MpscRingBuffer {
        if (chunk_size == 0 or chunk_size % MemAlign != 0) {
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
            .buffer = @as([]align(MemAlign) u8, @alignCast(buffer[meta_bytes..])),
            .chunk_size = chunk_size,
            .num_slots = num_slots,
            .front = 0,
            .consumed_len = 0,
            .free_slots = .{ .permits = num_slots },
            .occupied = .init(0),
            .processed_len = .init(0),
            .producer_finalized = .init(false),
            .wake_epoch = .init(0),
            .back = .init(0),
        };
    }

    /// Reserve a slot for writing in the ringbuffer.
    /// We assume that all chunks besides the tail use the full chunk_size
    /// i.e. 0 < cur_chunk_len <= chunk_size
    pub fn producerReserveBlocking(
        self: *MpscRingBuffer,
        io: Io,
        cur_chunk_len: usize,
    ) (Io.Cancelable || error{ InvalidChunkSize, Finalized })!Slot {
        if (self.producer_finalized.load(.acquire)) {
            return error.Finalized;
        }
        const in_range = 0 < cur_chunk_len and cur_chunk_len <= self.chunk_size;
        if (!in_range) {
            return error.InvalidChunkSize;
        }

        try self.free_slots.wait(io);

        const ticket = self.back.fetchAdd(1, .acq_rel);
        const slot_index = ticket % self.num_slots;
        const view: []align(MemAlign) u8 = @alignCast(self.buffer[slot_index * self.chunk_size ..][0..self.chunk_size]);

        self.slot_states[slot_index].state.store(.wip, .release);
        _ = self.occupied.fetchAdd(1, .monotonic);
        _ = self.processed_len.fetchAdd(cur_chunk_len, .monotonic);

        return .{
            .index = slot_index,
            .view = view,
        };
    }

    pub fn producerCommit(self: *MpscRingBuffer, io: Io, slot: Slot) void {
        self.slot_states[slot.index].state.store(.ready, .release);
        _ = self.wake_epoch.fetchAdd(1, .release);
        Io.futexWake(io, u32, &self.wake_epoch.raw, 1);
    }

    pub fn producerFinalize(self: *MpscRingBuffer, io: Io) void {
        self.producer_finalized.store(true, .release);
        _ = self.wake_epoch.fetchAdd(1, .release);
        Io.futexWake(io, u32, &self.wake_epoch.raw, 1);
    }

    pub fn consumerReadBlocking(
        self: *MpscRingBuffer,
        io: Io,
    ) (Io.Cancelable || error{EndOfStream})![]const u8 {
        const slot_index = self.front;
        const state = &self.slot_states[slot_index].state;
        while (true) {
            const epoch = self.wake_epoch.load(.acquire);
            const current = state.load(.acquire);
            if (current == .ready) {
                break;
            }
            if (self.producer_finalized.load(.acquire) and self.consumed_len == self.processed_len.load(.monotonic)) {
                return error.EndOfStream;
            }
            try Io.futexWait(io, u32, &self.wake_epoch.raw, epoch);
        }

        const cursor = self.consumed_len % self.chunk_size;
        const processed_len = self.processed_len.load(.monotonic);
        const remaining = processed_len - self.consumed_len;
        const available = @min(self.chunk_size - cursor, remaining);
        const view: []const u8 = self.buffer[slot_index * self.chunk_size ..][0..self.chunk_size];

        return view[cursor..][0..available];
    }

    pub fn consumerCommit(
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
