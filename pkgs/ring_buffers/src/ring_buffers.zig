// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Ring buffer over caller-provided storage
// -----------------------------------------------------------------------

const std = @import("std");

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

pub fn getRingBufferSize(
    num_chunks: usize,
    num_extra_buffering_chunks: usize,
    chunk_size: usize,
) usize {
    const num_slots = num_chunks + num_extra_buffering_chunks;
    return num_slots * (@sizeOf(SlotMeta) + chunk_size);
}

pub const RingBuffer = struct {
    slot_states: []SlotMeta,
    buffer: []u8,
    chunk_size: usize,
    num_slots: usize,

    pub fn init(
        buffer: []align(128) u8,
        num_chunks: usize,
        num_extra_buffering_chunks: usize,
        chunk_size: usize,
    ) error{ InvalidChunkSize, InvalidBufferSize }!RingBuffer {
        if (chunk_size == 0) {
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
            .buffer = buffer[meta_bytes..],
            .chunk_size = chunk_size,
            .num_slots = num_slots,
        };
    }

    pub fn getSlot(self: *const RingBuffer, index: usize) error{InvalidSlotIndex}![]u8 {
        if (index >= self.num_slots) {
            return error.InvalidSlotIndex;
        }

        return self.buffer[index * self.chunk_size ..][0..self.chunk_size];
    }
};
