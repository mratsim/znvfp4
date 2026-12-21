// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Ring buffer over caller-provided storage
// -----------------------------------------------------------------------

const std = @import("std");

pub fn getRingBufferSize(
    num_chunks: usize,
    num_extra_buffering_chunks: usize,
    chunk_size: usize,
) usize {
    return (num_chunks + num_extra_buffering_chunks) * chunk_size;
}

pub const RingBuffer = struct {
    buffer: []u8,
    chunk_size: usize,
    num_slots: usize,

    pub fn init(
        buffer: []u8,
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

        return .{
            .buffer = buffer,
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
