// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// NVFP4 quantization codec
// -----------------------------------------------------------------------
//
// NVFP4 tensors are stored as a triple of safetensors entries:

//   Name            Serialized name   dtype       shape
//   ---------------------------------------------------------
//   original        weight             BF16       (..., N)
//   ---------------------------------------------------------
//   NVFP4 weight    weight               U8       (..., N/2)
//   block scales    weight_scale    F8_E4M3       (..., N/16)
//   global scale    weight_scale_2      F32       scalar
//
// For NVFP4A4 (4-bit activation)
//   input scale     input_scale        ?F32       optional scalar

const std = @import("std");
const tensors = @import("tensors");
const safetensors = @import("safetensors");
const ring_buffers = @import("ring_buffers");
const quantizations = @import("../quantizations.zig");
const quant_nvfp4_ref = @import("quant_nvfp4_ref.zig");

// From modelopt/torch/quantization/qtensor/nvfp4_tensor.py
// This applies to both MXFP4 and NVFP4
const fp4_e2m1_dequant_LUT: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// NVFP4 reader
///
/// Assumes output BF16
pub const NVFP4MtReader = struct {
    interface: std.Io.Reader,
    allocator: std.mem.Allocator,
    io: std.Io,

    ring: *ring_buffers.MpscRingBuffer,
    futures: []std.Io.Future(anyerror!void),
    producer_mutex: std.Io.Mutex = .init,

    // Producer metadata
    total_blocks: usize,
    chunk_size: usize,

    // Producer state
    cur_block: usize,

    // Producer data
    weight: []const u8,
    block_scales: []const u8,
    global_scale: f32,

    // Impl note:
    //   We need the NVFP4MtReader to be on the heap so it has a stable address for multithreading
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        ring: *ring_buffers.MpscRingBuffer,
        stc: *const safetensors.collections.SafetensorsCollection,
        tensor_name: []const u8,
        options: quantizations.ReaderOptions,
    ) !?*NVFP4MtReader {
        const weight = stc.getMmapView(tensor_name) orelse {
            return null;
        };
        // Small hack, we assume the buffer is large enough to store tensor names
        const name_buffer = ring.buffer;
        const block_scales = stc.getMmapView(try std.fmt.bufPrint(name_buffer, "{s}_scale", .{tensor_name})) orelse {
            return null;
        };
        const global_scale_bytes = stc.getMmapView(try std.fmt.bufPrint(name_buffer, "{s}_scale_2", .{tensor_name})) orelse {
            return null;
        };
        if (global_scale_bytes.len != 4) {
            return null;
        }

        const num_workers = options.num_workers orelse @max((std.Thread.getCpuCount() catch 1) - 1, 1);
        if (num_workers == 0) {
            return error.InvalidWorkerCount;
        }

        const global_scale: f32 = @bitCast(std.mem.readInt(u32, global_scale_bytes[0..4], .little));
        const futures = try allocator.alloc(std.Io.Future(anyerror!void), num_workers);
        errdefer allocator.free(futures);

        const self = try allocator.create(NVFP4MtReader);
        errdefer allocator.destroy(self);

        self.* = .{
            .interface = .{
                .vtable = &.{ .stream = stream },
                .buffer = @constCast(&.{}),
                .seek = 0,
                .end = 0,
            },
            .allocator = allocator,
            .io = io,
            .ring = ring,
            .futures = futures,
            .total_blocks = block_scales.len,
            .chunk_size = ring.chunk_size,
            .cur_block = 0,
            .weight = weight,
            .block_scales = block_scales,
            .global_scale = global_scale,
        };

        if (self.total_blocks == 0) {
            self.ring.producerFinalize(io);
        }
        for (self.futures) |*future| {
            future.* = io.async(worker, .{self});
        }
        return self;
    }

    pub fn deinit(self: *NVFP4MtReader) void {
        for (self.futures) |*future| {
            _ = future.cancel(self.io) catch {};
        }
        self.allocator.free(self.futures);
        self.allocator.destroy(self);
    }

    fn worker(self: *NVFP4MtReader) anyerror!void {
        while (true) {
            var slot: ring_buffers.Slot = undefined;
            var block_start: usize = undefined;
            var num_staged_blocks: usize = undefined;
            {
                try self.producer_mutex.lock(self.io);
                defer self.producer_mutex.unlock(self.io);

                if (self.cur_block == self.total_blocks) {
                    return;
                }

                num_staged_blocks = @min(self.chunk_size / 32, self.total_blocks - self.cur_block);
                const cur_chunk_len = num_staged_blocks * 32;
                slot = try self.ring.producerReserveBlocking(self.io, cur_chunk_len);
                block_start = self.cur_block;
                self.cur_block += num_staged_blocks;
                if (self.cur_block == self.total_blocks) {
                    self.ring.producerFinalize(self.io);
                }
            }

            const out = std.mem.bytesAsSlice(tensors.bf16, slot.view[0..num_staged_blocks * 32]);
            quant_nvfp4_ref.dequantize_nvfp4(
                out,
                self.weight[block_start * 8 ..][0 .. num_staged_blocks * 8],
                self.block_scales[block_start..][0..num_staged_blocks],
                self.global_scale,
            );
            self.ring.producerCommit(self.io, slot);
        }
    }

    fn stream(
        r: *std.Io.Reader,
        w: *std.Io.Writer,
        limit: std.Io.Limit,
    ) std.Io.Reader.StreamError!usize {
        const self: *NVFP4MtReader = @alignCast(@fieldParentPtr("interface", r));
        if (limit == .nothing) {
            return 0;
        }

        const bytes = self.ring.consumerReadBlocking(self.io) catch |err| switch (err) {
            error.EndOfStream => return error.EndOfStream,
            error.Canceled => return error.ReadFailed,
        };
        const n = try w.write(limit.sliceConst(bytes));
        self.ring.consumerCommit(self.io, n) catch |err| switch (err) {
            error.InternalErrorNotReady, error.InvalidConsumedBytes => return error.ReadFailed,
        };
        return n;
    }
};
