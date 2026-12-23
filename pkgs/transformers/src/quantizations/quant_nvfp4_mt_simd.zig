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

// Zig defaults to -march=native if you don't pass a target triple

const std = @import("std");
const tensors = @import("tensors");
const safetensors = @import("safetensors");
const ring_buffers = @import("ring_buffers");
const quantizations = @import("../quantizations.zig");
const quant_nvfp4_ref = @import("quant_nvfp4_ref.zig");

const v8u8 = @Vector(8, u8);
const v16u8 = @Vector(16, u8);
const v16u32 = @Vector(16, u32);
const v16f32 = @Vector(16, f32);
const v16u16 = @Vector(16, u16);

inline fn fp32_to_bf16_simd(a: v16f32) v16u16 {
    const input: v16u32 = @bitCast(a);
    const sign: v16u16 = @truncate((input >> @as(v16u32, @splat(31))) & @as(v16u32, @splat(1)));
    const nan_bits: v16u16 = (sign << @as(v16u16, @splat(15))) | @as(v16u16, @splat(0x7FC0));
    const nan_mask = a != a;

    const rounded = fp32_to_bfloat16_rtne_simd(a);
    return @select(u16, nan_mask, nan_bits, rounded);
}

inline fn fp32_to_bfloat16_rtne_simd(a: v16f32) v16u16 {
    const input: v16u32 = @bitCast(a);
    const lsb: v16u32 = (input >> @as(v16u32, @splat(16))) & @as(v16u32, @splat(1));
    const rounding_bias: v16u32 = @as(v16u32, @splat(0x7fff)) + lsb;
    return @truncate((input +% rounding_bias) >> @as(v16u32, @splat(16)));
}

fn dequantize_nvfp4_nibble_simd(
    out: *align(32) [16]tensors.bf16,
    weight_fp4_e2m1: *const [8]u8,
    block_scale: u8,
    global_scale: f32,
) void {
    const bytes: v8u8 = @as(*align(1) const v8u8, @ptrCast(weight_fp4_e2m1)).*;
    const lo = bytes & @as(v8u8, @splat(0x0F));       // byte & 0x0F
    const hi = bytes >> @as(v8u8, @splat(4));         // byte >> 4

    // Interleave [lo0, hi0, lo1, hi1, ..., lo7, hi7]
    // to match {out[byte_idx * 2], out[byte_idx * 2 + 1], ...}
    const n = std.simd.interlace(.{ lo, hi });

    // FP4 E2M1 nibble:
    //   +---+----+----+---+
    //   | s | e₁ | e₀ | m |
    //   +---+----+----+---+
    //     3    2    1   0
    // s = sign, e = exponent (bias 1), m = mantissa
    // normal:   (1 + m/2) · 2ᵉ⁻¹
    // denormal: (m/2) · 2⁰
    const shift_sign_bit = @as(v16u32, @splat(31 - 3));                  // sign_bit_fp32(31) - sign_bit_fp4(3)
    const sign = (@as(v16u32, n) & @as(v16u32, @splat(0b1000))) << shift_sign_bit;
    const mag = n & @as(v16u8, @splat(0b0111));

    const lut = quant_nvfp4_ref.fp4_e2m1_dequant_LUT[0..8];              // Extract only the positive LUT
    const bit0 = (mag & @as(v16u8, @splat(1))) != @as(v16u8, @splat(0)); // mantissa m    0b001
    const bit1 = (mag & @as(v16u8, @splat(2))) != @as(v16u8, @splat(0)); // exponent e₀   0b010
    const bit2 = (mag & @as(v16u8, @splat(4))) != @as(v16u8, @splat(0)); // exponent e₁   0b100

    // Zig does not expose a gather instruction
    // ----------------------------------------
    // Selection tree (mag = e₁ e₀ m):
    //                                             magnitude
    //                    e₁=1 ┌───────────────────────┴───────────────────────┐ e₁=0
    //                         │                                               │
    //        e₀=1 ┌───────────┴───────────┐ e₀=0             e₀=1 ┌───────────┴───────────┐ e₀=0
    //             │                       │                       │                       │
    //   m=1 ┌─────┴─────┐ m=0   m=1 ┌─────┴─────┐ m=0   m=1 ┌─────┴─────┐ m=0   m=1 ┌─────┴─────┐ m=0
    //       │           │           │           │           │           │           │           │
    //    lut[7]      lut[6]      lut[5]      lut[4]      lut[3]      lut[2]      lut[1]      lut[0]
    const mag_e11 = @select(f32, bit0, @as(v16f32, @splat(lut[7])), @as(v16f32, @splat(lut[6])));
    const mag_e10 = @select(f32, bit0, @as(v16f32, @splat(lut[5])), @as(v16f32, @splat(lut[4])));
    const mag_e01 = @select(f32, bit0, @as(v16f32, @splat(lut[3])), @as(v16f32, @splat(lut[2])));
    const mag_e00 = @select(f32, bit0, @as(v16f32, @splat(lut[1])), @as(v16f32, @splat(lut[0])));
    const mag_e1 = @select(f32, bit1, mag_e11, mag_e10);
    const mag_e0 = @select(f32, bit1, mag_e01, mag_e00);
    const magnitude = @select(f32, bit2, mag_e1, mag_e0);

    const upcasted_fp4: v16f32 = @bitCast(@as(v16u32, @bitCast(magnitude)) | sign);

    const scale = quant_nvfp4_ref.fp8_e4m3fn_to_fp32(block_scale) * global_scale;
    const scaled = upcasted_fp4 * @as(v16f32, @splat(scale));

    @as(*align(32) v16u16, @ptrCast(out)).* = fp32_to_bf16_simd(scaled);
}

pub fn dequantize_nvfp4(
    out: []align(32) tensors.bf16,
    weight_fp4_e2m1: []const u8,
    block_scales: []const u8,
    global_scale: f32,
) void {
    // In practice I am unaware of any LLM where the innermost dimension is not a multiple of 16
    if (out.len % 16 != 0) {
        @panic("quant_nvfp4_mt_simd.zig: out length must be a multiple of 16");
    }
    const num_blocks = out.len / 16;
    if (weight_fp4_e2m1.len != num_blocks * 8) {
        @panic("quant_nvfp4_mt_simd.zig: weight length must be 8 bytes per 16-element block");
    }
    if (block_scales.len != num_blocks) {
        @panic("quant_nvfp4_mt_simd.zig: block scales length must be 1 byte per 16-element block");
    }

    // Steady state - unroll by 2
    var block_idx: usize = 0;
    while (block_idx + 2 <= num_blocks) : (block_idx += 2) {
        dequantize_nvfp4_nibble_simd(
            @alignCast(out[block_idx * 16 ..][0..16]),
            weight_fp4_e2m1[block_idx * 8 ..][0..8],
            block_scales[block_idx],
            global_scale,
        );
        dequantize_nvfp4_nibble_simd(
            @alignCast(out[block_idx * 16 + 16 ..][0..16]),
            weight_fp4_e2m1[block_idx * 8 + 8 ..][0..8],
            block_scales[block_idx + 1],
            global_scale,
        );
    }
    // epilogue
    if (block_idx < num_blocks) {
        dequantize_nvfp4_nibble_simd(
            @alignCast(out[block_idx * 16 ..][0..16]),
            weight_fp4_e2m1[block_idx * 8 ..][0..8],
            block_scales[block_idx],
            global_scale,
        );
    }
}

/// NVFP4 reader
///
/// Assumes output BF16
pub const NVFP4MtSimdReader = struct {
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
    //   We need the NVFP4MtSimdReader to be on the heap so it has a stable address for multithreading
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        ring: *ring_buffers.MpscRingBuffer,
        stc: *const safetensors.collections.SafetensorsCollection,
        tensor_name: []const u8,
        options: quantizations.ReaderOptions,
    ) !?*NVFP4MtSimdReader {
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

        const self = try allocator.create(NVFP4MtSimdReader);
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

    pub fn deinit(self: *NVFP4MtSimdReader) void {
        for (self.futures) |*future| {
            _ = future.cancel(self.io) catch {};
        }
        self.allocator.free(self.futures);
        self.allocator.destroy(self);
    }

    fn worker(self: *NVFP4MtSimdReader) anyerror!void {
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
            dequantize_nvfp4(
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
        const self: *NVFP4MtSimdReader = @alignCast(@fieldParentPtr("interface", r));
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
