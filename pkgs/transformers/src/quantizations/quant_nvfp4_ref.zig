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
const quantizations = @import("../quantizations.zig");

// From modelopt/torch/quantization/qtensor/nvfp4_tensor.py
// This applies to both MXFP4 and NVFP4
const fp4_e2m1_dequant_LUT: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

// OCP 8-bit Floating Point Specification (OFP8)
// https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1/
//
// Fp8 formats for deep learning
// Nvidia,m Arm, Intel, 2022
// https://arxiv.org/pdf/2209.05433
fn fp8_e4m3fn_to_fp32(byte: u8) f32 {
    const sign = @as(u32, byte & 0x80) << 24;
    const exp = @as(u32, byte >> 3) & 0x0F;
    const man = @as(u32, byte & 0x07);

    const normal_bits = sign | ((exp + 120) << 23) | (man << 20);
    const subnormal_bits = sign | @as(u32, @bitCast(@as(f32, @floatFromInt(man)) * (1.0 / 512.0)));
    const subnormal_mask: u32 = 0 -% @as(u32, @intFromBool(exp == 0));
    const value_bits = (subnormal_bits & subnormal_mask) | (normal_bits & ~subnormal_mask);

    const nan_bits = sign | 0x7FC00000;
    const nan_flag = @as(u32, @intFromBool(exp == 15)) & @as(u32, @intFromBool(man == 7));
    const nan_mask = 0 -% nan_flag;
    return @bitCast((nan_bits & nan_mask) | (value_bits & ~nan_mask));
}

pub fn dequantize_nvfp4_nibble(
    out: *[16]tensors.bf16,
    weight_fp4_e2m1: *const [8]u8,
    block_scale: u8,
    global_scale: f32,
) void {
    const scale = fp8_e4m3fn_to_fp32(block_scale) * global_scale;
    for (weight_fp4_e2m1, 0..) |byte, byte_idx| {
        const low = fp4_e2m1_dequant_LUT[byte & 0x0F];
        const high = fp4_e2m1_dequant_LUT[byte >> 4];
        out[byte_idx * 2] = tensors.fp32_to_bf16(low * scale);
        out[byte_idx * 2 + 1] = tensors.fp32_to_bf16(high * scale);
    }
}

pub fn dequantize_nvfp4(
    out: []tensors.bf16,
    weight_fp4_e2m1: []const u8,
    block_scales: []const u8,
    global_scale: f32,
) void {
    // In practice I am unaware of any LLM where the innermost dimension is not a multiple of 16
    if (out.len % 16 != 0) {
        @panic("quant_nvfp4_ref.zig: out length must be a multiple of 16");
    }
    const num_blocks = out.len / 16;
    if (weight_fp4_e2m1.len != num_blocks * 8) {
        @panic("quant_nvfp4_ref.zig: weight length must be 8 bytes per 16-element block");
    }
    if (block_scales.len != num_blocks) {
        @panic("quant_nvfp4_ref.zig: block scales length must be 1 byte per 16-element block");
    }
    for (0..num_blocks) |block_idx| {
        const block_out: *[16]tensors.bf16 = out[block_idx * 16 ..][0..16];
        const block_weight: *const [8]u8 = weight_fp4_e2m1[block_idx * 8 ..][0..8];
        dequantize_nvfp4_nibble(block_out, block_weight, block_scales[block_idx], global_scale);
    }
}

/// NVFP4 reader
///
/// Assumes output BF16
pub const NVFP4Reader = struct {
    interface: std.Io.Reader,
    allocator: std.mem.Allocator,

    // Consumer
    cur_chunk_consumer_pos: usize,

    // Producer metadata
    total_blocks: usize,
    chunk_size: usize,
    chunk_buffer: []tensors.bf16,

    // Producer state
    cur_block: usize,
    cur_chunk_producer_pos: usize,

    // Producer data
    weight: []const u8,
    block_scales: []const u8,
    global_scale: f32,

    pub fn init(
        allocator: std.mem.Allocator,
        stc: *const safetensors.collections.SafetensorsCollection,
        tensor_name: []const u8,
        options: quantizations.ReaderOptions,
    ) !?NVFP4Reader {
        const scale_name = try std.fmt.allocPrint(allocator, "{s}_scale", .{tensor_name});
        defer allocator.free(scale_name);
        const scale2_name = try std.fmt.allocPrint(allocator, "{s}_scale_2", .{tensor_name});
        defer allocator.free(scale2_name);

        const weight = stc.getMmapView(tensor_name) orelse {
            return null;
        };
        const block_scales = stc.getMmapView(scale_name) orelse {
            return null;
        };
        const global_scale_bytes = stc.getMmapView(scale2_name) orelse {
            return null;
        };
        if (global_scale_bytes.len != 4) {
            return null;
        }

        if (options.chunk_size == 0 or options.chunk_size % 32 != 0) {
            return error.InvalidChunkSize;
        }

        const global_scale: f32 = @bitCast(std.mem.readInt(u32, global_scale_bytes[0..4], .little));
        const chunk_buffer = try allocator.alloc(tensors.bf16, options.chunk_size / 2);
        errdefer allocator.free(chunk_buffer);

        return .{
            .interface = .{
                .vtable = &.{ .stream = stream },
                .buffer = @constCast(&.{}),
                .seek = 0,
                .end = 0,
            },
            .allocator = allocator,
            .weight = weight,
            .block_scales = block_scales,
            .global_scale = global_scale,
            .total_blocks = block_scales.len,
            .chunk_size = options.chunk_size,
            .chunk_buffer = chunk_buffer,
            .cur_block = 0,
            .cur_chunk_producer_pos = 0,
            .cur_chunk_consumer_pos = 0,
        };
    }

    pub fn deinit(self: *NVFP4Reader) void {
        self.allocator.free(self.chunk_buffer);
    }

    fn stream(
        r: *std.Io.Reader,
        w: *std.Io.Writer,
        limit: std.Io.Limit,
    ) std.Io.Reader.StreamError!usize {
        const self: *NVFP4Reader = @alignCast(@fieldParentPtr("interface", r));
        if (limit == .nothing) {
            return 0;
        }

        if (self.cur_chunk_consumer_pos == self.cur_chunk_producer_pos) {
            if (self.cur_block == self.total_blocks) {
                return error.EndOfStream;
            }

            const num_staged_blocks = @min(self.chunk_size / 32, self.total_blocks - self.cur_block); // 16 BF16 elements = 32B
            const out = self.chunk_buffer[0 .. num_staged_blocks * 16]; // one NVFP4 encodes 16 elements

            dequantize_nvfp4(
                out,
                self.weight[self.cur_block * 8 ..][0 .. num_staged_blocks * 8],
                self.block_scales[self.cur_block..][0..num_staged_blocks],
                self.global_scale,
            );

            self.cur_block += num_staged_blocks;
            self.cur_chunk_producer_pos = num_staged_blocks * 32;
            self.cur_chunk_consumer_pos = 0;
        }

        const chunk_bytes = std.mem.sliceAsBytes(self.chunk_buffer)[self.cur_chunk_consumer_pos..self.cur_chunk_producer_pos];
        const n = try w.write(limit.sliceConst(chunk_bytes));
        self.cur_chunk_consumer_pos += n;
        return n;
    }
};
