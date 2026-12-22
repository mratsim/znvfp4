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
