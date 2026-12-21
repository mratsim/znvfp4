// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Quantization format interfaces
// -----------------------------------------------------------------------
//
// Quantization codecs provide layer loaders and their deployment dtype.
// Codecs only own safetensors layout knowledge for their format.

const std = @import("std");
const tensors = @import("tensors");
const safetensors = @import("safetensors");
const layers = @import("layers.zig");

pub const QuantFormatKind = enum {
    qBf16,
    qNvfp4,
};

pub const LoadError = std.mem.Allocator.Error || error{
    TensorNotFound,
    InvalidQuantizedTensor,
};

/// Compile-time loader table for a concrete engine.
///
/// Codecs expose:
///   pub fn loaders(comptime Engine: type) quantizations.QuantLoaders(Engine)
pub fn QuantLoaders(comptime Engine: type) type {
    return struct {
        linear: *const fn (
            engine: Engine,
            view: *const safetensors.collections.SafetensorsCollection,
            prefix: []const u8,
        ) LoadError!layers.Linear,
        lm_head: *const fn (
            engine: Engine,
            view: *const safetensors.collections.SafetensorsCollection,
        ) LoadError!layers.LMHead,

        /// Model runtime dtype. This is important for example
        /// on Mac with M1/M2 chip that support Fp16 but not BF16
        /// or quant formats like EXL3 that dequant to Fp16
        ///
        /// This is also used for RMSNorm dequantization (but stored in Fp32)
        deploy_dtype: tensors.Dtype,
    };
}
