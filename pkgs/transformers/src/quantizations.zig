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
const ring_buffers = @import("ring_buffers");
const quant_nvfp4_mt = @import("quantizations/quant_nvfp4_mt.zig");
const quant_nvfp4_mt_simd = @import("quantizations/quant_nvfp4_mt_simd.zig");
const quant_nvfp4_ref = @import("quantizations/quant_nvfp4_ref.zig");
const quant_nvfp4_simd = @import("quantizations/quant_nvfp4_simd.zig");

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
            stc: *const safetensors.collections.SafetensorsCollection,
            prefix: []const u8,
        ) LoadError!layers.Linear,
        lm_head: *const fn (
            engine: Engine,
            stc: *const safetensors.collections.SafetensorsCollection,
        ) LoadError!layers.LMHead,

        /// Model runtime dtype. This is important for example
        /// on Mac with M1/M2 chip that support Fp16 but not BF16
        /// or quant formats like EXL3 that dequant to Fp16
        ///
        /// This is also used for RMSNorm dequantization (but stored in Fp32)
        deploy_dtype: tensors.Dtype,
    };
}

pub const QuantAlgo = enum {
    NVFP4,
    W4A16_NVFP4,
    MXFP8,
};

pub const LayerQuant = struct {
    quant_algo: QuantAlgo,
    group_size: usize,
};

pub const QuantizationConfig = struct {
    quantized_layers: std.json.ArrayHashMap(LayerQuant),

    pub fn isNvfp4(self: *const QuantizationConfig, tensor_name: []const u8) bool {
        const quantized_layers = self.quantized_layers.map;

        // config.json has "model.language_model.layers.0.mlp.gate_proj"
        // safetensor metadata has "model.language_model.layers.0.mlp.gate_proj.weight"
        var layer = quantized_layers.get(tensor_name);
        if (layer == null and std.mem.endsWith(u8, tensor_name, ".weight")) {
            layer = quantized_layers.get(tensor_name[0 .. tensor_name.len - ".weight".len]);
        }
        if (layer == null) {
            return false;
        }
        const quant = layer.?.quant_algo;
        return quant == .NVFP4 or quant == .W4A16_NVFP4;
    }
};

pub const ReaderOptions = struct {
    num_workers: ?usize = null,
    deploy_dtype: tensors.Dtype = .kBf16,
};

/// Get a std.io.Reader
///
/// At the moment this is specialized for NVFP4 and ignores other tensors for simplicity
/// dequantization is done at load time instead of on-the-fly during FFN / attention
pub fn getDequantReaderRef(
    stc: *const safetensors.collections.SafetensorsCollection,
    tensor_name: []const u8,
    config: anytype,
    chunk_buffer: []tensors.bf16,
) !?quant_nvfp4_ref.NVFP4RefReader {
    if (config.quantization_config) |quantization_config| {
        if (!quantization_config.isNvfp4(tensor_name)) {
            return null;
        }
        return quant_nvfp4_ref.NVFP4RefReader.init(stc, tensor_name, chunk_buffer);
    }
    return null;
}

pub fn getDequantSimdReader(
    stc: *const safetensors.collections.SafetensorsCollection,
    tensor_name: []const u8,
    config: anytype,
    chunk_buffer: []align(32) tensors.bf16,
) !?quant_nvfp4_simd.NVFP4SimdReader {
    if (config.quantization_config) |quantization_config| {
        if (!quantization_config.isNvfp4(tensor_name)) {
            return null;
        }
        return quant_nvfp4_simd.NVFP4SimdReader.init(stc, tensor_name, chunk_buffer);
    }
    return null;
}

pub fn getDequantMtReader(
    allocator: std.mem.Allocator,
    io: std.Io,
    ring: *ring_buffers.MpscRingBuffer,
    stc: *const safetensors.collections.SafetensorsCollection,
    tensor_name: []const u8,
    config: anytype,
    options: ReaderOptions,
) !?*quant_nvfp4_mt.NVFP4MtReader {
    if (config.quantization_config) |quantization_config| {
        if (!quantization_config.isNvfp4(tensor_name)) {
            return null;
        }
        return quant_nvfp4_mt.NVFP4MtReader.init(allocator, io, ring, stc, tensor_name, options);
    }
    return null;
}

pub fn getDequantMtSimdReader(
    allocator: std.mem.Allocator,
    io: std.Io,
    ring: *ring_buffers.MpscRingBuffer,
    stc: *const safetensors.collections.SafetensorsCollection,
    tensor_name: []const u8,
    config: anytype,
    options: ReaderOptions,
) !?*quant_nvfp4_mt_simd.NVFP4MtSimdReader {
    if (config.quantization_config) |quantization_config| {
        if (!quantization_config.isNvfp4(tensor_name)) {
            return null;
        }
        return quant_nvfp4_mt_simd.NVFP4MtSimdReader.init(allocator, io, ring, stc, tensor_name, options);
    }
    return null;
}

