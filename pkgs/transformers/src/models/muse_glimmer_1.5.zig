// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

const std = @import("std");
const layers = @import("../layers.zig");
const quantizations = @import("../quantizations.zig");

pub const AttentionKind = enum {
    sliding_attention,
    full_attention,
};

pub const MuseGlimmerConfig = struct {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    sliding_window: usize,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    final_logit_softcapping: f64,
    qk_scale_factor: f64,
    output_multiplier: f64,
    layer_types: []AttentionKind,
    layer_rope_theta: []f64,
    quantization_config: ?quantizations.QuantizationConfig = null,

    const RawConfig = struct {
        text_config: MuseGlimmerConfig,
        quantization_config: ?quantizations.QuantizationConfig = null,
    };

    pub fn parse(allocator: std.mem.Allocator, reader: *std.Io.Reader) !MuseGlimmerConfig {
        var json_reader = std.json.Reader.init(allocator, reader);
        defer json_reader.deinit();

        const parsed = try std.json.parseFromTokenSourceLeaky(RawConfig, allocator, &json_reader, .{ .ignore_unknown_fields = true });
        var config = parsed.text_config;
        config.quantization_config = parsed.quantization_config;
        return config;
    }
};
pub const MuseGlimmerModel = struct {
    config: MuseGlimmerConfig,
    embed_tokens: layers.Embedding,
    layers: []layers.SandwichDecoderLayer,
    norm: layers.RMSNorm,
    lm_head: layers.LMHead,
    self_allocator: std.mem.Allocator,

    pub fn deinit(self: *MuseGlimmerModel) void {
        self.embed_tokens.weight.deinit();
        for (self.layers) |*layer| {
            layer.input_layernorm.weight.deinit();
            layer.post_attention_layernorm.weight.deinit();
            layer.pre_feedforward_layernorm.weight.deinit();
            layer.post_feedforward_layernorm.weight.deinit();
            layer.attn.q_proj.weight.deinit();
            layer.attn.k_proj.weight.deinit();
            layer.attn.v_proj.weight.deinit();
            layer.attn.o_proj.weight.deinit();
            layer.mlp.gate_proj.weight.deinit();
            layer.mlp.up_proj.weight.deinit();
            layer.mlp.down_proj.weight.deinit();
        }
        self.norm.weight.deinit();
        self.lm_head.weight.deinit();
        self.self_allocator.free(self.layers);
        if (self.config.quantization_config) |*quantization_config| {
            quantization_config.deinit(self.self_allocator);
        }
        self.self_allocator.free(self.config.layer_types);
        self.self_allocator.free(self.config.layer_rope_theta);
        self.self_allocator.destroy(self);
    }
};
