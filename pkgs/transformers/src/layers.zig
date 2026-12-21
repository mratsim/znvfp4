// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

const tensors = @import("tensors");
const Tensor = tensors.Tensor;

pub const Linear = struct {
    weight: Tensor,
    bias: ?Tensor = null,
};

pub const Embedding = struct {
    weight: Tensor,
};

pub const LMHead = struct {
    weight: Tensor,
};

pub const RMSNorm = struct {
    weight: Tensor,
    eps: f64,
};

/// Dense SwiGLU feed-forward network (FFN) with separate gate and up projections.
///
/// Forward:
///   gate = gate_proj(x)        # (..., intermediate_size)
///   up   = up_proj(x)          # (..., intermediate_size)
///   activation = silu(gate) * up
///   output = down_proj(activation)
///
/// Input:
///   - An externally provided `x` of shape (..., hidden_size)
///
/// Return:
///   - Output tensor of shape (..., hidden_size)
pub const GatedDenseFFN = struct {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
};

/// - https://arxiv.org/pdf/2505.06708
/// - https://sebastianraschka.com/llm-architecture-gallery/gated-attention/
pub const GatedAttention = struct {
    q_proj: Linear,        // fused [q | gate] per head: out = 2 * num_heads * head_dim
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window: ?usize = null, // sliding window, null = full visibility
    rope_theta: f64,       // 0 => NoPE
};

/// SandwichDecoderLayer
///
///         residual connection
///  -----------------------------------------------------------
/// |                                                          |
/// x -> input_layernorm -> attn -> post_attention_layernorm + x -> h
///
///         residual connection
/// -----------------------------------------------------------------------
/// |                                                                     |
/// h -> pre_feedforward_layernorm -> mlp -> post_feedforward_layernorm + h -> out
pub const SandwichDecoderLayer = struct {
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,
    attn: GatedAttention,
    mlp: GatedDenseFFN,
};
