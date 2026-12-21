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
