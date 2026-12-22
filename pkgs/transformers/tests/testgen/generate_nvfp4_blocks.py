import torch
import transformer_engine.pytorch as te
from safetensors.torch import save_file
import os

FIXTURES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "fixtures",
)

def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)

    x = torch.randn((1, 64), dtype=torch.bfloat16, device="cuda")

    quantizer = te.NVFP4Quantizer(
        fp4_dtype=te.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=False,
        with_rht=False,
        with_2d_quantization=False,
        stochastic_rounding=False,
    )
    quantized = quantizer(x)

    weight = quantized._rowwise_data.view(torch.uint8).contiguous().cpu()
    weight_scale = quantized._rowwise_scale_inv[:1, :4].view(torch.float8_e4m3fn).contiguous().cpu()
    weight_scale_2 = (quantized._amax_rowwise / (6.0 * 448.0)).contiguous().cpu()
    dequant_bf16 = quantized.dequantize(dtype=torch.bfloat16).contiguous().cpu()

    fixtures = {
        "nvfp4_weight": weight,
        "nvfp4_weight_scale": weight_scale,
        "nvfp4_weight_scale_2": weight_scale_2,
        "nvfp4_weight_dequant_bf16": dequant_bf16,
    }

    output_dir = os.path.join(FIXTURES_DIR, "nvfp4_blocks")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "model.safetensors")
    save_file(fixtures, output_path)
    print(f"Saved NVFP4 multi-block tensors to {output_path}")
    print(f"weight: shape {weight.shape}, dtype {weight.dtype}")
    print(f"weight_scale: shape {weight_scale.shape}, dtype {weight_scale.dtype}")
    print(f"weight_scale_2: shape {weight_scale_2.shape}, dtype {weight_scale_2.dtype}")
    print(f"weight_dequant_bf16: shape {dequant_bf16.shape}, dtype {dequant_bf16.dtype}")


if __name__ == "__main__":
    main()
