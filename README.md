# zNVFP4

zNVFP4 is an implementation of NVFP4 readers in Zig.

## Repo layout

The main entrypoints are:
- [`znvfp4/scripts/bench_nvfp4_readers.sh`](./znvfp4/scripts/bench_nvfp4_readers.sh), to run the benchmarks
- [`znvfp4/pkgs/transformers/src/quantizations/`](./znvfp4/pkgs/transformers/src/quantizations/) for 4 implementations of NVFP4 std.Io.Reader: serial vs multithreaded, scalar vs SIMD.

The readers depends on:
- [`./znvfp4/pkgs/ring_buffers/src/mpsc_ring_buffers.zig`](./znvfp4/pkgs/ring_buffers/src/mpsc_ring_buffers.zig), a multi-producer single-consumer ringbuffer
- [`./znvfp4/pkgs/safetensors/src/`](./znvfp4/pkgs/safetensors/src), a `.safetensor` + HuggingFace/transformers checkpoint of safetensors reader

There are side-packages that ended up not being used:
- [`./znvfp4/pkgs/hwplatforms/src/cpudetect_x86.zig`](./znvfp4/pkgs/hwplatforms/src/cpudetect_x86.zig). This is an implementation of runtime CPU feature detection on x86 for SIMD. This includes auto-detecting at runtime via *linksection* attribute. Given that Zig exposes LLVM vector intrinsics and compiles automatically with `-march=native` this seemed overkill for the exercise.
- [`./znvfp4/pkgs/threadpool/bench/fib_std_io_threaded.zig`](./znvfp4/pkgs/threadpool/bench/fib_std_io_threaded.zig). This is a benchmark of Zig's `std.Io.Threaded`. The threadpool is not suitable for fine-grained parallelism as it has 20x more overhead than state-of-the-art threadpools (see: https://github.com/mratsim/weave/tree/master/benchmarks/fibonacci and https://github.com/mratsim/constantine/tree/master/benchmarks-threadpool/fibonacci and https://github.com/chaoran/fibril/blob/master/test/fib.c and https://github.com/aprell/tasking-2.0/blob/master/test/fib.c and https://github.com/trolando/lace and Intel TBB, ...). That said the bench is still memory-bound if instead of creating one task per tensor chunk, we use persistent workers that fetch the tasks themselves.
- [`./znvfp4/pkgs/tensors/`](`./znvfp4/pkgs/tensors/`). This is the sketch of a tensor library. The idea was to decompress https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4, via some form of `Model.load(...)` function. In the end, this ended up unnecessary, it was still a useful exploration in Zig's runtime polymorphism abstraction around CPU/GPU backends, type-erasing datatypes like bf16 to offer an unified high-level Tensor type, type-erasing simple tensor shape/strides and CuTe Layout Algebra
- Anything not `quant*` in [`./znvfp4/pkgs/transformers/`](`./znvfp4/pkgs/transformers/`), was also a sketch of a transformer library to implement this `Model.load(...)` idea

## Result

On Intel i7-265K, dual channel DDR4 4x48GB RAM overclocked to 5800MT/s + Samsung 990 Pro Gen4 x4:

```
╰─ ./scripts/bench_nvfp4_readers.sh
=== NVFP4RefReader / NVFP4SimdReader / NVFP4MtReader / NVFP4MtSimdReader throughput (3 samples x 1GB) ===
Tensor: [434028, 4096] NVFP4 1000000516 bytes -> 3555557376 BF16 bytes

Operation                        ms  input GiB/s  output GiB/s
memcpy                      183.750        18.02         18.02
NVFP4RefReader 4096        1207.808         0.77          2.74
NVFP4SimdReader 4096        734.303         1.27          4.51
NVFP4MtReader 4096          453.799         2.05          7.30
NVFP4MtSimdReader 4096      458.110         2.03          7.23
NVFP4RefReader 16384       1221.351         0.76          2.71
NVFP4SimdReader 16384       771.414         1.21          4.29
NVFP4MtReader 16384         235.370         3.96         14.07
NVFP4MtSimdReader 16384     236.782         3.93         13.98
NVFP4RefReader 65536       1216.177         0.77          2.72
NVFP4SimdReader 65536       778.245         1.20          4.25
NVFP4MtReader 65536         217.844         4.28         15.20
NVFP4MtSimdReader 65536     213.834         4.36         15.49

NVMe PCIe reference
--------------------
PCIe Gen5 x4:  15.754 GB/s raw   63.477 ms/tensor
PCIe Gen4 x4:   7.877 GB/s raw  126.953 ms/tensor
```

This suggests that performance is bounded by the consumer speed.

## Reference repos

Some code is largely adapted from:
- https://github.com/mratsim/tattletale (Dual license MIT / Apache-2.0)
  - https://github.com/mratsim/tattletale/tree/921bbb1/workspace/safetensors, this is a verbatim port, including fixture tests
  - https://github.com/mratsim/tattletale/blob/921bbb1/workspace/tensorcery/src/tensors_internal_types.nim, the hardware engine, memory/device handle, tensor, tensor metadata/CuTe layout Algebra were ported, Tensor Compute Graph was skipped.
    - https://github.com/mratsim/tattletale/blob/921bbb1/workspace/tensorcery/DESIGN.md
  - https://github.com/mratsim/tattletale/blob/921bbb1/workspace/transformers/src/layers/decoder_layers.nim#L259-L284
  - https://github.com/mratsim/tattletale/tree/921bbb1/workspace/transformers/src/models
- https://gitlab.com/libeigen/eigen/-/blob/master/Eigen/src/Core/arch/Default/BFloat16.h?ref_type=heads#L507-698
- https://github.com/mratsim/constantine (Dual license MIT / Apache-2.0)
    - https://github.com/mratsim/constantine/blob/fef3be6/constantine/platforms/isa_x86/cpudetect_x86.nim
    - https://github.com/mratsim/constantine/blob/fef3be6/benchmarks-threadpool/fibonacci/threadpool_fib.nim

## Python fixtures

Some fixtures are generated from python via `uv run <path/to/python>` to test against a reference implementation
