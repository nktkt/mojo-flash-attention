# Mojo FlashAttention-Style Attention

This repository is a compact AI kernel study in Mojo: exact scaled dot-product attention implemented with a FlashAttention-style online softmax. It includes CPU validation, Apple M5 GPU execution, NVIDIA Hopper compile checks, a PyTorch baseline, and GitHub Actions CI.

## What It Implements

- `naive_attention`: materializes the full `seq_len x seq_len` score matrix.
- `flash_attention_cpu`: streams score tiles, updates the softmax online, and only keeps tile scratch memory.
- `flash_attention_gpu_kernel`: scalar GPU correctness kernel, one query row per GPU thread.
- `flash_attention_gpu_block_kernel`: optimized GPU kernel, one query row per GPU block with block reductions and shared score/probability memory.
- `scripts/torch_baseline.py`: PyTorch `scaled_dot_product_attention` baseline.
- `scripts/bench.py`: CLI wrapper for configurable Mojo CPU/GPU benchmarks.

The key idea is to avoid storing the quadratic attention score matrix while preserving exact, numerically stable attention.

## Results

Validated locally on Apple M5 with Mojo `1.0.0b2.dev2026050406`.

| Target | Shape | Validation | Result |
| --- | --- | --- | --- |
| CPU streaming vs CPU naive | `seq_len=512`, `head_dim=64`, `block_size=64` | max abs error | `3.4924597e-09` |
| GPU scalar vs CPU reference | `seq_len=64`, `head_dim=64` | max abs error | `2.910383e-09` |
| GPU block vs CPU reference | `seq_len=64`, `head_dim=64` | max abs error | `2.415618e-09` |
| GPU block vs GPU scalar | `seq_len=64`, `head_dim=64`, `50` repeats | speedup | `3.83x` |
| PyTorch SDPA vs torch naive | `seq_len=128`, `head_dim=64` | max abs error | `2.56113708e-09` |

Memory for the default CPU benchmark:

- Naive score matrix: `1,048,576` bytes
- Streaming score scratch: `256` bytes
- Score-memory reduction: `4096x`

## Run

Install dependencies with Pixi, then run the default CPU validation:

```sh
pixi run run
```

Run the configurable benchmark CLI:

```sh
pixi run bench --seq-len 128 --head-dim 64 --block-size 32 --repeats 1 --gpu-repeats 5
```

Run Apple/NVIDIA GPU checks:

```sh
pixi run gpu
pixi run gpu-build-apple-m5
pixi run gpu-build-sm90
```

Run the PyTorch baseline:

```sh
pixi run -e torch-baseline torch-baseline --seq-len 128 --head-dim 64 --repeats 5 --device cpu
```

## CPU Benchmark Output

```text
Mojo FlashAttention-style CPU attention
seq_len: 512 head_dim: 64 block_size: 64
SIMD width float32: 4
naive score memory bytes: 1048576
flash score scratch bytes: 256
max abs error: 3.4924597e-09
```

## GPU Benchmark Output

```text
Host mirror validation max abs error: 2.2118911e-09
GPU: Apple M5
Mojo GPU FlashAttention-style attention
seq_len: 64 head_dim: 64
scalar kernel threads: 64
block kernel blocks: 64 threads per block: 64
tile size: 16
scalar max abs error: 2.910383e-09
block max abs error: 2.415618e-09
scalar avg seconds: 0.0020936999982222914
block avg seconds: 0.0005471399985253811
block speedup: 3.8266257335692986
```

## Validation Strategy

The CPU executable compares streaming attention against a naive exact implementation and fails above `1e-5` max absolute error.

The GPU executable validates in two stages:

- Host mirror: runs a CPU mirror of the GPU tiled streaming algorithm against the exact CPU reference.
- GPU run: copies deterministic Q/K/V tensors to the device, runs both the scalar and block GPU kernels, copies outputs back, and compares both against the CPU reference.

The CI workflow runs CPU validation, configurable benchmark smoke tests, `sm_90` GPU compilation, and the PyTorch baseline.

## Notes

The GPU block kernel is intentionally small and readable. It uses block reductions for softmax max/sum and shared memory for per-row probabilities. It is not a tensor-core FlashAttention kernel yet; the next optimization step would tile Q/K/V more aggressively and use MMA/Tensor Core paths for larger head dimensions.
