# Mojo FlashAttention-Style Attention

This repository contains a compact high-performance AI/ML kernel written in Mojo: exact scaled dot-product attention with a FlashAttention-style streaming softmax.

The benchmark compares two implementations:

- `naive_attention`: materializes the full `seq_len x seq_len` attention score matrix.
- `flash_attention_cpu`: keeps only one key/value tile of scores in scratch memory, updates the softmax online, and uses SIMD loads/stores for dot products and value accumulation.
- `flash_attention_gpu_kernel`: a Mojo GPU kernel that runs one query row per GPU thread, uses `LayoutTensor` for Q/K/V/O tensors, and applies the same exact streaming softmax without materializing the full score matrix.

This is the same core idea behind modern efficient Transformer attention kernels: avoid the quadratic score matrix in memory while preserving numerically stable exact attention.

## Requirements

- macOS Apple silicon or Linux supported by Mojo
- Pixi

## Run

```sh
pixi run run
```

Run the GPU validation on a Mojo-compatible GPU:

```sh
pixi run gpu
```

Compile the GPU kernel for NVIDIA Hopper (`sm_90`) without running it:

```sh
pixi run gpu-build-sm90
```

Compile the GPU kernel for Apple M5 / Metal 4:

```sh
pixi run gpu-build-apple-m5
./flash_attention_gpu_apple_m5
```

## Build

```sh
pixi run build
./flash_attention
```

## Current Benchmark Shape

- Sequence length: `512`
- Head dimension: `64`
- Tile size: `64`
- Data type: `Float32`

The program validates the streaming implementation against the naive implementation and fails if the maximum absolute error is above `1e-5`.

## GPU Kernel

`flash_attention_gpu.mojo` contains a fixed-shape validation kernel:

- Sequence length: `64`
- Head dimension: `64`
- Streaming tile size: `16`
- Parallelization: one query row per GPU thread
- Host validation: runs a CPU mirror of the GPU kernel's tiled streaming softmax and compares it against a CPU exact attention reference with a `1e-5` error threshold
- GPU validation: on a Mojo-compatible GPU, copies deterministic Q/K/V inputs to the device, runs the GPU kernel, copies output back to the host, and compares against the CPU exact attention reference

The GPU runner always performs the host mirror validation first. It then uses `has_accelerator()` so unsupported hosts exit cleanly before GPU execution. The `gpu-build-sm90` and `gpu-build-apple-m5` tasks are useful in CI or local development to prove that the GPU kernel compiles for concrete accelerator targets.

Validated Apple M5 output:

```text
Host mirror validation max abs error: 2.2118911e-09
GPU: Apple M5
Mojo GPU FlashAttention-style attention
seq_len: 64 head_dim: 64
row-parallel GPU threads: 64
tile size: 16
max abs error: 2.910383e-09
```

Example output on Apple silicon:

```text
Mojo FlashAttention-style CPU attention
seq_len: 512 head_dim: 64 block_size: 64
SIMD width float32: 4
naive score memory bytes: 1048576
flash score scratch bytes: 256
max abs error: 3.4924597e-09
```
