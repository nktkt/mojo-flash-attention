# Mojo FlashAttention-Style Attention

This repository contains a compact high-performance AI/ML kernel written in Mojo: exact scaled dot-product attention with a FlashAttention-style streaming softmax.

The benchmark compares two implementations:

- `naive_attention`: materializes the full `seq_len x seq_len` attention score matrix.
- `flash_attention_cpu`: keeps only one key/value tile of scores in scratch memory, updates the softmax online, and uses SIMD loads/stores for dot products and value accumulation.

This is the same core idea behind modern efficient Transformer attention kernels: avoid the quadratic score matrix in memory while preserving numerically stable exact attention.

## Requirements

- macOS Apple silicon or Linux supported by Mojo
- Pixi

## Run

```sh
pixi run run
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

Example output on Apple silicon:

```text
Mojo FlashAttention-style CPU attention
seq_len: 512 head_dim: 64 block_size: 64
SIMD width float32: 4
naive score memory bytes: 1048576
flash score scratch bytes: 256
max abs error: 3.4924597e-09
```
