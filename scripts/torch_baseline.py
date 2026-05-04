#!/usr/bin/env python3
"""PyTorch scaled_dot_product_attention baseline for the Mojo benchmark shape."""

from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F


def pseudo_weight(index: torch.Tensor, salt: int) -> torch.Tensor:
    x = (index * 1103515245 + salt * 12345 + 67891) % 4096
    return (x.to(torch.float32) / 2048.0 - 1.0) * 0.125


def make_inputs(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    idx = torch.arange(seq_len * head_dim, device=device)
    q = pseudo_weight(idx, 3).reshape(1, 1, seq_len, head_dim)
    k = pseudo_weight(idx, 17).reshape(1, 1, seq_len, head_dim)
    v = pseudo_weight(idx, 29).reshape(1, 1, seq_len, head_dim)
    return q, k, v


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch attention baseline.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    q, k, v = make_inputs(args.seq_len, args.head_dim, device)
    scale = 1.0 / math.sqrt(args.head_dim)

    with torch.no_grad():
        expected = torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1) @ v
        actual = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        max_abs_error = (expected - actual).abs().max().item()

        synchronize(device)
        start = time.perf_counter()
        for _ in range(args.repeats):
            actual = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        synchronize(device)
        avg_seconds = (time.perf_counter() - start) / args.repeats

    print("PyTorch scaled_dot_product_attention baseline")
    print(f"torch version: {torch.__version__}")
    print(f"device: {device}")
    print(f"seq_len: {args.seq_len} head_dim: {args.head_dim}")
    print(f"max abs error vs torch naive: {max_abs_error:.9g}")
    print(f"avg seconds: {avg_seconds:.9g}")

    if max_abs_error > 1e-5:
        raise SystemExit("PyTorch SDPA diverged from torch naive baseline")


if __name__ == "__main__":
    main()
