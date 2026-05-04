#!/usr/bin/env python3
"""Run the Mojo CPU/GPU attention benchmarks with compile-time parameters."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run(command: list[str], *, allow_fail: bool = False) -> int:
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode and not allow_fail:
        raise SystemExit(completed.returncode)
    return completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Mojo FlashAttention-style CPU/GPU validation and benchmarks."
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpu-seq-len", type=int, default=64)
    parser.add_argument("--gpu-head-dim", type=int, default=64)
    parser.add_argument("--gpu-block-size", type=int, default=16)
    parser.add_argument("--gpu-block-threads", type=int, default=64)
    parser.add_argument("--gpu-repeats", type=int, default=50)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--skip-builds", action="store_true")
    args = parser.parse_args()

    cpu_cmd = [
        "pixi",
        "run",
        "mojo",
        "-D",
        f"SEQ_LEN={args.seq_len}",
        "-D",
        f"HEAD_DIM={args.head_dim}",
        "-D",
        f"BLOCK_SIZE={args.block_size}",
        "-D",
        f"REPEATS={args.repeats}",
        "flash_attention.mojo",
    ]
    run(cpu_cmd)

    if args.cpu_only:
        return 0

    if not args.skip_builds:
        run(["pixi", "run", "gpu-build-sm90"])
        run(["pixi", "run", "gpu-build-apple-m5"])

    gpu_cmd = [
        "pixi",
        "run",
        "mojo",
        "-D",
        f"GPU_SEQ_LEN={args.gpu_seq_len}",
        "-D",
        f"GPU_HEAD_DIM={args.gpu_head_dim}",
        "-D",
        f"GPU_BLOCK_SIZE={args.gpu_block_size}",
        "-D",
        f"GPU_BLOCK_THREADS={args.gpu_block_threads}",
        "-D",
        f"GPU_REPEATS={args.gpu_repeats}",
        "flash_attention_gpu.mojo",
    ]
    return run(gpu_cmd, allow_fail=True)


if __name__ == "__main__":
    sys.exit(main())
