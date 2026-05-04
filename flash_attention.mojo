from std.math import exp, sqrt
from std.memory import UnsafePointer, alloc
from std.sys import get_defined_int, simd_width_of
from std.time import perf_counter


comptime NEG_INF = Float32(-3.402823e38)


def pseudo_weight(index: Int, salt: Int) -> Float32:
    # Deterministic, allocation-free input data for repeatable benchmarks.
    var x = (index * 1103515245 + salt * 12345 + 67891) % 4096
    return (Float32(x) / 2048.0 - 1.0) * 0.125


def fill_inputs(
    q: UnsafePointer[mut=True, Float32, _],
    k: UnsafePointer[mut=True, Float32, _],
    v: UnsafePointer[mut=True, Float32, _],
    count: Int,
):
    for i in range(count):
        q.store(i, pseudo_weight(i, 3))
        k.store(i, pseudo_weight(i, 17))
        v.store(i, pseudo_weight(i, 29))


def dot_simd[
    head_dim: Int
](
    a: UnsafePointer[mut=False, Float32, _],
    b: UnsafePointer[mut=False, Float32, _],
    a_offset: Int,
    b_offset: Int,
) -> Float32:
    comptime width = simd_width_of[DType.float32]()
    var acc = SIMD[DType.float32, width](0.0)
    var d = 0

    while d + width <= head_dim:
        acc += a.load[width=width](a_offset + d) * b.load[width=width](
            b_offset + d
        )
        d += width

    var total = acc.reduce_add()[0]
    while d < head_dim:
        total += a[a_offset + d] * b[b_offset + d]
        d += 1
    return total


def scale_vector[
    head_dim: Int
](ptr: UnsafePointer[mut=True, Float32, _], offset: Int, factor: Float32):
    comptime width = simd_width_of[DType.float32]()
    var scale = SIMD[DType.float32, width](factor)
    var d = 0

    while d + width <= head_dim:
        ptr.store[width=width](
            offset + d, ptr.load[width=width](offset + d) * scale
        )
        d += width

    while d < head_dim:
        ptr[offset + d] *= factor
        d += 1


def axpy_vector[
    head_dim: Int
](
    output: UnsafePointer[mut=True, Float32, _],
    output_offset: Int,
    v: UnsafePointer[mut=False, Float32, _],
    v_offset: Int,
    alpha: Float32,
):
    comptime width = simd_width_of[DType.float32]()
    var scale = SIMD[DType.float32, width](alpha)
    var d = 0

    while d + width <= head_dim:
        output.store[width=width](
            output_offset + d,
            output.load[width=width](output_offset + d)
            + v.load[width=width](v_offset + d) * scale,
        )
        d += width

    while d < head_dim:
        output[output_offset + d] += alpha * v[v_offset + d]
        d += 1


def zero_vector[
    head_dim: Int
](output: UnsafePointer[mut=True, Float32, _], offset: Int):
    comptime width = simd_width_of[DType.float32]()
    var zero = SIMD[DType.float32, width](0.0)
    var d = 0

    while d + width <= head_dim:
        output.store[width=width](offset + d, zero)
        d += width

    while d < head_dim:
        output.store(offset + d, Float32(0.0))
        d += 1


def naive_attention[
    head_dim: Int
](
    q: UnsafePointer[mut=False, Float32, _],
    k: UnsafePointer[mut=False, Float32, _],
    v: UnsafePointer[mut=False, Float32, _],
    output: UnsafePointer[mut=True, Float32, _],
    scores: UnsafePointer[mut=True, Float32, _],
    seq_len: Int,
    scale: Float32,
):
    for row in range(seq_len):
        var row_offset = row * head_dim
        var score_offset = row * seq_len
        var row_max = NEG_INF

        for col in range(seq_len):
            var score = (
                dot_simd[head_dim](q, k, row_offset, col * head_dim) * scale
            )
            scores.store(score_offset + col, score)
            if score > row_max:
                row_max = score

        var denom = Float32(0.0)
        for col in range(seq_len):
            var prob = exp(scores[score_offset + col] - row_max)
            scores.store(score_offset + col, prob)
            denom += prob

        zero_vector[head_dim](output, row_offset)
        for col in range(seq_len):
            axpy_vector[head_dim](
                output,
                row_offset,
                v,
                col * head_dim,
                scores[score_offset + col],
            )

        scale_vector[head_dim](output, row_offset, Float32(1.0) / denom)


def flash_attention_cpu[
    head_dim: Int, block_size: Int
](
    q: UnsafePointer[mut=False, Float32, _],
    k: UnsafePointer[mut=False, Float32, _],
    v: UnsafePointer[mut=False, Float32, _],
    output: UnsafePointer[mut=True, Float32, _],
    block_scores: UnsafePointer[mut=True, Float32, _],
    seq_len: Int,
    scale: Float32,
):
    for row in range(seq_len):
        var row_offset = row * head_dim
        var running_max = NEG_INF
        var running_sum = Float32(0.0)
        zero_vector[head_dim](output, row_offset)

        var block_start = 0
        while block_start < seq_len:
            var active_block = block_size
            if block_start + active_block > seq_len:
                active_block = seq_len - block_start

            var block_max = NEG_INF
            for b in range(active_block):
                var col = block_start + b
                var score = (
                    dot_simd[head_dim](q, k, row_offset, col * head_dim) * scale
                )
                block_scores.store(b, score)
                if score > block_max:
                    block_max = score

            var new_max = running_max
            if block_max > new_max:
                new_max = block_max

            var old_scale = exp(running_max - new_max)
            var block_sum = Float32(0.0)
            scale_vector[head_dim](output, row_offset, old_scale)

            for b in range(active_block):
                var col = block_start + b
                var prob = exp(block_scores[b] - new_max)
                block_sum += prob
                axpy_vector[head_dim](
                    output, row_offset, v, col * head_dim, prob
                )

            running_sum = running_sum * old_scale + block_sum
            running_max = new_max
            block_start += block_size

        scale_vector[head_dim](output, row_offset, Float32(1.0) / running_sum)


def max_abs_error(
    a: UnsafePointer[mut=False, Float32, _],
    b: UnsafePointer[mut=False, Float32, _],
    count: Int,
) -> Float32:
    var worst = Float32(0.0)
    for i in range(count):
        var diff = a[i] - b[i]
        if diff < 0:
            diff = -diff
        if diff > worst:
            worst = diff
    return worst


def run_benchmark[
    seq_len: Int, head_dim: Int, block_size: Int, repeats: Int
]() raises:
    var tensor_count = seq_len * head_dim
    var score_count = seq_len * seq_len
    var q = alloc[Float32](tensor_count)
    var k = alloc[Float32](tensor_count)
    var v = alloc[Float32](tensor_count)
    var naive_out = alloc[Float32](tensor_count)
    var flash_out = alloc[Float32](tensor_count)
    var scores = alloc[Float32](score_count)
    var block_scores = alloc[Float32](block_size)

    fill_inputs(q, k, v, tensor_count)
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    naive_attention[head_dim](q, k, v, naive_out, scores, seq_len, scale)
    flash_attention_cpu[head_dim, block_size](
        q, k, v, flash_out, block_scores, seq_len, scale
    )
    var err = max_abs_error(naive_out, flash_out, tensor_count)

    var naive_start = perf_counter()
    for _ in range(repeats):
        naive_attention[head_dim](q, k, v, naive_out, scores, seq_len, scale)
    var naive_seconds = (perf_counter() - naive_start) / Float64(repeats)

    var flash_start = perf_counter()
    for _ in range(repeats):
        flash_attention_cpu[head_dim, block_size](
            q, k, v, flash_out, block_scores, seq_len, scale
        )
    var flash_seconds = (perf_counter() - flash_start) / Float64(repeats)

    print("Mojo FlashAttention-style CPU attention")
    print("seq_len:", seq_len, "head_dim:", head_dim, "block_size:", block_size)
    print("SIMD width float32:", simd_width_of[DType.float32]())
    print("naive score memory bytes:", score_count * 4)
    print("flash score scratch bytes:", block_size * 4)
    print("max abs error:", err)
    print("naive avg seconds:", naive_seconds)
    print("flash avg seconds:", flash_seconds)
    print("speedup:", naive_seconds / flash_seconds)

    if err > Float32(0.00001):
        raise Error("flash attention output diverged from naive attention")

    q.free()
    k.free()
    v.free()
    naive_out.free()
    flash_out.free()
    scores.free()
    block_scores.free()


def main() raises:
    comptime seq_len = get_defined_int["SEQ_LEN", 512]()
    comptime head_dim = get_defined_int["HEAD_DIM", 64]()
    comptime block_size = get_defined_int["BLOCK_SIZE", 64]()
    comptime repeats = get_defined_int["REPEATS", 3]()
    run_benchmark[seq_len, head_dim, block_size, repeats]()
