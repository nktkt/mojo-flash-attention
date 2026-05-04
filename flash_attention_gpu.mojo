from layout import Layout, LayoutTensor
from std.gpu import block_dim, block_idx, thread_idx
from std.gpu.host import DeviceContext
from std.math import exp, sqrt
from std.sys import exit, has_accelerator


comptime DTYPE = DType.float32
comptime GPU_SEQ_LEN = 64
comptime GPU_HEAD_DIM = 64
comptime GPU_BLOCK_SIZE = 16
comptime GPU_TENSOR_SIZE = GPU_SEQ_LEN * GPU_HEAD_DIM
comptime GPU_LAYOUT = Layout.row_major(GPU_SEQ_LEN, GPU_HEAD_DIM)
comptime GPU_NEG_INF = Float32(-3.402823e38)


def pseudo_weight(index: Int, salt: Int) -> Float32:
    var x = (index * 1103515245 + salt * 12345 + 67891) % 4096
    return (Float32(x) / 2048.0 - 1.0) * 0.125


def fill_inputs(
    q: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    k: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    v: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
):
    for i in range(GPU_TENSOR_SIZE):
        q.ptr.store(i, pseudo_weight(i, 3))
        k.ptr.store(i, pseudo_weight(i, 17))
        v.ptr.store(i, pseudo_weight(i, 29))


def cpu_reference_attention(
    q: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    k: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    v: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    output: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
):
    var scale = Float32(1.0) / sqrt(Float32(GPU_HEAD_DIM))
    for row in range(GPU_SEQ_LEN):
        var row_max = GPU_NEG_INF
        for col in range(GPU_SEQ_LEN):
            var score = Float32(0.0)
            for d in range(GPU_HEAD_DIM):
                score += q[row, d][0] * k[col, d][0]
            score *= scale
            if score > row_max:
                row_max = score

        var denom = Float32(0.0)
        for col in range(GPU_SEQ_LEN):
            var score = Float32(0.0)
            for d in range(GPU_HEAD_DIM):
                score += q[row, d][0] * k[col, d][0]
            denom += exp(score * scale - row_max)

        for d in range(GPU_HEAD_DIM):
            var acc = Float32(0.0)
            for col in range(GPU_SEQ_LEN):
                var score = Float32(0.0)
                for kd in range(GPU_HEAD_DIM):
                    score += q[row, kd][0] * k[col, kd][0]
                var prob = exp(score * scale - row_max)
                acc += prob * v[col, d][0]
            output[row, d] = acc / denom


def cpu_streaming_attention_mirror(
    q: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    k: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    v: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    output: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
):
    var scale = Float32(1.0) / sqrt(Float32(GPU_HEAD_DIM))
    for row in range(GPU_SEQ_LEN):
        var running_max = GPU_NEG_INF
        var running_sum = Float32(0.0)

        for d in range(GPU_HEAD_DIM):
            output[row, d] = Float32(0.0)

        var block_start = 0
        while block_start < GPU_SEQ_LEN:
            var active_block = GPU_BLOCK_SIZE
            if block_start + active_block > GPU_SEQ_LEN:
                active_block = GPU_SEQ_LEN - block_start

            var block_max = GPU_NEG_INF
            for offset in range(active_block):
                var col = block_start + offset
                var score = Float32(0.0)
                for d in range(GPU_HEAD_DIM):
                    score += q[row, d][0] * k[col, d][0]
                score *= scale
                if score > block_max:
                    block_max = score

            var new_max = running_max
            if block_max > new_max:
                new_max = block_max

            var old_scale = exp(running_max - new_max)
            for d in range(GPU_HEAD_DIM):
                output[row, d] = output[row, d][0] * old_scale

            var block_sum = Float32(0.0)
            for offset in range(active_block):
                var col = block_start + offset
                var score = Float32(0.0)
                for d in range(GPU_HEAD_DIM):
                    score += q[row, d][0] * k[col, d][0]
                var prob = exp(score * scale - new_max)
                block_sum += prob

                for d in range(GPU_HEAD_DIM):
                    output[row, d] = output[row, d][0] + prob * v[col, d][0]

            running_sum = running_sum * old_scale + block_sum
            running_max = new_max
            block_start += GPU_BLOCK_SIZE

        for d in range(GPU_HEAD_DIM):
            output[row, d] = output[row, d][0] / running_sum


def flash_attention_gpu_kernel(
    q: LayoutTensor[DTYPE, GPU_LAYOUT, MutAnyOrigin],
    k: LayoutTensor[DTYPE, GPU_LAYOUT, MutAnyOrigin],
    v: LayoutTensor[DTYPE, GPU_LAYOUT, MutAnyOrigin],
    output: LayoutTensor[DTYPE, GPU_LAYOUT, MutAnyOrigin],
):
    var row = block_idx.x * block_dim.x + thread_idx.x
    if row < GPU_SEQ_LEN:
        var scale = Float32(1.0) / sqrt(Float32(GPU_HEAD_DIM))
        var running_max = GPU_NEG_INF
        var running_sum = Float32(0.0)

        for d in range(GPU_HEAD_DIM):
            output[row, d] = Float32(0.0)

        var block_start = 0
        while block_start < GPU_SEQ_LEN:
            var active_block = GPU_BLOCK_SIZE
            if block_start + active_block > GPU_SEQ_LEN:
                active_block = GPU_SEQ_LEN - block_start

            var block_max = GPU_NEG_INF
            for offset in range(active_block):
                var col = block_start + offset
                var score = Float32(0.0)
                for d in range(GPU_HEAD_DIM):
                    score += q[row, d][0] * k[col, d][0]
                score *= scale
                if score > block_max:
                    block_max = score

            var new_max = running_max
            if block_max > new_max:
                new_max = block_max

            var old_scale = exp(running_max - new_max)
            for d in range(GPU_HEAD_DIM):
                output[row, d] = output[row, d][0] * old_scale

            var block_sum = Float32(0.0)
            for offset in range(active_block):
                var col = block_start + offset
                var score = Float32(0.0)
                for d in range(GPU_HEAD_DIM):
                    score += q[row, d][0] * k[col, d][0]
                var prob = exp(score * scale - new_max)
                block_sum += prob

                for d in range(GPU_HEAD_DIM):
                    output[row, d] = output[row, d][0] + prob * v[col, d][0]

            running_sum = running_sum * old_scale + block_sum
            running_max = new_max
            block_start += GPU_BLOCK_SIZE

        for d in range(GPU_HEAD_DIM):
            output[row, d] = output[row, d][0] / running_sum


def max_abs_error(
    a: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
    b: LayoutTensor[mut=True, DTYPE, GPU_LAYOUT, _],
) -> Float32:
    var worst = Float32(0.0)
    for i in range(GPU_TENSOR_SIZE):
        var diff = a.ptr[i] - b.ptr[i]
        if diff < 0:
            diff = -diff
        if diff > worst:
            worst = diff
    return worst


def run_host_algorithm_validation() raises:
    var ctx = DeviceContext(api="cpu")
    var q_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var k_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var v_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var expected_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var actual_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    ctx.synchronize()

    var q_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](q_host)
    var k_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](k_host)
    var v_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](v_host)
    var expected_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](expected_host)
    var actual_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](actual_host)

    fill_inputs(q_cpu, k_cpu, v_cpu)
    cpu_reference_attention(q_cpu, k_cpu, v_cpu, expected_cpu)
    cpu_streaming_attention_mirror(q_cpu, k_cpu, v_cpu, actual_cpu)

    var err = max_abs_error(expected_cpu, actual_cpu)
    print("Host mirror validation max abs error:", err)
    if err > Float32(0.00001):
        raise Error("streaming attention mirror diverged from CPU reference")


def run_gpu_validation() raises:
    var ctx = DeviceContext()
    print("GPU:", ctx.name())

    var q_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var k_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var v_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var expected_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var actual_host = ctx.enqueue_create_host_buffer[DTYPE](GPU_TENSOR_SIZE)
    var q_dev = ctx.enqueue_create_buffer[DTYPE](GPU_TENSOR_SIZE)
    var k_dev = ctx.enqueue_create_buffer[DTYPE](GPU_TENSOR_SIZE)
    var v_dev = ctx.enqueue_create_buffer[DTYPE](GPU_TENSOR_SIZE)
    var output_dev = ctx.enqueue_create_buffer[DTYPE](GPU_TENSOR_SIZE)
    ctx.synchronize()

    var q_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](q_host)
    var k_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](k_host)
    var v_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](v_host)
    var expected_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](expected_host)
    var actual_cpu = LayoutTensor[DTYPE, GPU_LAYOUT](actual_host)

    fill_inputs(q_cpu, k_cpu, v_cpu)
    cpu_reference_attention(q_cpu, k_cpu, v_cpu, expected_cpu)

    ctx.enqueue_copy(src_buf=q_host, dst_buf=q_dev)
    ctx.enqueue_copy(src_buf=k_host, dst_buf=k_dev)
    ctx.enqueue_copy(src_buf=v_host, dst_buf=v_dev)

    var q_gpu = LayoutTensor[DTYPE, GPU_LAYOUT](q_dev)
    var k_gpu = LayoutTensor[DTYPE, GPU_LAYOUT](k_dev)
    var v_gpu = LayoutTensor[DTYPE, GPU_LAYOUT](v_dev)
    var output_gpu = LayoutTensor[DTYPE, GPU_LAYOUT](output_dev)

    ctx.enqueue_function[
        flash_attention_gpu_kernel, flash_attention_gpu_kernel
    ](
        q_gpu,
        k_gpu,
        v_gpu,
        output_gpu,
        grid_dim=1,
        block_dim=GPU_SEQ_LEN,
    )
    ctx.enqueue_copy(src_buf=output_dev, dst_buf=actual_host)
    ctx.synchronize()

    var err = max_abs_error(expected_cpu, actual_cpu)
    print("Mojo GPU FlashAttention-style attention")
    print("seq_len:", GPU_SEQ_LEN, "head_dim:", GPU_HEAD_DIM)
    print("row-parallel GPU threads:", GPU_SEQ_LEN)
    print("tile size:", GPU_BLOCK_SIZE)
    print("max abs error:", err)

    if err > Float32(0.00001):
        raise Error("GPU attention output diverged from CPU reference")


def main() raises:
    run_host_algorithm_validation()
    comptime if not has_accelerator():
        print("No compatible GPU detected; GPU execution skipped.")
        exit(0)
    else:
        run_gpu_validation()
