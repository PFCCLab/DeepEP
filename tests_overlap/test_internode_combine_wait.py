########################################
#
# aq submit --nodes 2 -u liangshuhao --borrow mpirun python ../../../tests/run.py all test_internode_combine_wait.py
# aq wait <tid>
# aq logs <tid>
#
# combine 等待 done signal (展开布局, 即 combine 接管 zip): 以 async 模式启动 combine 时 done 未就绪,
# host sleep 后再填充, 检查 combine 确实在等待、不会 hang 且结果正确
#
# NOTES: combine 等待期间 host 上不能调用会分配显存的算子 (可能触发同步而死锁), 所以用同尺寸的
# `done[:] = ones` 纯拷贝来填充 (`fill_` 实测会阻塞 host)
#
########################################

import time

import paddle
import paddle.distributed as dist

from test_internode_unzip import (
    deep_ep, initialize_fleet, dispatch_unzip, get_row_layout, get_combine_input, safe_norm_bf16,
    S, H, E, TOPK, NUM_COMM_SMS,
)

NUM_ITERS = 30
DELAY_MS = 300


def log(rank, msg):
    print(f"[rank {rank}] {msg}", flush=True)


def combine_async(buffer, x, handle, topk_weights=None, done_signal=None):
    return buffer.combine(x, handle, topk_weights=topk_weights, num_sms=NUM_COMM_SMS,
                          async_with_compute_stream=True, done_signal=done_signal)


def check(name, hs_out, hs_embed, probs_out, probs_embed):
    assert bool((hs_out == hs_embed).all()), name
    assert bool((probs_out == probs_embed).all()), name


def measure(fn):
    """GPU 时间线上从发起到当前流 (已等待 combine) 完成的耗时, 取中位数, 单位 us"""
    samples = []
    for i in range(3 + NUM_ITERS):
        paddle.device.synchronize()
        dist.barrier()
        e_start = paddle.device.Event(enable_timing=True)
        e_end = paddle.device.Event(enable_timing=True)
        e_start.record()
        fn()
        e_end.record()
        paddle.device.synchronize()
        if i >= 3:
            samples.append(e_start.elapsed_time(e_end) * 1e3)
    return sorted(samples)[len(samples) // 2]


def main():
    pg_collection = initialize_fleet()
    group = pg_collection.ep
    rank = group.rank
    num_local_experts = E // group.world_size
    ep_offset = num_local_experts * rank

    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=S, hidden=H, num_topk=TOPK, deterministic=True,
                              num_gpu_timeout_secs=30)

    hidden_states = paddle.randn([S, H], dtype="bfloat16")
    scores = paddle.randn([S, E])
    topk_probs, topk_indices = scores.topk(TOPK, axis=1)

    pos = paddle.arange(H).float() / 100.0
    freqs = (topk_indices.float().unsqueeze(2) * pos).cos()  # [S, K, H]
    hs_embed = safe_norm_bf16(hidden_states.unsqueeze(1).float() * freqs).sum(axis=1)
    probs_embed = topk_probs * (topk_indices + 2).float().log()

    recv_x, _, recv_probs, handle, _ = dispatch_unzip(buffer, hidden_states, topk_indices, topk_probs)
    _, row_expert, _ = get_row_layout(handle.num_unaligned_recv_tokens_per_expert.tolist())
    x, probs = get_combine_input(recv_x, recv_probs, row_expert + ep_offset)
    num_rows = x.shape[0]
    ones = paddle.ones([num_rows], dtype="int32")

    # 1. 不带 done signal
    hs_out, probs_out, _ = buffer.combine(x, handle, topk_weights=probs, num_sms=NUM_COMM_SMS)
    check("no-signal", hs_out, hs_embed, probs_out, probs_embed)

    # 2. done 事先全部就绪
    done = ones.clone()
    hs_out, probs_out, event = combine_async(buffer, x, handle, probs, done)
    event.current_stream_wait()
    check("ready", hs_out, hs_embed, probs_out, probs_embed)

    # 3. 启动时 done 未就绪, host sleep 后再填充
    done = paddle.zeros([num_rows], dtype="int32")
    paddle.device.synchronize()
    dist.barrier()
    e_start = paddle.device.Event(enable_timing=True)
    e_end = paddle.device.Event(enable_timing=True)
    e_start.record()
    hs_out, probs_out, event = combine_async(buffer, x, handle, probs, done)
    time.sleep(DELAY_MS / 1e3)
    done[:] = ones
    event.current_stream_wait()
    e_end.record()
    paddle.device.synchronize()
    t = e_start.elapsed_time(e_end)
    check("late-fill", hs_out, hs_embed, probs_out, probs_embed)
    log(rank, f"late-fill: combine {t:.2f} ms (host sleep {DELAY_MS} ms)")
    assert t > DELAY_MS * 0.5, "combine should have waited for the done signal"

    dist.barrier()
    print("PASSED", flush=True)

    # 性能: done 全部就绪时, 等待逻辑的额外开销
    def run(d):
        _, _, event = combine_async(buffer, x, handle, probs, d)
        event.current_stream_wait()

    done = ones.clone()
    results = [("no-signal", measure(lambda: run(None))), ("ready-signal", measure(lambda: run(done)))]
    if rank in (0, 8):
        log(rank, ", ".join(f"{k}: {v:.1f} us" for k, v in results))


if __name__ == "__main__":
    main()
