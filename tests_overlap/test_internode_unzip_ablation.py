########################################
#
# aq submit --nodes 2 -u liangshuhao --borrow mpirun python ../../../tests/run.py all test_internode_unzip_ablation.py
# aq wait <tid>
# aq logs <tid>
#
# 流式 unzip 的消融实验, 通过 EP_UNZIP_ABLATION (bit mask) 控制:
#   1: 非 unzip 路径不跑 copy epilogue (只测 dispatch 主 kernel)
#   2: unzip 路径不跑 receiver
#   4: forwarder 不发 slot flag (须同时设 2, 否则 receiver 会卡死)
#   8: forwarder 发 slot flag 时不加 fence (破坏正确性, 只测成本)
#   16: 每个 forward chunk 都发布 (eager publish); 默认是延迟发布, 下一个 forward chunk 已到达时继续攒, 最多攒 2 个 chunk
#
########################################

import os

import paddle
import paddle.distributed as dist

from test_internode_unzip import (
    deep_ep, initialize_fleet, quant_input, dispatch_baseline, dispatch_unzip, check_unzip,
    S, H, E, TOPK, NUM_COMM_SMS, FP8_ALIGN, CHUNK,
)

NUM_ITERS = 60


def set_ablation(value):
    os.environ["EP_UNZIP_ABLATION"] = str(value)


_side_stream = None


def measure_once(fn):
    """
    GPU 时间线上相对发起时刻的: dispatch 主 kernel 结束 (main), 主 kernel 和当前流都结束 (total), 单位 us;
    baseline (fn 返回 None) 的当前流本身就等待通信流, main 与 total 相同
    """
    global _side_stream
    if _side_stream is None:
        _side_stream = paddle.device.Stream()
    paddle.device.synchronize()
    dist.barrier()
    e_start = paddle.device.Event(enable_timing=True)
    e_main = paddle.device.Event(enable_timing=True)
    e_end = paddle.device.Event(enable_timing=True)
    e_start.record()
    event = fn()
    if event is None:
        e_end.record()
        paddle.device.synchronize()
        t = e_start.elapsed_time(e_end) * 1e3
        return t, t
    _side_stream.wait_event(e_start)
    with paddle.device.stream_guard(_side_stream):
        event.current_stream_wait()
        e_main.record(_side_stream)
    event.current_stream_wait()
    e_end.record()
    paddle.device.synchronize()
    return e_start.elapsed_time(e_main) * 1e3, e_start.elapsed_time(e_end) * 1e3


def unzip_event(buffer, x, topk_indices, topk_probs, num_unzip_sms, handle=None, num_prologue_sms=0):
    if handle is None:
        router_args = dict(topk_idx=topk_indices, topk_weights=topk_probs, num_experts=E,
                           num_prologue_sms=num_prologue_sms if buffer.deterministic else 0)
    else:
        router_args = dict(handle=handle)
    outputs = buffer.dispatch(
        x, **router_args,
        num_sms=NUM_COMM_SMS, async_with_compute_stream=True,
        do_expand=True, expert_alignment=FP8_ALIGN, use_tma_aligned_col_major_sf=True,
        unzip_chunk_size=CHUNK, num_unzip_sms=num_unzip_sms)
    return outputs[4]


def baseline_event(buffer, x, topk_indices, topk_probs):
    dispatch_baseline(buffer, x, topk_indices, topk_probs)
    return None


def main():
    pg_collection = initialize_fleet()
    group = pg_collection.ep
    rank = group.rank

    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=S, hidden=H, num_topk=TOPK, deterministic=True)
    buffer_nd = deep_ep.EPBuffer(group, num_max_tokens_per_rank=S, hidden=H, num_topk=TOPK, deterministic=False)

    hidden_states = paddle.randn([S, H], dtype="bfloat16")
    scores = paddle.randn([S, E])
    topk_probs, topk_indices = scores.topk(TOPK, axis=1)
    hidden_states_fp8 = quant_input(hidden_states)

    # 默认 (lazy publish) 和 eager publish 的正确性
    set_ablation(0)
    ref_x, ref_probs, ref_handle = dispatch_baseline(buffer, hidden_states, topk_indices, topk_probs)
    ref_x_fp8, ref_probs_fp8, _ = dispatch_baseline(buffer, hidden_states_fp8, topk_indices, topk_probs)
    for ablation, suffix in ((0, "lazy"), (16, "eager")):
        set_ablation(ablation)
        for name, x_in, ref, probs in ((f"bf16-{suffix}", hidden_states, ref_x, ref_probs),
                                       (f"fp8-{suffix}", hidden_states_fp8, ref_x_fp8, ref_probs_fp8)):
            recv_x, recv_indices, recv_probs, handle, unzip = dispatch_unzip(buffer, x_in, topk_indices, topk_probs)
            check_unzip(name, handle, recv_x, recv_indices, recv_probs, unzip, ref, probs, ref_handle)
            recv_x, recv_indices, recv_probs, _, unzip = dispatch_unzip(buffer, x_in, handle=handle)
            check_unzip(name + "-cached", handle, recv_x, recv_indices, recv_probs, unzip, ref, None, ref_handle, cached=True)
    set_ablation(0)
    _, _, _, handle, _ = dispatch_unzip(buffer, hidden_states, topk_indices, topk_probs)
    dist.barrier()
    print("PASSED")

    # (名字, buffer, EP_UNZIP_ABLATION, receiver SM 数, 是否 cached, prologue SM 数); receiver SM 数为 0 表示 baseline
    configs = [
        ("baseline", buffer_nd, 0, 0, False, 0),
        ("baseline main-only", buffer_nd, 1, 0, False, 0),
        ("unzip@16", buffer, 0, 16, False, 0),
        ("unzip@16 eager", buffer, 16, 16, False, 0),
        ("unzip@16 no-receiver", buffer, 2, 16, False, 0),
        ("unzip@16 no-receiver no-publish", buffer, 2 | 4, 16, False, 0),
        ("unzip@16 prologue@32", buffer, 0, 16, False, 32),
        ("unzip@16 prologue@16", buffer, 0, 16, False, 16),
        ("unzip@16 prologue@8", buffer, 0, 16, False, 8),
        ("unzip-nd@16", buffer_nd, 0, 16, False, 0),
        ("unzip-nd@16 no-receiver no-publish", buffer_nd, 2 | 4, 16, False, 0),
        ("unzip-cached@16", buffer, 0, 16, True, 0),
        ("unzip-cached@16 eager", buffer, 16, 16, True, 0),
        ("unzip-cached@16 no-receiver no-publish", buffer, 2 | 4, 16, True, 0),
    ]

    def make_fn(x_in, buf, num_unzip_sms, cached, num_prologue_sms):
        if num_unzip_sms == 0:
            return lambda: baseline_event(buf, x_in, topk_indices, topk_probs)
        return lambda: unzip_event(buf, x_in, topk_indices, topk_probs, num_unzip_sms,
                                   handle=handle if cached else None, num_prologue_sms=num_prologue_sms)

    # 各配置交错执行, 取中位数, 抵消时间漂移
    lines = []
    for dtype_name, x_in in (("bf16", hidden_states), ("fp8", hidden_states_fp8)):
        samples = {name: ([], []) for name, *_ in configs}
        for i in range(3 + NUM_ITERS):
            for name, buf, ablation, num_unzip_sms, cached, num_prologue_sms in configs:
                set_ablation(ablation)
                t_main, t_total = measure_once(make_fn(x_in, buf, num_unzip_sms, cached, num_prologue_sms))
                if i >= 3:
                    samples[name][0].append(t_main)
                    samples[name][1].append(t_total)
        for name, (t_main, t_total) in samples.items():
            med = lambda v: sorted(v)[len(v) // 2]
            lines.append(f"{dtype_name} {name}: main {med(t_main):.1f} us, total {med(t_total):.1f} us, "
                         f"main min {min(t_main):.1f} us")
    set_ablation(0)
    if rank in (0, 8):
        print(f"[rank {rank}]\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
