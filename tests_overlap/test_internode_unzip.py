########################################
#
# aq submit --nodes 2 -u liangshuhao mpirun python ../../../tests/run.py all test_internode_unzip.py
# aq wait <tid>
# aq logs <tid>
#
########################################

import copy
import os
import sys
import time

import paddle
import paddle.distributed as dist
from paddle.distributed import fleet

paddle.empty([64, 1024, 1024, 1024], "uint8")
paddle.set_printoptions(linewidth=200)

paddle.enable_compat(scope={"deep_ep"}, silent=True)
import deep_ep

# use develop paddlefleet
FLEET_PATH = ("/root/paddlejob/share-storage/gpfs/system-public/liangshuhao"
              "/erniebot_test_speed/third_party/PaddleFleet/src")
sys.path.insert(0, FLEET_PATH)
import paddlefleet
assert paddlefleet.__path__[0] == os.path.join(FLEET_PATH, "paddlefleet"), (
    f"Unexpected paddlefleet path: {paddlefleet.__path__[0]}")
from paddlefleet.process_groups_config import ProcessGroupCollection
from paddlefleet.tensor_parallel.random import model_parallel_cuda_manual_seed

S = 16384
H = 4096
E = 64
TOPK = 4
NUM_COMM_SMS = 32
NUM_UNZIP_SMS = 16
FP8_ALIGN = 128
FP8_BLOCK_SIZE = 512
CHUNK = 1024
NUM_PROFILE_ITERS = 20


def initialize_fleet():
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    strategy = fleet.DistributedStrategy()
    strategy.hybrid_configs = {
        "sharding_degree": world_size,
        "pp_degree": 1,
        "sep_degree": 1,
        "cp_degree": 1,
        "dp_degree": 1,
        "ep_degree": world_size,
        "mp_degree": 1,
        "order": [
            "sharding",
            "moe_sharding",
            "pp",
            "sep",
            "cp",
            "dp",
            "ep",
            "mp",
        ],
    }
    paddlefleet.training.initialize.initialize_fleet(strategy=strategy)
    model_parallel_cuda_manual_seed(rank)
    group = ProcessGroupCollection.use_mpu_process_groups()
    return group


def quant_input(x):
    x_fp8, scale = paddle.incubate.nn.functional.fp8_quant_blockwise(
        x,
        quant_method="1x128",
        input_transpose=False,
        output_scale_transpose=False,
        return_transpose_only=False,
        using_ue8m0_scale=True,
    )
    assert scale.shape == [x.shape[0], x.shape[1] // FP8_BLOCK_SIZE]
    assert scale.is_contiguous()  # 传入 dispatch 的 scale 是未转置的
    return x_fp8, scale


def dispatch_baseline(buffer, x, topk_idx, topk_weights):
    """原版 dispatch + copy epilogue (deterministic 时专家内按源 token 排序); fp8 时 x 为 (x_fp8, scale)"""
    recv_x, _, recv_probs, handle, _ = buffer.dispatch(
        x, topk_idx=topk_idx, topk_weights=topk_weights, num_experts=E,
        num_sms=NUM_COMM_SMS,
        do_expand=True,
        do_zero_padding=True,
        expert_alignment=FP8_ALIGN,
        use_tma_aligned_col_major_sf=True,
    )
    return recv_x, recv_probs, handle


def dispatch_unzip(buffer, x, topk_idx=None, topk_weights=None, handle=None, num_unzip_sms=NUM_UNZIP_SMS):
    """流式 unzip: receiver 在当前 (计算) 流上与 dispatch kernel 并发执行"""
    if handle is None:
        router_args = dict(topk_idx=topk_idx, topk_weights=topk_weights, num_experts=E)
    else:
        router_args = dict(handle=handle)
    recv_x, recv_indices, recv_probs, handle, event, unzip = buffer.dispatch(
        x,
        **router_args,
        num_sms=NUM_COMM_SMS,
        async_with_compute_stream=True,
        do_expand=True,
        expert_alignment=FP8_ALIGN,
        use_tma_aligned_col_major_sf=True,
        unzip_chunk_size=CHUNK,
        num_unzip_sms=num_unzip_sms,
    )
    # receiver 已在当前流上, 这里只是让当前流也等 dispatch kernel 结束
    event.current_stream_wait()

    if isinstance(recv_x, tuple):
        recv_x_fp8, recv_x_scale = recv_x
        seqlen, hidden = recv_x_fp8.shape
        assert recv_x_scale.shape == [seqlen, hidden // FP8_BLOCK_SIZE]
        assert recv_x_scale.strides == [1, seqlen]  # 与 baseline 相同的转置 scale
    return recv_x, recv_indices, recv_probs, handle, unzip


def safe_norm_bf16(x):
    x_fp32 = x.float()
    amax = x_fp32.abs().max(axis=-1, keepdim=True).clip(min=1e-6)
    x_scaled = x_fp32 / amax * (256 // TOPK)
    return x_scaled.round().cast("bfloat16")


def get_row_layout(tokens_per_expert):
    """展开后每行所属的本地专家, 以及是否为有效行 (非 padding)"""
    m_start = [0]
    for n in tokens_per_expert:
        m_start.append(m_start[-1] + (n + FP8_ALIGN - 1) // FP8_ALIGN * FP8_ALIGN)
    row_expert = paddle.concat([
        paddle.full([m_start[e + 1] - m_start[e]], e, dtype="int64")
        for e in range(len(tokens_per_expert))
    ])
    row_pos = paddle.arange(m_start[-1], dtype="int64") - paddle.to_tensor(m_start[:-1], dtype="int64")[row_expert]
    row_valid = row_pos < paddle.to_tensor(tokens_per_expert, dtype="int64")[row_expert]
    return m_start, row_expert, row_valid


def rows_equal(a, b, row_valid):
    """只比较有效行 (padding 行内容未定义)"""
    a, b = a.contiguous(), b.contiguous()
    mask = row_valid.reshape([-1] + [1] * (a.ndim - 1)).expand_as(a)
    return bool(((a == b) | ~mask).all())


def to_standard_order(handle, unzip, row_expert, row_valid):
    """
    将展开序列 (专家内 atomic 序) 重排为专家内按源 token 全局下标排序, padding 置于各专家末尾,
    即 baseline deterministic expand 的顺序; 返回 gather 用的行下标
    """
    src_idx = handle.recv_src_metadata[:, 0].astype("int64")
    token = unzip.atomic_to_zip.astype("int64").clip(min=0)
    big = 1 << 40
    key = row_expert * big + paddle.where(row_valid, src_idx[token], paddle.full_like(row_expert, big - 1))
    return paddle.argsort(key, stable=True)


def check_unzip(name, handle, recv_x, recv_indices, recv_probs, unzip,
                ref_x, ref_probs, ref_handle, cached=False, deterministic=True):
    assert handle.num_recv_tokens_per_expert_list == ref_handle.num_recv_tokens_per_expert_list, name
    # NOTES: `num_recv_tokens_per_expert_list` 是按 128 对齐后的数量, 实际数量需要看 GPU 上的计数
    tpe = handle.num_unaligned_recv_tokens_per_expert.tolist()
    assert tpe == ref_handle.num_unaligned_recv_tokens_per_expert.tolist(), name
    num_recv = handle.num_recv_tokens
    assert num_recv == ref_handle.num_recv_tokens, name
    m_start, row_expert, row_valid = get_row_layout(tpe)
    assert unzip.atomic_to_zip.shape == [m_start[-1]], name

    # 1. 映射表的一致性
    zip_to_atomic, atomic_to_zip = unzip.zip_to_atomic, unzip.atomic_to_zip
    valid_slot = zip_to_atomic >= 0
    assert bool(((recv_indices >= 0) == valid_slot).all()), name
    assert bool((unzip.num_valid_topk == valid_slot.astype("int32").sum(axis=1).astype("int32")).all()), name
    assert bool((unzip.num_valid_topk > 0).all()), name
    rows = paddle.masked_select(zip_to_atomic, valid_slot).astype("int64")
    tokens = paddle.masked_select(
        paddle.arange(num_recv, dtype="int32").unsqueeze(1).expand_as(zip_to_atomic), valid_slot)
    experts = paddle.masked_select(recv_indices, valid_slot).astype("int64")
    assert rows.shape[0] == sum(tpe), name
    assert bool((atomic_to_zip[rows] == tokens).all()), name
    assert bool((row_expert[rows] == experts).all()), name
    assert bool(((atomic_to_zip >= 0) == row_valid).all()), name  # 有效行恰好被填满, 无空洞
    if not cached:
        assert bool((handle.recv_src_metadata[:, 2:] == zip_to_atomic).all()), name

    # 2. recv 序: 行式布局下按源 token 全局下标严格递增
    src_idx = handle.recv_src_metadata[:, 0]
    if deterministic:
        assert bool((src_idx[1:] > src_idx[:-1]).all()), name

    # 3. 数据: 专家内按源 token 排序后应与 baseline 一致
    perm = to_standard_order(handle, unzip, row_expert, row_valid)
    if isinstance(recv_x, tuple):
        assert rows_equal(recv_x[0].astype("float32")[perm], ref_x[0].astype("float32"), row_valid), name
        assert rows_equal(recv_x[1].contiguous()[perm], ref_x[1], row_valid), name
    else:
        assert rows_equal(recv_x[perm], ref_x, row_valid), name
    if ref_probs is not None:
        assert rows_equal(recv_probs[perm], ref_probs, row_valid), name

    # 4. task queue: 全部就绪, 且恰好覆盖每个专家的所有 chunk
    task_queue = unzip.task_queue.numpy()
    assert (task_queue[:, 3] == 1).all(), name
    expected = sorted(
        (e, m_start[e] + c * CHUNK, min(CHUNK, n - c * CHUNK))
        for e, n in enumerate(tpe) for c in range((n + CHUNK - 1) // CHUNK))
    got = sorted(tuple(int(v) for v in t[:3]) for t in task_queue)
    assert got == expected, name
    return row_expert


def get_combine_input(recv_x_bf16, recv_probs, row_expert_global):
    """与 baseline 单测相同: 乘上专家对应的 rope, 并"量化"到 BF16 可精确相加的整数范围"""
    pos = paddle.arange(H).float() / 100.0
    m_freqs = (row_expert_global.float().unsqueeze(1) * pos).cos()
    x = safe_norm_bf16(recv_x_bf16.float() * m_freqs)
    probs = None if recv_probs is None else recv_probs * (row_expert_global + 2).float().log()
    return x, probs


def bench(fn):
    for _ in range(3):
        fn()
    paddle.device.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(NUM_PROFILE_ITERS):
        fn()
    paddle.device.synchronize()
    return (time.perf_counter() - start) / NUM_PROFILE_ITERS * 1e6


def bench_gpu(fn):
    """GPU 时间线上从发起到当前流完成的耗时, 单位 us"""
    total = 0.0
    for i in range(3 + NUM_PROFILE_ITERS):
        paddle.device.synchronize()
        dist.barrier()
        e_start = paddle.device.Event(enable_timing=True)
        e_end = paddle.device.Event(enable_timing=True)
        e_start.record()
        fn()
        e_end.record()
        paddle.device.synchronize()
        if i >= 3:
            total += e_start.elapsed_time(e_end) * 1e3
    return total / NUM_PROFILE_ITERS


def bench_unzip_split(buffer, x_in, num_unzip_sms):
    """分别测量 dispatch kernel 结束时刻和 receiver 结束时刻 (相对 dispatch 开始), 单位 us"""
    side_stream = paddle.device.Stream()
    t_main, t_total = 0.0, 0.0
    for i in range(3 + NUM_PROFILE_ITERS):
        paddle.device.synchronize()
        dist.barrier()
        e_start = paddle.device.Event(enable_timing=True)
        e_main = paddle.device.Event(enable_timing=True)
        e_end = paddle.device.Event(enable_timing=True)
        e_start.record()
        recv_x, recv_indices, recv_probs, handle, event, unzip = buffer.dispatch(
            x_in, topk_idx=topk_indices_g, topk_weights=topk_probs_g, num_experts=E,
            num_sms=NUM_COMM_SMS, async_with_compute_stream=True,
            do_expand=True, expert_alignment=FP8_ALIGN, use_tma_aligned_col_major_sf=True,
            unzip_chunk_size=CHUNK, num_unzip_sms=num_unzip_sms)
        side_stream.wait_event(e_start)
        with paddle.device.stream_guard(side_stream):
            event.current_stream_wait()
            e_main.record(side_stream)
        e_end.record()
        paddle.device.synchronize()
        if i >= 3:
            t_main += e_start.elapsed_time(e_main) * 1e3
            t_total += e_start.elapsed_time(e_end) * 1e3
    return t_main / NUM_PROFILE_ITERS, t_total / NUM_PROFILE_ITERS


def main():
    pg_collection = initialize_fleet()
    group = pg_collection.ep
    rank = group.rank
    num_local_experts = E // group.world_size
    ep_offset = num_local_experts * rank

    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=S, hidden=H, num_topk=TOPK, deterministic=True)
    buffer_nd = deep_ep.EPBuffer(group, num_max_tokens_per_rank=S, hidden=H, num_topk=TOPK, deterministic=False)

    ################################## ROUTE ###################################

    hidden_states = paddle.randn([S, H], dtype="bfloat16")
    scores = paddle.randn([S, E])
    topk_probs, topk_indices = scores.topk(TOPK, axis=1)
    hidden_states_fp8 = quant_input(hidden_states)

    pos = paddle.arange(H).float() / 100.0
    freqs = (topk_indices.float().unsqueeze(2) * pos).cos()  # [S, K, H]
    hs_embed = safe_norm_bf16(hidden_states.unsqueeze(1).float() * freqs).sum(axis=1)
    probs_embed = topk_probs * (topk_indices + 2).float().log()

    ############################ FORWARD (BF16/FP8) ############################

    ref_x, ref_probs, ref_handle = dispatch_baseline(buffer, hidden_states, topk_indices, topk_probs)
    ref_x_fp8, ref_probs_fp8, _ = dispatch_baseline(buffer, hidden_states_fp8, topk_indices, topk_probs)

    recv_x, recv_indices, recv_probs, handle, unzip = dispatch_unzip(
        buffer, hidden_states, topk_indices, topk_probs)
    row_expert = check_unzip("bf16", handle, recv_x, recv_indices, recv_probs, unzip,
                             ref_x, ref_probs, ref_handle)

    recv_x_, recv_indices_, recv_probs_, handle_, unzip_ = dispatch_unzip(
        buffer, hidden_states_fp8, topk_indices, topk_probs)
    check_unzip("fp8", handle_, recv_x_, recv_indices_, recv_probs_, unzip_,
                ref_x_fp8, ref_probs_fp8, ref_handle)

    # 确定性: 两次 dispatch 的 recv 序 (DeepEP 序) 完全一致, 且 fp8 数据就是 bf16 数据的量化
    assert bool((handle.recv_src_metadata[:, :2] == handle_.recv_src_metadata[:, :2]).all())
    assert bool((recv_indices == recv_indices_).all())
    valid_slot = unzip.zip_to_atomic >= 0
    rows_bf16 = paddle.masked_select(unzip.zip_to_atomic, valid_slot).astype("int64")
    rows_fp8 = paddle.masked_select(unzip_.zip_to_atomic, valid_slot).astype("int64")
    # NOTES: 行数不是 128 的倍数时 scale 可能被 pad, 补齐后再量化
    num_rows = rows_bf16.shape[0]
    num_padded_rows = (num_rows + FP8_ALIGN - 1) // FP8_ALIGN * FP8_ALIGN
    recv_x_rows = paddle.concat([recv_x[rows_bf16], paddle.zeros([num_padded_rows - num_rows, H], dtype=recv_x.dtype)])
    recv_x_q = quant_input(recv_x_rows)
    recv_x_q = (recv_x_q[0][:num_rows], recv_x_q[1][:num_rows])
    assert bool((recv_x_q[0].astype("float32") == recv_x_[0].astype("float32")[rows_fp8]).all())
    assert bool((recv_x_q[1] == recv_x_[1].contiguous()[rows_fp8]).all())

    # 非确定性 buffer: recv 序不保证, 但重排后数据一致
    recv_x_nd, recv_indices_nd, recv_probs_nd, handle_nd, unzip_nd = dispatch_unzip(
        buffer_nd, hidden_states, topk_indices, topk_probs)
    check_unzip("bf16-nd", handle_nd, recv_x_nd, recv_indices_nd, recv_probs_nd, unzip_nd,
                ref_x, ref_probs, ref_handle, deterministic=False)

    ################################# COMBINE ##################################

    # 展开布局的 combine 按 recv_src_metadata[:, 2:] 读取, 即我们的 atomic 行
    row_expert_global = row_expert + ep_offset
    x, probs = get_combine_input(recv_x, recv_probs, row_expert_global)
    hs_out, probs_out, _ = buffer.combine(x, handle, topk_weights=probs)
    assert bool((hs_out == hs_embed).all())
    assert bool((probs_out == probs_embed).all())

    # fp8 的 handle: 按相同 (token, topk) 槽位把 bf16 的 combine 输入搬到 fp8 的行上
    x_ = paddle.zeros_like(x)
    x_[rows_fp8] = x[rows_bf16]
    probs_ = paddle.zeros_like(probs)
    probs_[rows_fp8] = probs[rows_bf16]
    hs_out_, probs_out_, _ = buffer.combine(x_, handle_, topk_weights=probs_)
    assert bool((hs_out_ == hs_embed).all())
    assert bool((probs_out_ == probs_embed).all())

    _, row_expert_nd, _ = get_row_layout(handle_nd.num_recv_tokens_per_expert_list)
    x_nd, probs_nd = get_combine_input(recv_x_nd, recv_probs_nd, row_expert_nd + ep_offset)
    hs_out_nd, probs_out_nd, _ = buffer_nd.combine(x_nd, handle_nd, topk_weights=probs_nd)
    assert bool((hs_out_nd == hs_embed).all())
    assert bool((probs_out_nd == probs_embed).all())

    ############################## CACHED (BWD A) ##############################

    # 反向: cached dispatch + 新的 atomic 行 (与 V1 相同); recv 下标与前向一致
    for name, x_in, ref in (("bf16-cached", hidden_states, ref_x), ("fp8-cached", hidden_states_fp8, ref_x_fp8)):
        recv_x_c, recv_indices_c, recv_probs_c, handle_c, unzip_c = dispatch_unzip(buffer, x_in, handle=handle)
        assert handle_c is handle and recv_probs_c is None
        assert bool((recv_indices_c == recv_indices).all()), name
        check_unzip(name, handle_c, recv_x_c, recv_indices_c, None, unzip_c,
                    ref, None, ref_handle, cached=True)
        if name == "bf16-cached":
            # zip 后走非展开的 combine
            x_c, _ = get_combine_input(recv_x_c, None, row_expert_global)
            zipped = paddle.zeros([handle.num_recv_tokens, H], dtype="float32")
            for k in range(TOPK):
                slot = unzip_c.zip_to_atomic[:, k]
                rows_k = x_c[slot.clip(min=0).astype("int64")].float()
                zipped += paddle.where((slot >= 0).unsqueeze(1), rows_k, paddle.zeros_like(rows_k))
            handle_nx = copy.copy(handle)
            handle_nx.do_expand = False
            hs_out_c, _, _ = buffer.combine(zipped.cast("bfloat16"), handle_nx)
            assert bool((hs_out_c == hs_embed).all()), name

    dist.barrier()
    print("PASSED")

    ################################# PROFILE ##################################

    results = []
    global topk_indices_g, topk_probs_g
    topk_indices_g, topk_probs_g = topk_indices, topk_probs
    for name, x_in in (("bf16", hidden_states), ("fp8", hidden_states_fp8)):
        results.append((f"{name} baseline", bench(lambda: dispatch_baseline(buffer_nd, x_in, topk_indices, topk_probs))))
        results.append((f"{name} baseline gpu", bench_gpu(lambda: dispatch_baseline(buffer_nd, x_in, topk_indices, topk_probs))))
        results.append((f"{name} baseline+sort", bench(lambda: dispatch_baseline(buffer, x_in, topk_indices, topk_probs))))
        results.append((f"{name} unzip", bench(lambda: dispatch_unzip(buffer, x_in, topk_indices, topk_probs))))
        for num_unzip_sms in (8, 32):
            t_main, t_total = bench_unzip_split(buffer, x_in, num_unzip_sms)
            results.append((f"{name} unzip@{num_unzip_sms} gpu main", t_main))
            results.append((f"{name} unzip@{num_unzip_sms} gpu total", t_total))
        results.append((f"{name} unzip-nd", bench(lambda: dispatch_unzip(buffer_nd, x_in, topk_indices, topk_probs))))
        results.append((f"{name} unzip-cached", bench(lambda: dispatch_unzip(buffer, x_in, handle=handle))))
    print(f"[rank {rank}] " + ", ".join(f"{k}: {v:.1f} us" for k, v in results))


if __name__ == "__main__":
    main()
