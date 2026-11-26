########################################
#
# aq submit --nodes 2 -u liangshuhao mpirun python ../../../tests/run.py all test_internode_baseline.py
# aq wait <tid>
# aq logs <tid>
#
########################################

import os
import sys

import paddle
import paddle.distributed as dist
from paddle.distributed import fleet
import paddle.nn.functional as F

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
FP8_ALIGN = 128
FP8_BLOCK_SIZE = 512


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


def dispatch_func(buffer, x, topk_idx=None, topk_weights=None, handle=None, fp8=False):
    if fp8:
        x = quant_input(x)

    if topk_idx is None:
        assert topk_weights is None and handle is not None
        router_args = dict(handle=handle)
    else:
        assert topk_weights is not None and handle is None
        router_args = dict(topk_idx=topk_idx, topk_weights=topk_weights, num_experts=E)

    recv_x, recv_indices, recv_probs, handle, event = buffer.dispatch(
        x,
        **router_args,
        num_sms=NUM_COMM_SMS,
        do_expand=True,
        do_zero_padding=True,
        expert_alignment=FP8_ALIGN,
        use_tma_aligned_col_major_sf=True,
    )

    assert recv_indices is None  # expand 模式不输出 indices
    if topk_idx is None:
        assert recv_probs is None

    if fp8:
        recv_x_fp8, recv_x_scale = recv_x
        seqlen, hidden = recv_x_fp8.shape
        assert recv_x_scale.shape == [seqlen, hidden // FP8_BLOCK_SIZE]
        assert recv_x_scale.strides == [1, seqlen]  # dispatch 收到的 scale 是转置的

    return recv_x, recv_probs, handle


def safe_norm_bf16(x):
    x_fp32 = x.float()
    amax = x_fp32.abs().max(axis=-1, keepdim=True)
    x_scaled = x_fp32 / amax * (256 // TOPK)
    return x_scaled.round().cast("bfloat16")


def main():
    pg_collection = initialize_fleet()
    group = pg_collection.ep
    num_local_experts = E // group.world_size
    ep_offset = num_local_experts * group.rank

    buffer = deep_ep.EPBuffer(
        group,
        num_max_tokens_per_rank=S,
        hidden=H,
        num_topk=TOPK,
        deterministic=True,
    )

    ################################## ROUTE ###################################

    hidden_states = paddle.randn([S, H], dtype="bfloat16")
    scores = paddle.randn([S, E])
    topk_probs, topk_indices = scores.topk(TOPK, axis=1)

    ################################# DISPATCH #################################

    # first dispatch
    recv_x, recv_probs, _ = dispatch_func(buffer, hidden_states, topk_indices, topk_probs)
    recv_x_, recv_probs_, handle = dispatch_func(
        buffer, hidden_states, topk_indices, topk_probs, fp8=True)

    recv_x_fp8, recv_x_scale = quant_input(recv_x)
    assert (recv_x_fp8 == recv_x_[0]).all()
    # DeepEP 对于 padding 行的 scale 输出全 0, 而 paddle 输出 0x7f7f7f7f 即 1.0
    assert paddle.where(
        recv_x_[1] != 0, recv_x_scale == recv_x_[1], recv_x_scale == 0x7f7f7f7f).all()
    assert (recv_probs == recv_probs_).all()

    # cached dispatch
    recv_x__, _, _ = dispatch_func(buffer, hidden_states, handle=handle)
    recv_x___, _, _ = dispatch_func(buffer, hidden_states, handle=handle, fp8=True)

    assert (recv_x == recv_x__).all()
    assert (recv_x_[0] == recv_x___[0]).all()
    assert (recv_x_[1] == recv_x___[1]).all()

    ################################# COMBINE ##################################

    tokens_per_expert = handle.num_recv_tokens_per_expert_list
    global_m_indices = paddle.concat([
        paddle.full([n], i, dtype="int32")
        for i, n in enumerate(tokens_per_expert, ep_offset)
    ])
    pos = paddle.arange(H).float() / 100.0
    m_freqs = (global_m_indices.float().unsqueeze(1) * pos).cos()  # [T, H]

    # 将 recv_x 乘上对应专家的 rope, 确认其发到了正确的专家;
    # 然后逐行“量化”到 BF16 可以安全表示的整数范围, 保证 topk 个相加不超过 [-256.0, 256.0]
    recv_x = safe_norm_bf16(recv_x.float() * m_freqs)

    # probs 是标量, 乘上对应专家全局下标 +2 的 log 值即可
    recv_probs = recv_probs * (global_m_indices + 2).float().log()

    hs_out, probs_out, _ = buffer.combine(recv_x, handle, topk_weights=recv_probs)

    freqs = (topk_indices.float().unsqueeze(2) * pos).cos()  # [S, K, H]
    hs_embed = safe_norm_bf16(hidden_states.unsqueeze(1).float() * freqs).sum(axis=1)
    probs_embed = topk_probs * (topk_indices + 2).float().log()

    assert (hs_out == hs_embed).all()
    assert (probs_out == probs_embed).all()  # probs 在 combine 时只是 scatter, 不存在归约

    dist.barrier()
    print("PASSED")

    ################################# PROFILE ##################################


if __name__ == "__main__":
    main()
