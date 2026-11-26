#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>


namespace deep_ep::ep {

namespace unzip {

// Maximum number of staged `(expert, chunk)` completions per warp before releasing them
constexpr int kNumStageEntries = 128;

// Every warp tracks this many independent streams, so that a late token does not block the others
constexpr int kNumTargetStreamsPerWarp = 4;

// Scratch layout (int32, zeroed by the host before launch):
//   `[0, num_local_experts)`: per-expert row counters
//   `num_local_experts`: task queue counter
//   `num_local_experts + 1`: finished warp counter
//   `num_local_experts + 2 + c * num_scaleup_ranks + j`: linked list ending of channel `c` from scale-up peer `j`
constexpr int kNumScratchHeaderInts = 2;

__forceinline__ __device__ int atomic_add_acq_rel_gpu(int* ptr, const int& value) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(value) : "memory");
    return old;
}

__forceinline__ __device__ void st_release_gpu(int* ptr, const int& value) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}

__forceinline__ __device__ void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

}  // namespace unzip

// Streaming receiver of the hybrid dispatch, fused with the expert unzip.
//
// It runs concurrently with the dispatch kernel (on another stream), and consumes the scale-up
// buffer slot by slot: a forwarder publishes `slot_flags[segment][slot] = epoch` after its TMA store
// into this rank has completed. Every received token is copied into the expanded (unzipped) tensor
// at an atomically assigned row (arrival order within each expert, 128-aligned expert regions), and
// once all rows of a chunk are written, a `[expert, m_start, m_size, ready]` task is pushed into
// `task_queue` for the chunked GEMMs.
//
// The receive index `i` (the DeepEP order) is a pure function of the buffer slot, same as the copy
// epilogue: with `kRowForm` (deterministic dispatch), rows are global source ranks and `i` is sorted
// by the source token index; otherwise rows are scale-up source segments.
template <bool kCachedMode, bool kRowForm,
          int kNumSMs, int kNumWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumChannels,
          int64_t kNumTimeoutCycles,
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumThreads = kNumWarps * 32,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          bool kDoCreateLinkedList = not kCachedMode>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_unzip_impl(void* buffer, void* workspace,
                    const int* slot_flags, const int epoch,
                    const int* psum_num_recv_tokens_per_scaleup_rank,
                    const int* num_unaligned_recv_tokens_per_expert,
                    int* psum_num_recv_tokens_per_expert,
                    void* unzipped_x, sf_pack_t* unzipped_sf,
                    const int unzipped_sf_token_stride, const int unzipped_sf_hidden_stride,
                    float* unzipped_probs,
                    topk_idx_t* recv_topk_idx,
                    int* atomic_to_zip, int* zip_to_atomic, int* num_valid_topk,
                    int* recv_src_metadata, int* channel_linked_list,
                    int* scratch, int* chunk_done, int* task_queue,
                    const int num_recv_tokens, const int chunk_size,
                    const int scaleout_rank_idx, const int scaleup_rank_idx) {
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr int kNumRows = kRowForm ? kNumRanks : kNumScaleupRanks;
    constexpr int kNumSlotsPerSegment = kNumScaleoutRanks * kNumMaxTokensPerRank;
    constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
    constexpr int kMetadataStride = 2 + kNumTopk;
    constexpr int kNumGlobalWarps = kNumSMs * kNumWarps;
    EP_STATIC_ASSERT(kNumScaleoutRanks > 1, "Streaming unzip only supports the hybrid dispatch");
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts");
    EP_STATIC_ASSERT(kNumExpertsPerRank <= 32, "Too many local experts");
    EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");

    // Streams: each row is split into `kNumStreamsPerRow` interleaved slot sequences
    constexpr int kNumStreamsPerRow = math::constexpr_ceil_div(kNumGlobalWarps * unzip::kNumTargetStreamsPerWarp, kNumRows);
    constexpr int kNumStreams = kNumRows * kNumStreamsPerRow;
    constexpr int kNumStreamsPerWarp = math::constexpr_ceil_div(kNumStreams, kNumGlobalWarps);
    EP_STATIC_ASSERT(kNumStreamsPerWarp <= 32, "Too many streams per warp");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
    const auto expert_start_idx = kNumExpertsPerRank * rank_idx, expert_end_idx = kNumExpertsPerRank * (rank_idx + 1);
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // Shared memory: `[expert base | expert count | expert chunk base | row exclusive psum]`, then per-warp
    // `[TMA token buffer (with mbarrier) | staged chunk completions]`
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    constexpr int kNumFixedSmemBytes = math::constexpr_align<int>(
        (3 * kNumExpertsPerRank + kNumRows + 1) * sizeof(int), kNumTMAAlignmentBytes);
    const auto s_expert_base = reinterpret_cast<int*>(smem);
    const auto s_expert_count = s_expert_base + kNumExpertsPerRank;
    const auto s_expert_chunk_base = s_expert_count + kNumExpertsPerRank;
    const auto s_row_psum = s_expert_chunk_base + kNumExpertsPerRank;
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto num_warp_smem_bytes = token_layout.get_num_bytes<true>() + unzip::kNumStageEntries * static_cast<int>(sizeof(int));
    const auto warp_smem = math::advance_ptr(smem, kNumFixedSmemBytes + warp_idx * num_warp_smem_bytes);
    const auto tma_buffer = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true, warp_smem);
    const auto stage = math::advance_ptr<int>(warp_smem, token_layout.get_num_bytes<true>());
    const auto scaleup_buffer = layout::BufferLayout<false>(token_layout, kNumScaleupRanks, kNumSlotsPerSegment, buffer);

    // Init TMA
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // Wait for the dispatch notify to publish the prefix sums
    // NOTES: the cached mode reuses the ones in the handle
    if constexpr (not kCachedMode) {
        if (thread_idx == 0) {
            const auto start_clock = clock64();
            while (ptx::ld_acquire_sys(workspace_layout.get_unzip_psum_ready_ptr()) != epoch) {
                if (clock64() - start_clock >= kNumTimeoutCycles) {
                    printf("DeepEP dispatch unzip timeout (prefix sums), scale-out: %d, scale-up: %d, epoch: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, epoch);
                    ptx::trap();
                }
            }
        }
    }
    __syncthreads();

    // Expert metadata and row prefix sums into shared memory
    if (warp_idx == 0) {
        const auto count = lane_idx < kNumExpertsPerRank ?
            ptx::ld_volatile<int>(num_unaligned_recv_tokens_per_expert + lane_idx) : 0;
        const auto base = ptx::warp_exclusive_sum(math::align<int>(count, kExpertAlignment), lane_idx);
        const auto chunk_base = ptx::warp_exclusive_sum(math::ceil_div<int>(count, chunk_size), lane_idx);
        if (lane_idx < kNumExpertsPerRank) {
            s_expert_base[lane_idx] = base;
            s_expert_count[lane_idx] = count;
            s_expert_chunk_base[lane_idx] = chunk_base;
        }

        // The traversal prefix sums are inclusive, appended after the per-scale-up-rank ones in the row form
        const auto traversal_psum = psum_num_recv_tokens_per_scaleup_rank + (kRowForm ? kNumScaleupRanks : 0);
        for (int i = lane_idx; i < kNumRows; i += 32)
            s_row_psum[i + 1] = ptx::ld_volatile<int>(traversal_psum + i);
        if (lane_idx == 0)
            s_row_psum[0] = 0;
    }
    __syncthreads();
    EP_DEVICE_ASSERT(s_row_psum[kNumRows] == num_recv_tokens);

    // Locate a slot of a traversal row
    const auto get_segment_idx = [](const int& row) { return kRowForm ? row % kNumScaleupRanks : row; };
    const auto get_buffer_token_idx = [](const int& row, const int& offset) {
        return kRowForm ? (row / kNumScaleupRanks) * kNumMaxTokensPerRank + offset : offset;
    };
    const auto get_flag_ptr = [=](const int& row, const int& offset) {
        return slot_flags + static_cast<int64_t>(get_segment_idx(row)) * kNumSlotsPerSegment + get_buffer_token_idx(row, offset);
    };

    // Release staged chunk completions, and push the tasks of the completed chunks
    int num_staged = 0;
    const auto release_staged = [&]() {
        // All data writes (TMA stores and plain stores) must be visible before the release
        ptx::tma_store_wait();
        __threadfence();
        __syncwarp();
        for (int k = lane_idx; k < num_staged; k += 32) {
            const auto packed = stage[k];
            const auto expert_idx = packed & 0xff, chunk_in_expert = packed >> 8;
            const auto chunk_idx = s_expert_chunk_base[expert_idx] + chunk_in_expert;
            const auto m_start = s_expert_base[expert_idx] + chunk_in_expert * chunk_size;
            const auto m_size = min(chunk_size, s_expert_count[expert_idx] - chunk_in_expert * chunk_size);
            if (unzip::atomic_add_acq_rel_gpu(chunk_done + chunk_idx, 1) + 1 == m_size) {
                const auto task_ptr = task_queue + atomicAdd(scratch + kNumExpertsPerRank, 1) * 4;
                task_ptr[0] = expert_idx, task_ptr[1] = m_start, task_ptr[2] = m_size;
                unzip::st_release_gpu(task_ptr + 3, 1);
            }
        }
        __syncwarp();
        num_staged = 0;
    };

    // Assign streams to lanes
    int stream_row = -1, stream_offset = 0, stream_end = 0;
    if (const auto stream_idx = global_warp_idx + lane_idx * kNumGlobalWarps;
        lane_idx < kNumStreamsPerWarp and stream_idx < kNumStreams) {
        stream_row = stream_idx / kNumStreamsPerRow;
        stream_offset = stream_idx % kNumStreamsPerRow;
        stream_end = s_row_psum[stream_row + 1] - s_row_psum[stream_row];
    }

    // Consume ready stream heads in round-robin
    int last_picked_lane_idx = -1;
    int64_t idle_start_clock = 0;
    while (true) {
        const bool active = stream_row >= 0 and stream_offset < stream_end;
        if (not ptx::any(active))
            break;

        // Poll heads
        const bool ready = active and ptx::ld_acquire_sys(get_flag_ptr(stream_row, stream_offset)) == epoch;
        const auto ready_mask = ptx::gather(ready);
        if (ready_mask == 0) {
            // Never hold staged completions while waiting for new data
            if (num_staged > 0)
                release_staged();

            // Timeout checks
            if (idle_start_clock == 0) {
                idle_start_clock = clock64();
            } else if (clock64() - idle_start_clock >= kNumTimeoutCycles) {
                if (active) {
                    printf("DeepEP dispatch unzip timeout, scale-out: %d, scale-up: %d, row: %d, offset: %d/%d, "
                           "flag: %d, epoch: %d\n",
                           scaleout_rank_idx, scaleup_rank_idx, stream_row, stream_offset, stream_end,
                           ptx::ld_volatile<int>(get_flag_ptr(stream_row, stream_offset)), epoch);
                }
                ptx::trap();
            }

            // Back off a little to reduce the polling traffic
            __nanosleep(64);
            continue;
        }
        idle_start_clock = 0;

        // Pick the next ready lane after the last one
        const auto shift = last_picked_lane_idx + 1;
        const unsigned hi_mask = shift >= 32 ? 0u : ((ready_mask >> shift) << shift);
        const int picked_lane_idx = ptx::ffs(hi_mask ? hi_mask : ready_mask);
        last_picked_lane_idx = picked_lane_idx;
        const auto row = ptx::exchange(stream_row, picked_lane_idx);
        const auto offset = ptx::exchange(stream_offset, picked_lane_idx);
        if (lane_idx == picked_lane_idx)
            stream_offset += kNumStreamsPerRow;

        // Token location
        const auto token_idx = s_row_psum[row] + offset;
        const auto buffer_token_idx = get_buffer_token_idx(row, offset);
        const auto buffer_token = scaleup_buffer.get_rank_buffer(get_segment_idx(row)).get_token_buffer(buffer_token_idx);

        // Make room for staging, and wait for the previous token's TMA stores to finish reading shared memory
        if (num_staged + kNumTopk > unzip::kNumStageEntries)
            release_staged();
        ptx::tma_store_wait_read();
        __syncwarp();

        // Load the whole token
        // NOTES: the arrival flag was acquired by another lane, `__syncwarp` above orders it before the load
        if (ptx::elect_one_sync()) {
            unzip::fence_proxy_async_global();
            ptx::tma_load_1d(tma_buffer.get_base_ptr(), buffer_token.get_base_ptr(),
                             mbarrier_ptr, tma_buffer.get_num_bytes<false>());
            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, tma_buffer.get_num_bytes<false>());
            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
        }
        __syncwarp();

        // Local experts
        int dst_expert_idx = lane_idx < kNumTopk ? tma_buffer.get_topk_idx_ptr()[lane_idx] : -1;
        const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
        const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
        dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;

        // Assign expanded rows in arrival order
        int slot_in_expert = -1, dst_tensor_idx = -1;
        if (dst_expert_idx >= 0) {
            slot_in_expert = atomicAdd(scratch + dst_expert_idx, 1);
            dst_tensor_idx = s_expert_base[dst_expert_idx] + slot_in_expert;
        }
        const auto dst_mask = ptx::gather(dst_tensor_idx >= 0);
        EP_DEVICE_ASSERT(dst_mask != 0);

        // Maintain linked list for the later combine
        if constexpr (kDoCreateLinkedList) {
            if (ptx::elect_one_sync()) {
                const auto linked_list_idx = tma_buffer.get_linked_list_idx_ptr()[master_src_topk_idx];
                channel_linked_list[linked_list_idx] = token_idx;

                // The ending of `(channel, scale-up peer)` is the max index plus one item
                const auto channel_idx = linked_list_idx / (kNumTokensInLinkedList * kNumScaleupRanks);
                const auto src_scaleup_rank_idx = linked_list_idx % kNumScaleupRanks;
                atomicMax(scratch + kNumExpertsPerRank + unzip::kNumScratchHeaderInts +
                          channel_idx * kNumScaleupRanks + src_scaleup_rank_idx,
                          linked_list_idx + kNumScaleupRanks);
            }
            __syncwarp();
        }

        // Issue TMA stores for data
        if (dst_tensor_idx >= 0) {
            ptx::tma_store_1d(math::advance_ptr(unzipped_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes),
                              tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();

        // Store SF
        if constexpr (kNumSFPacks > 0) {
            constexpr auto kNumFullIters = kNumSFPacks / 32;
            const bool do_last_iter = (kNumSFPacks % 32 != 0) and (kNumFullIters * 32 + lane_idx < kNumSFPacks);
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");

            // Load into registers
            const auto smem_src_ptr = tma_buffer.get_sf_ptr();
            sf_pack_t reg_src[kNumFullIters + 1];
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k)
                reg_src[k] = smem_src_ptr[k * 32 + lane_idx];
            if (do_last_iter)
                reg_src[kNumFullIters] = smem_src_ptr[kNumFullIters * 32 + lane_idx];

            // Iterate through all valid indices and store into output buffer
            const auto sf_token_stride_i64 = static_cast<int64_t>(unzipped_sf_token_stride);
            const auto sf_hidden_stride_i64 = static_cast<int64_t>(unzipped_sf_hidden_stride);
            auto mask = dst_mask;
            while (mask) {
                const int valid_lane_idx = __ffs(mask) - 1;
                const auto gmem_dst = unzipped_sf + ptx::exchange(dst_tensor_idx, valid_lane_idx) * sf_token_stride_i64;
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * sf_hidden_stride_i64] = reg_src[k];
                if (do_last_iter)
                    gmem_dst[(kNumFullIters * 32 + lane_idx) * sf_hidden_stride_i64] = reg_src[kNumFullIters];
                mask ^= 1 << valid_lane_idx;
            }
        }

        // Expanded weights and mappings
        if (dst_tensor_idx >= 0) {
            if (unzipped_probs != nullptr)
                unzipped_probs[dst_tensor_idx] = tma_buffer.get_topk_weights_ptr()[lane_idx];
            atomic_to_zip[dst_tensor_idx] = token_idx;
        }
        if (lane_idx < kNumTopk) {
            zip_to_atomic[token_idx * kNumTopk + lane_idx] = dst_tensor_idx;
            recv_topk_idx[token_idx * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);
        }
        if (ptx::elect_one_sync())
            num_valid_topk[token_idx] = __popc(dst_mask);

        // Metadata for combine (skipped in cached mode as the handle's are reused)
        // NOTES: same as the copy epilogue, the second item is the in-segment slot with the master top-k lane
        if constexpr (not kCachedMode) {
            if (ptx::elect_one_sync()) {
                recv_src_metadata[token_idx * kMetadataStride + 0] = *tma_buffer.get_src_token_global_idx_ptr();
                recv_src_metadata[token_idx * kMetadataStride + 1] = buffer_token_idx * kNumTopk + master_src_topk_idx;
            }
            if (lane_idx < kNumTopk)
                recv_src_metadata[token_idx * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
        }

        // Stage chunk completions
        if (dst_tensor_idx >= 0)
            stage[num_staged + __popc(dst_mask & ((1u << lane_idx) - 1))] = ((slot_in_expert / chunk_size) << 8) | dst_expert_idx;
        num_staged += __popc(dst_mask);
        __syncwarp();
    }

    // Release the remaining ones
    if (num_staged > 0)
        release_staged();

    // The last finished warp finalizes the global metadata
    int is_last_warp = 0;
    if (lane_idx == 0) {
        __threadfence();
        is_last_warp = unzip::atomic_add_acq_rel_gpu(scratch + kNumExpertsPerRank + 1, 1) == kNumGlobalWarps - 1;
    }
    if (not ptx::exchange(is_last_warp, 0))
        return;
    __threadfence();

    // Linked list endings
    if constexpr (kDoCreateLinkedList) {
        const auto linked_list_endings = scratch + kNumExpertsPerRank + unzip::kNumScratchHeaderInts;
        for (int k = lane_idx; k < kNumChannels * kNumScaleupRanks; k += 32) {
            const auto channel_idx = k / kNumScaleupRanks, src_scaleup_rank_idx = k % kNumScaleupRanks;
            const auto ending = max(ptx::ld_volatile<int>(linked_list_endings + k),
                                    channel_idx * (kNumTokensInLinkedList * kNumScaleupRanks) + src_scaleup_rank_idx);
            channel_linked_list[ending] = -1;
        }
    }

    // Same semantics as the copy epilogue in expand mode: aligned bases plus the actual counts
    if constexpr (not kCachedMode) {
        if (lane_idx < kNumExpertsPerRank)
            psum_num_recv_tokens_per_expert[lane_idx] = s_expert_base[lane_idx] + s_expert_count[lane_idx];
    }
}

}  // namespace deep_ep::ep
