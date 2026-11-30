#pragma once

#include "barrier.cuh"

template <usize Stages> class TmaPipelineState {
  usize stage_;
  u32 phase_;
  u32 count_;

public:
  __device__ constexpr TmaPipelineState(usize stage, u32 phase, u32 count)
      : stage_(stage), phase_(phase), count_(count) {}

  __device__ static constexpr TmaPipelineState producer_start() {
    return TmaPipelineState(0, 1, 0);
  }

  __device__ static constexpr TmaPipelineState consumer_start() {
    return TmaPipelineState(0, 0, 0);
  }

  __device__ constexpr usize stage() const { return stage_; }
  __device__ constexpr u32 phase() const { return phase_; }
  __device__ constexpr u32 count() const { return count_; }

  __device__ __forceinline__ void advance() {
    count_++;
    stage_++;
    if (stage_ == Stages) {
      stage_ = 0;
      phase_ ^= 1;
    }
  }
};

template <usize Stages, usize ConsumerWarpgroups>
class TmaPipelineNoCluster {
  static_assert(Stages > 0);
  static_assert(ConsumerWarpgroups > 0);
  Barrier full_[Stages];
  Barrier empty_[Stages];

public:
  __device__ __forceinline__ void init() {
    if (threadIdx.x == 0) {
#pragma unroll
      for (usize stage = 0; stage < Stages; stage++) {
        full_[stage].init(1);
        empty_[stage].init(ConsumerWarpgroups);
      }
      barrier_init_fence();
    }
    __syncthreads();
  }

  __device__ __forceinline__ Barrier &
  producer_acquire(const TmaPipelineState<Stages> &state, usize tx_bytes) {
    empty_[state.stage()].wait_parity(state.phase());
    full_[state.stage()].arrive_expect_tx_relaxed(tx_bytes);
    return full_[state.stage()];
  }

  __device__ __forceinline__ void
  producer_wait_manual(const TmaPipelineState<Stages> &state) {
    empty_[state.stage()].wait_parity(state.phase());
  }

  __device__ __forceinline__ void
  producer_commit_manual(const TmaPipelineState<Stages> &state) {
    full_[state.stage()].arrive();
  }

  __device__ __forceinline__ void
  consumer_wait(const TmaPipelineState<Stages> &state) {
    full_[state.stage()].wait_parity(state.phase());
  }

  __device__ __forceinline__ void
  consumer_release(const TmaPipelineState<Stages> &state, usize warpgroup_lane) {
    if (warpgroup_lane == 0)
      empty_[state.stage()].arrive();
  }
};
