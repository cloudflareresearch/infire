#pragma once

#include "tensor_tiles_common.cuh"

class Barrier {
  u64 _bar;

public:
  __device__ void init(u32 expected_count) {
    ptx::mbarrier_init(&_bar, expected_count);
  }

  __device__ u64 *raw() { return &_bar; }

  __device__ void arrive() { ptx::mbarrier_arrive(&_bar); }

  __device__ void arrive_expect_tx(const usize tx_bytes) {
    ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                   ptx::space_shared, &_bar, tx_bytes);
  }

  // Relaxed-ordering variant: use when the arriving thread issues no shared
  // writes that consumers depend on (e.g. a TMA-only producer, where data
  // visibility is carried by the bulk-copy transaction count itself).
  __device__ void arrive_expect_tx_relaxed(const usize tx_bytes) {
    ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta,
                                   ptx::space_shared, &_bar, tx_bytes);
  }

  __device__ void wait(i32 &parity) {
    while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta,
                                          &_bar, parity))
      ;
    parity ^= 1;
  }

  __device__ void wait_parity(const i32 parity) {
    while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta,
                                          &_bar, parity))
      ;
  }
};
