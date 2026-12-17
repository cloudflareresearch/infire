#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuComplex.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#pragma nv_diag_suppress 2361

#define MIN_TEMP (1e-2)

namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;

typedef nv_bfloat16 bf16;
typedef float f32;

typedef nv_bfloat162 bf16x2;
typedef float2 f32x2;

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

typedef int8_t i8;
typedef int32_t i32;

typedef u32 usize;

// Qwen2 Q/K/V projection biases are added before RoPE and cache writes.
template <usize COLS>
__global__ void add_qkv_bias(bf16 *__restrict__ qkv,
                            const bf16 *__restrict__ bias,
                            const __grid_constant__ usize stride) {
  const usize col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col < COLS) {
    const usize offset = blockIdx.x * stride + col;
    qkv[offset] = __hadd(qkv[offset], bias[col]);
  }
}

#include "peer_allreduce.cuh"

#include "ptx.cuh"
#include "reduce.cuh"

/**
 * Tensor map descriptor. This is copied form "cuda.h", which requires
 * "stdlib.h" which nvrtc doesn't like
 */
#define CU_TENSOR_MAP_NUM_QWORDS 16
typedef struct CUtensorMap_st {
  alignas(64) u64 opaque[CU_TENSOR_MAP_NUM_QWORDS];
} CUtensorMap;

#include "shared_memory_tile.cuh"
#include "tma_pipeline.cuh"

template <class Tile, usize N> struct PretiledTmaMap {
  TmaMap<Tile> tiles[N];
};

#ifndef PAGE_TOKENS
#define PAGE_TOKENS 256
#endif

struct AttentionLayerConfig {
  u64 chunk_size;
  u64 page_count;
  u64 chunked_page_alignment;

  __device__ constexpr u32
  get_page(u32 pos, const u32 *__restrict__ page_alloc_map) const {
    if (chunk_size == 0)
      return page_alloc_map[pos / PAGE_TOKENS];
    else
      return page_alloc_map[(pos % chunk_size) / PAGE_TOKENS] /
             chunked_page_alignment;
  }
};

struct alignas(4) PromptParams {
  // New token to process, if new_prompt == 1
  u32 token;
  // New position to process, if new_prompt == 1
  u32 position;
  // New cache page to assign to this task
  i32 page;
  // Sampling params
  f32 top_p;
  f32 temperature;
  u32 top_k;
  f32 presence_penalty;
  f32 repetition_penalty;
  f32 frequency_penalty;
  f32 rand;
  // If this is not a new prompt (but a continue prompt), continue the prompt
  // from the batch slot with this value
  u16 slot;
  // The cache slot to use
  u16 cache_slot;
  u8 new_prompt;
  u8 skip_sampling;
  u8 use_penalties;
  // Complete host-owned Continue state; do not consult params_prev.
  u8 explicit_host_continuation;
};

struct alignas(4) PrefillInstruction {
  // The cache slot to use.
  u16 cache_slot;
  // Number of prefill tokens in this batch.
  u16 len;
  // Position of first token in this batch.
  u32 position;
  u32 batch_pos;
};

__device__ __forceinline__ usize prefill_len(const PrefillInstruction &p) {
  return (usize)p.len + 1;
}

// Prepare an incoming batch by going over incoming batch parameters and merging
// them with current decoding tasks.
template <usize ALLOC_MAP_SIZE>
__global__ void merge_params(PromptParams *__restrict__ params,
                             const PromptParams *__restrict__ params_prev,
                             const PromptParams *__restrict__ params_in,
                             u32 *__restrict__ page_alloc_map,
                             const __grid_constant__ usize batch_size,
                             const __grid_constant__ usize max_tasks,
                             const __grid_constant__ u32 relay_tokens) {
  auto group = cg::this_cluster();

  usize batch = group.thread_rank();

  // NOTE: every thread in the cluster MUST reach `group.sync()` below --
  // the cluster barrier deadlocks if any thread returns early. The grid is
  // sized `ceil(batch_size/1024)` blocks of `ceil(batch_size/grid_x)` threads,
  // so the total thread count only equals `batch_size` when `grid_x` divides it
  // evenly (e.g. 8192, 16384); for ragged counts (e.g. 12609) the tail threads
  // have `batch >= batch_size` and must still participate in the barrier while
  // skipping the read/write work. Guard the work with `active` instead of an
  // early return.
  bool active = batch < batch_size;

  PromptParams incoming_params;
  PromptParams current_params;
  if (active) {
    incoming_params = params_in[batch];
    if (incoming_params.explicit_host_continuation == 1) {
      // Host state is already complete and position-exact. In particular, do
      // not read the batch-global predecessor table, relay a global token, or
      // increment the position for this independently reconstructed row.
      current_params = incoming_params;
    } else {
      // PP1 chain source: sampling updates this same device params table in
      // stream order, so preserve the existing fast predecessor merge.
      current_params = params_prev[incoming_params.slot];
      if (relay_tokens != 0)
        current_params.token = incoming_params.token;
      current_params.position += 1;
      current_params.rand = incoming_params.rand;
    }
  }

  group.sync();

  if (active) {
    if (incoming_params.new_prompt == 1 ||
        incoming_params.explicit_host_continuation == 1)
      params[batch] = incoming_params;
    else
      params[batch] = current_params;

    if (incoming_params.page != -1 && (usize)params[batch].cache_slot < max_tasks &&
        params[batch].position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
      // Want to add a new kv page for this task
      page_alloc_map[ALLOC_MAP_SIZE * params[batch].cache_slot +
                     params[batch].position / PAGE_TOKENS] = incoming_params.page;
    }
  }
}

template <usize ALLOC_MAP_SIZE>
__global__ void merge_params_prefill(PromptParams *__restrict__ params,
                                     const PromptParams *__restrict__ params_in,
                                     u32 *__restrict__ page_alloc_map,
                                     const __grid_constant__ usize batch_size,
                                     const __grid_constant__ usize max_tasks) {
  usize batch = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch >= batch_size)
    return;

  PromptParams incoming_params = params_in[batch];
  params[batch] = incoming_params;

  // Bounds-check the write: the map row must exist. (Defensive -- a corrupt
  // PromptParams must never scribble the page table at a wild offset.)
  if (incoming_params.page != -1 &&
      (usize)incoming_params.cache_slot < max_tasks &&
      incoming_params.position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
    page_alloc_map[ALLOC_MAP_SIZE * incoming_params.cache_slot +
                   incoming_params.position / PAGE_TOKENS] = incoming_params.page;
  }
}

// Gather the embeddings for multiple tokens into matrix `out` with dimensions
// `(gridDim.x x HIDDEN_SIZE)`. `out`: matrix with dimentions `(gridDim.x x
// HIDDEN_SIZE)` with the embedded tokens. `embed_tokens`: matrix with the
// dimentions `(vocabSize x HIDDEN_SIZE)` with the token embeddings. `params`: a
// vector of length `gridDim.x` holding the parameters from the next forward
// pass. Block dimensions: x - min(1024, HIDDEN_SIZE), y - 1, z - 1 Grid
// dimensions: x - number of tokens to embed, y - 1, z - 1
template <typename T, usize HIDDEN_SIZE, usize VOCAB_SIZE,
          bool COUNT_FREQUENCIES>
__global__ void gather_embeddings(T *__restrict__ out,
                                  const T *__restrict__ embed_tokens,
                                  PromptParams *__restrict__ params,
                                  u32 *__restrict__ frequencies) {
  usize x = threadIdx.x;
  usize batch = blockIdx.x;

  usize token = params[batch].token;

  constexpr usize size = HIDDEN_SIZE * sizeof(T) / sizeof(f32x2);
  f32x2 *out_u = (f32x2 *)&out[batch * HIDDEN_SIZE];
  f32x2 *token_u = (f32x2 *)&embed_tokens[token * HIDDEN_SIZE];

  for (usize off = x; off < size; off += blockDim.x)
    out_u[off] = token_u[off];

  // Update the frequency count for the token, needed for penalty calculations
  // when GPU sampling
  if constexpr (COUNT_FREQUENCIES) {
    if (x == 0)
      atomicAdd(&frequencies[params[batch].cache_slot * VOCAB_SIZE + token], 1);
  }
}

// Perform Root Mean Square Layer Normalization on a batch of vectors.
// Block dimensions: x - min(1024, HIDDEN_SIZE), y - 1, z - 1
// Grid dimensions: x - batch size, y - 1, z - 1
// Clustering: can be clustered up to 8 blocks in the x dimension
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ __cluster_dims__(CLUSTER_SIZE, 1,
                            1) void rmsnorm(bf16 *__restrict__ vout,
                                            const bf16 *__restrict__ v,
                                            const bf16 *__restrict__ weight,
                                            const __grid_constant__ f32 eps,
                                            const __grid_constant__ usize row_stride) {
  static_assert(HIDDEN_SIZE % 8 == 0,
                "rmsnorm requires HIDDEN_SIZE to be a multiple of 8");

  // Cache v*weight (as f32) for this row in shared memory during the
  // sum-of-squares pass so the second pass only reads smem and multiplies by
  // the scale -- avoids re-reading v and weight from global memory. Each thread
  // reads back exactly the indices it wrote (same stride in both loops), so no
  // __syncthreads is needed between the passes.
  __shared__ f32x2 vw[HIDDEN_SIZE / 2];

  f32 rms = 0.0;

  usize x = threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = blockDim.x;

  // 128-bit (uint4 = 8 bf16) path. Row bases stay 16-byte aligned because
  // `row_stride` is a multiple of 8 (asserted by the launcher). `row_stride`
  // lets the norm run on a sub-field of a wider packed row (e.g. the fused MLA
  // `[q_latent | kv_c | k_pe]` down-projection) while `HIDDEN_SIZE` remains the
  // field width; it defaults to `HIDDEN_SIZE` for contiguous rows.
  constexpr usize NVEC = HIDDEN_SIZE / 8;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(&v[batch * row_stride]);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);

  for (usize j = x; j < NVEC; j += stride) {
    uint4 vv = v4[j];
    uint4 ww = w4[j];
    bf16x2 *vp = reinterpret_cast<bf16x2 *>(&vv);
    bf16x2 *wp = reinterpret_cast<bf16x2 *>(&ww);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 vi = __bfloat1622float2(vp[k]);
      f32x2 wi = __bfloat1622float2(wp[k]);
      vw[4 * j + k] = make_float2(vi.x * wi.x, vi.y * wi.y);
      rms += vi.x * vi.x + vi.y * vi.y;
    }
  }

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);
  f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);

  uint4 *out4 = reinterpret_cast<uint4 *>(&vout[batch * row_stride]);
  for (usize j = x; j < NVEC; j += stride) {
    uint4 o;
    bf16x2 *op = reinterpret_cast<bf16x2 *>(&o);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 s = vw[4 * j + k];
      op[k] = __float22bfloat162_rn(make_float2(s.x * scale, s.y * scale));
    }
    out4[j] = o;
  }
}

// Decode-sized RMSNorm variant: keep each thread's v*weight values in
// registers across the reduction instead of round-tripping them through
// shared memory. At hidden=7168 / block=256 this is 4 uint4 items = 32 f32
// registers/thread; the grid has only one block per row, so the extra register
// footprint is cheaper than 14KB of shared stores+loads per block.
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ __cluster_dims__(CLUSTER_SIZE, 1, 1) void rmsnorm_reg(
    bf16 *__restrict__ vout, const bf16 *__restrict__ v,
    const bf16 *__restrict__ weight, const __grid_constant__ f32 eps,
    const __grid_constant__ usize row_stride) {
  static_assert(HIDDEN_SIZE % 8 == 0);
  constexpr usize NVEC = HIDDEN_SIZE / 8;
  constexpr usize ITEMS = (NVEC + 255) / 256;
  static_assert(ITEMS <= 4, "register cache budget");

  const usize x = threadIdx.x;
  const usize batch = blockIdx.x;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(&v[batch * row_stride]);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);
  f32x2 vw[ITEMS][4];
  f32 rms = 0.0f;
#pragma unroll
  for (usize it = 0; it < ITEMS; it++) {
    const usize j = x + it * 256;
    uint4 vv = make_uint4(0, 0, 0, 0);
    uint4 ww = make_uint4(0, 0, 0, 0);
    if (j < NVEC) {
      vv = v4[j];
      ww = w4[j];
    }
    const bf16x2 *vp = reinterpret_cast<const bf16x2 *>(&vv);
    const bf16x2 *wp = reinterpret_cast<const bf16x2 *>(&ww);
#pragma unroll
    for (usize k = 0; k < 4; k++) {
      const f32x2 vi = __bfloat1622float2(vp[k]);
      const f32x2 wi = __bfloat1622float2(wp[k]);
      vw[it][k] = make_float2(vi.x * wi.x, vi.y * wi.y);
      rms += vi.x * vi.x + vi.y * vi.y;
    }
  }

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);
  const f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);
  uint4 *out4 = reinterpret_cast<uint4 *>(&vout[batch * row_stride]);
#pragma unroll
  for (usize it = 0; it < ITEMS; it++) {
    const usize j = x + it * 256;
    if (j < NVEC) {
      uint4 o;
      bf16x2 *op = reinterpret_cast<bf16x2 *>(&o);
#pragma unroll
      for (usize k = 0; k < 4; k++) {
        const f32x2 s = vw[it][k];
        op[k] = __float22bfloat162_rn(make_float2(s.x * scale, s.y * scale));
      }
      out4[j] = o;
    }
  }
}

template <usize CLUSTER_SIZE, usize HIDDEN_SIZE, usize PEER_COUNT>
__global__ __cluster_dims__(CLUSTER_SIZE, 1, 1) void peer_reduce_rmsnorm(
    bf16 *__restrict__ vout, bf16 *__restrict__ reduced_state,
    const u64 *__restrict__ peer_ptrs, const bf16 *__restrict__ weight,
    const __grid_constant__ f32 eps) {
  // Stage the cross-peer reduced sum for this batch row in shared memory so the
  // second pass reuses it instead of re-reading and re-summing from peer
  // memory.
  __shared__ f32x2 peer_sum[HIDDEN_SIZE / 2];

  f32 rms = 0.0;

  usize x = blockIdx.x * blockDim.x + threadIdx.x;
  usize batch = blockIdx.y;

  for (usize offset = x * 2; offset < HIDDEN_SIZE;
       offset += gridDim.x * blockDim.x * 2) {
    f32 sx = 0.0f;
    f32 sy = 0.0f;

    for (usize peer = 0; peer < PEER_COUNT; ++peer) {
      const bf16 *src = reinterpret_cast<const bf16 *>(peer_ptrs[peer]);
      f32x2 vi =
          __bfloat1622float2(*(bf16x2 *)&src[batch * HIDDEN_SIZE + offset]);
      sx += vi.x;
      sy += vi.y;
    }

    peer_sum[offset / 2] = make_float2(sx, sy);
    rms += sx * sx + sy * sy;
  }

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);

  f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);

  for (usize offset = x * 2; offset < HIDDEN_SIZE;
       offset += gridDim.x * blockDim.x * 2) {
    usize batch_offset = batch * HIDDEN_SIZE + offset;
    f32x2 s = peer_sum[offset / 2];
    f32 sx = s.x;
    f32 sy = s.y;

    f32x2 wi = __bfloat1622float2(*(bf16x2 *)&weight[offset]);
    *(bf16x2 *)&reduced_state[batch_offset] =
        __float22bfloat162_rn(make_float2(sx, sy));
    *(bf16x2 *)&vout[batch_offset] = __float22bfloat162_rn(
        make_float2(sx * scale * wi.x, sy * scale * wi.y));
  }
}

template <usize HIDDEN_SIZE, usize FLOOR_SCALE>
__global__ void temperature_tune(bf16 *__restrict__ state,
                                 const PromptParams *__restrict__ params,
                                 const __grid_constant__ f32 attn_scale,
                                 const __grid_constant__ usize state_stride) {
  usize x = threadIdx.x;

  const usize batch = blockIdx.y;

  if (x >= HIDDEN_SIZE / 2)
    return;

  const usize pos = params[batch].position;

  const usize floor = (pos + 1) / FLOOR_SCALE + 1;

  const bf16 scale = __float2bfloat16_rn(__logf((f32)floor) * attn_scale + 1.0);

  const bf16x2 scale_x2 = make_bfloat162(scale, scale);

  for (; x < HIDDEN_SIZE / 2; x += blockDim.x) {
    ((bf16x2 *)(state + batch * state_stride))[x] *= scale_x2;
  }
}

// Dense bf16 decode GEMV: out[row, o] = sum_k in[row, k] * weight[o, k],
// f32 accumulation. One block per (row, output): the warps split the K range
// and combine through smem (the shape the int4 decode GEMVs already measure
// at the memory roofline). cuBLASLt's m=1 nvjet kernels sit 2-8x off the
// roofline at the decode projections' tall/skinny shapes (measured: the
// 384x7168 router at 12.6us vs a 1.6us floor, 1536x1536 q_b at 7.1 vs 1.3).
__global__ __launch_bounds__(256, 4) void gemv_decode_bf16(
    bf16 *__restrict__ out, const __grid_constant__ usize out_stride,
    const bf16 *__restrict__ in, const __grid_constant__ usize in_stride,
    const bf16 *__restrict__ weight, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  constexpr u32 WARPS = 8;
  const usize row = blockIdx.y;
  const usize o = blockIdx.x;
  const bf16 *in_row = in + row * in_stride;
  const bf16 *wrow = weight + o * k;
  const u32 lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const usize kvec = k / 8;
  f32 acc = 0.f;
  for (usize j = wid * 32 + lane; j < kvec; j += WARPS * 32) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wrow) + j);
    const uint4 iv = __ldg(reinterpret_cast<const uint4 *>(in_row) + j);
    const bf16 *wb = reinterpret_cast<const bf16 *>(&wv);
    const bf16 *ib = reinterpret_cast<const bf16 *>(&iv);
#pragma unroll
    for (usize t = 0; t < 8; t++)
      acc += __bfloat162float(wb[t]) * __bfloat162float(ib[t]);
  }
#pragma unroll
  for (u32 d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
  __shared__ f32 partials[WARPS];
  if (lane == 0) partials[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    // The launcher sizes the block to the kvec count (short-k shapes get
    // fewer than WARPS warps); only read the partials that were written.
    acc = (lane < (blockDim.x >> 5)) ? partials[lane] : 0.f;
#pragma unroll
    for (u32 d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (lane == 0) out[row * out_stride + o] = __float2bfloat16(acc);
  }
}


__device__ inline f32 silu_one(const f32 x) { return x / (1.0f + expf(-x)); }

__device__ inline f32x2 silu_two(const f32x2 x) {
  f32 a = x.x / (1.0f + expf(-x.x));
  f32 b = x.y / (1.0f + expf(-x.y));
  return make_float2(a, b);
}

template <usize INTERMEDIATE_SIZE>
__global__ void
silu(bf16 *__restrict__ gate, const __grid_constant__ usize gate_stride,
     const bf16 *__restrict__ up, const __grid_constant__ usize up_stride) {
  static_assert(INTERMEDIATE_SIZE % 8 == 0,
                "silu requires INTERMEDIATE_SIZE to be a multiple of 8");

  // Rows are indexed on `blockIdx.x` (max 2^31-1); the intermediate-column
  // tiles ride on `blockIdx.y`. The row count (routed tokens = batch * top_k in
  // the MoE) can exceed the 65535 `grid.y`/`grid.z` limit, so it MUST use the
  // x-dimension.
  usize x = blockDim.x * blockIdx.y + threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = (usize)gridDim.y * blockDim.x;

  // 128-bit (uint4 = 8 bf16) path. INTERMEDIATE_SIZE and both row strides are
  // multiples of 8 (the strides are checked in the launcher), so every row base
  // stays 16-byte aligned.
  constexpr usize NVEC = INTERMEDIATE_SIZE / 8;
  bf16 *g_row = &gate[batch * gate_stride];
  const bf16 *u_row = &up[batch * up_stride];

  for (usize j = x; j < NVEC; j += stride) {
    uint4 gv = *(uint4 *)&g_row[j * 8];
    uint4 uv = *(uint4 *)&u_row[j * 8];
    bf16x2 *gp = reinterpret_cast<bf16x2 *>(&gv);
    bf16x2 *up2 = reinterpret_cast<bf16x2 *>(&uv);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      gp[k] = __float22bfloat162_rn(silu_two(__bfloat1622float2(gp[k]))) *
              up2[k];
    }
    *(uint4 *)&g_row[j * 8] = gv;
  }
}

// Expert-grouped batched GEMM: computes
// `D[rows, BN] = state[rows, K] @ experts[e][BN, K]^T` over the tokens routed
// to each expert, tiling the M (token) dimension into `BM`-row chunks.
//
// Load balancing: every block computes exactly ONE output tile
// `(expert, m_chunk, n_stripe)`. `blockIdx.x` selects the `BN`-column stripe
// and `blockIdx.y` is a *global* m-chunk index flattened across all experts;
// the block recovers `(expert, local_m_chunk)` from a prefix sum over
// `expert_counts`. Because every tile is the same cost (full-K reduction, fixed
// WGMMA-M), the hardware scheduler packs the equal-cost blocks densely across
// SMs, eliminating the per-expert load-imbalance tail of the old
// one-block-per-expert design (which looped a variable number of m-chunks). The
// host over-provisions `grid_y` to an upper bound; blocks past the actual
// m-chunk count early-exit.
//
// One producer thread streams `state`/`experts` tiles through a `Q_SIZE` ring
// via TMA; `CONSUMERS` warpgroups each own a `BN`-column output stripe, run the
// WGMMA K-loop into register accumulators, stage the result into a swizzle-free
// output tile and TMA it back. All shared-memory staging, WGMMA issue and the
// mbarrier handshakes go through the `SharedMemoryTile` / `WgmmaAcc` /
// `Barrier` / `TmaMap` abstractions (see shared_memory_tile.cuh, wgmma_acc.cuh)
// rather than raw PTX intrinsics. The kernel ABI (and so the host launcher) is
// unchanged: `TmaMap<Tile>` / `PretiledTmaMap<...>` are layout-compatible with
// the `CUtensorMap` descriptors built host-side.
// INT4 dequant helpers (shared by the INT4 branch of matmul_experts_wgmma).
__device__ __forceinline__ usize swizzle128_bf16_idx(bf16 *base, usize row,
                                                     usize col) {
  constexpr usize BBits = 3;
  constexpr usize MBase = 4;
  constexpr usize SShift = BBits;
  constexpr usize bit_msk = (1 << BBits) - 1;
  constexpr usize yyy_msk = bit_msk << (MBase + SShift);

  usize base_addr = static_cast<u32>(__cvta_generic_to_shared(base));
  usize offset = base_addr + (row * 64 + col) * sizeof(bf16);
  return ((offset ^ ((offset & yyy_msk) >> SShift)) - base_addr) / sizeof(bf16);
}

// (a & b) | c in one LOP3 (immLut 0xEA).
__device__ __forceinline__ u32 lop3_and_or(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// The int4 expert weights are stored MARLIN-ORDER (marlin_repack_int4_* in
// experts.rs, applied at load): each row's [K/8] words group the 32 k-values
// of one 32-wide scale group into 4 mma-fragment-order words, word j holding
//   [q(2j), q(2j+8), q(2j+16), q(2j+24), q(2j+1), q(2j+9), q(2j+17), q(2j+25)]
// (k offsets within the group; q is the +8-biased int4). Rows stay contiguous
// (the flat [N][K/8] shape is unchanged -- only the nibble->k mapping moves).
//
// Dequant uses the magic-number trick with ONE lop3 per bf16x2 pair:
//   bf16 bits `0x4300 | u` reinterpret to `128.0 + u` exactly for u in [0,15];
//   the weight is `(u-8) * scale` = `((128+u) - 136) * scale`, exact before
//   the single-rounding multiply -- bit-identical to the old shift/mask
//   sequence at ~half the integer ALU (ncu showed the dequant XU/ALU-bound).
//
// Within a group, the 8 k-contiguous outputs of one 16B smem store
// (k = 8u..8u+8) gather nibble u and nibble u+4 of each of the group's 4
// words: pair t of block u is lop3(word_t >> 4u, 0x000F000F, 0x43004300) =
// k (8u+2t, 8u+2t+1). So a (col, group) still costs 1x LDS.128 + 4x STS.128.

template <usize BN>
__device__ __forceinline__ void
dequant_experts_int4_tile(bf16 *dst, const u32 *src, const u32 *scale_tile,
                          const usize scale_tile_idx, const usize tid) {
  for (usize group_idx = tid; group_idx < BN * 2; group_idx += 128) {
    usize n_local = group_idx >> 1;
    usize scale_group = group_idx & 1;
    bf16x2 scale_pair = reinterpret_cast<const bf16x2 *>(
        scale_tile)[n_local * 4 + scale_tile_idx];
    bf16 scale = scale_group == 0 ? __low2bfloat16(scale_pair)
                                  : __high2bfloat16(scale_pair);
    bf16x2 scale_x2 = make_bfloat162(scale, scale);

    // The group's 4 marlin words are contiguous and 16-byte aligned.
    const uint4 packed4 = *reinterpret_cast<const uint4 *>(
        &src[n_local * 8 + (scale_group << 2)]);
    const u32 words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};

    const bf16 bias = __float2bfloat16(136.0f);
    const bf16x2 bias2 = make_bfloat162(bias, bias);
#pragma unroll
    for (usize u = 0; u < 4; u++) {
      union {
        bf16x2 h[4];
        uint4 v;
      } out;
#pragma unroll
      for (usize t = 0; t < 4; t++) {
        const u32 bits =
            lop3_and_or(words[t] >> (4 * u), 0x000F000Fu, 0x43004300u);
        bf16x2 v2 = *reinterpret_cast<const bf16x2 *>(&bits);
        out.h[t] = __hmul2(__hsub2(v2, bias2), scale_x2);
      }
      // `dst` is 16-byte aligned -- the swizzle only flips byte-offset bits
      // 4..6, preserving the low-4 alignment -- so the STS.128 is valid.
      bf16 *dst_pack =
          &dst[swizzle128_bf16_idx(dst, n_local, (scale_group << 5) + (u << 3))];
      *reinterpret_cast<uint4 *>(dst_pack) = out.v;
    }
  }
}

// `INT4=false` (Llama-4): dense bf16 expert weights streamed straight into the
// WGMMA B tiles. `INT4=true` (Kimi-K2): packed 4-bit weights + per-group bf16
// scales are streamed instead and an extra dequant warpgroup unpacks them into
// bf16 B tiles before the WGMMA consumer runs.
template <usize BN, usize CONSUMERS = 1, usize Q_SIZE = 4, usize N_EXPERTS = 16,
          usize BM = 64, bool INT4 = false>
__global__ __launch_bounds__((CONSUMERS + (INT4 ? 1 : 0)) * 128 + 1, 1) void
matmul_experts_wgmma(
    const __grid_constant__ PretiledTmaMap<
        SharedMemoryTile<bf16, BN, (BM < 64 ? 64 : BM), Swizzle::None,
                         Majority::K>,
        BM>
        res,
    const __grid_constant__ TmaMap<SharedMemoryTile<
        bf16, 64, (BM < 64 ? 64 : BM), Swizzle::Swizzle128B, Majority::K>>
        state,
    const __grid_constant__ TmaMap<
        SharedMemoryTile<bf16, 64, BN, Swizzle::Swizzle128B, Majority::K>>
        experts,
    const __grid_constant__ TmaMap<
        SharedMemoryTile<u32, 8, BN, Swizzle::None, Majority::K>>
        experts_packed,
    const __grid_constant__ TmaMap<
        SharedMemoryTile<u32, 4, BN, Swizzle::None, Majority::K>>
        experts_scale,
    const usize expert_counts[N_EXPERTS], const usize expert_offsets[N_EXPERTS],
    const __grid_constant__ usize k) {
  constexpr usize M_SUBTILE = 64;
  constexpr usize BK = 64;
  constexpr usize BM_MMA = BM < M_SUBTILE ? M_SUBTILE : BM;
  constexpr usize M_TILES = BM_MMA / M_SUBTILE;

  if constexpr (INT4) {
    static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64 || BM == 128,
                  "INT4 BM must be one of {8,16,32,64,128}");
  } else {
    static_assert(BM == 64 || BM == 128);
  }

  using StateTile =
      SharedMemoryTile<bf16, 64, BM_MMA, Swizzle::Swizzle128B, Majority::K>;
  using ExpertTile =
      SharedMemoryTile<bf16, 64, BN, Swizzle::Swizzle128B, Majority::K>;
  using OutTile =
      SharedMemoryTile<bf16, BN, BM_MMA, Swizzle::None, Majority::K>;

  const usize num_block_n = blockIdx.x * CONSUMERS;
  const usize num_blocks_k = k / BK;

  // Recover this block's (expert, local m-chunk) from the global m-chunk index
  // `blockIdx.y` by walking the per-expert m-chunk counts. `expert_counts` is a
  // global pointer, so the naive per-block walk issues up to `N_EXPERTS`
  // dependent global loads -- for the short-K down projection that serial chain
  // dominates the (few-`BK`-step) mainloop. Stage the counts into shared memory
  // once (coalesced) so the walk reads from smem instead. All threads compute
  // the same result; a no-work block (index past the last m-chunk) returns
  // uniformly after the shared load (never before the syncthreads).
  __shared__ usize s_expert_counts[N_EXPERTS];
  __shared__ u32 s_expert;
  __shared__ u32 s_local_mc;
  __shared__ bool s_found;
  for (usize e = threadIdx.x; e < N_EXPERTS; e += blockDim.x)
    s_expert_counts[e] = expert_counts[e];
  if (threadIdx.x == 0)
    s_found = false;
  __syncthreads();

  const u32 global_mc = blockIdx.y;

  // Single-warp cooperative scan: lane L owns the contiguous expert range
  // [L*PER_LANE, (L+1)*PER_LANE); it sums that range's m-chunks, a warp-shuffle
  // exclusive prefix scan turns those into per-lane bases, and the one lane
  // whose [base, base+range) straddles `global_mc` walks its (<=PER_LANE)
  // experts to pin down (expert, local m-chunk). Replaces the per-block serial
  // O(N_EXPERTS) dependent walk that otherwise dominates short-K projections.
  if (threadIdx.x < 32) {
    constexpr u32 PER_LANE = (N_EXPERTS + 31) / 32;
    const u32 lane = threadIdx.x;
    const u32 e0 = lane * PER_LANE;

    u32 range_sum = 0;
    for (u32 i = 0; i < PER_LANE; i++) {
      const u32 e = e0 + i;
      if (e < N_EXPERTS)
        range_sum += (u32(s_expert_counts[e]) + BM - 1) / BM;
    }

    u32 scan = range_sum;
    for (u32 off = 1; off < 32; off <<= 1) {
      const u32 n = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off)
        scan += n;
    }
    const u32 base = scan - range_sum;

    if (global_mc >= base && global_mc < base + range_sum) {
      u32 acc = base;
      for (u32 i = 0; i < PER_LANE; i++) {
        const u32 e = e0 + i;
        if (e >= N_EXPERTS)
          break;
        const u32 mt = (u32(s_expert_counts[e]) + BM - 1) / BM;
        if (global_mc < acc + mt) {
          s_expert = e;
          s_local_mc = global_mc - acc;
          s_found = true;
          break;
        }
        acc += mt;
      }
    }
  }
  __syncthreads();

  if (!s_found)
    return;
  const usize expert = s_expert;
  const usize local_mc = s_local_mc;

  const usize expert_count = s_expert_counts[expert];
  const usize row_in_expert = local_mc * BM;
  const usize remaining_rows = expert_count - row_in_expert;
  const usize rows = remaining_rows < BM ? remaining_rows : BM;
  const usize expert_offset =
      (expert_offsets[expert] - expert_count) + row_in_expert;

  extern __shared__ __align__(1024) u8 smem[];

  if constexpr (!INT4) {
    // ===== bf16 dense experts (Llama-4) =====
    StateTile *a_tile = reinterpret_cast<StateTile *>(smem);
    ExpertTile(*b_tile)[CONSUMERS] = reinterpret_cast<ExpertTile(*)[CONSUMERS]>(
        smem + Q_SIZE * sizeof(StateTile));
    OutTile *d_out =
        reinterpret_cast<OutTile *>(smem + Q_SIZE * sizeof(StateTile) +
                                    Q_SIZE * CONSUMERS * sizeof(ExpertTile));

    __shared__ Barrier tile_full[Q_SIZE];
    __shared__ Barrier tile_empty[Q_SIZE];

    const bool producer = threadIdx.x >= CONSUMERS * 128;
    const usize tid = threadIdx.x % 128;
    const usize cid = threadIdx.x / 128;

    if (threadIdx.x == 0) {
      for (usize q = 0; q < Q_SIZE; q++) {
        tile_full[q].init(1);
        tile_empty[q].init(CONSUMERS * 128);
      }
      async_proxy_fence_shared();
    }

    __syncthreads();

    // ---- Producer: stream A (state) and B (experts) tiles through the ring --
    if (producer) {
      if (tid != 0)
        return;

      i32 parity = 0;

      constexpr usize tile_bytes =
          StateTile::tx_bytes + CONSUMERS * ExpertTile::tx_bytes;

      for (usize block_k = 0; block_k < num_blocks_k; block_k++) {
        const usize q = block_k % Q_SIZE;

        tile_empty[q].wait_parity(parity);
        tile_full[q].arrive_expect_tx_relaxed(tile_bytes);

        for (usize c = 0; c < CONSUMERS; c++)
          experts.load_async(b_tile[q][c].raw_data(), tile_full[q],
                             block_k * BK, (num_block_n + c) * BN, expert);

        state.load_async(a_tile[q].raw_data(), tile_full[q], block_k * BK,
                         expert_offset);

        parity ^= q == (Q_SIZE - 1);
      }

      return;
    }

    // ---- Consumers: WGMMA K-loop -> staged output tile -> TMA store back ----
    i32 parity = 1;

    for (usize q = 0; q < Q_SIZE; q++)
      tile_empty[q].arrive();

    WgmmaAcc<f32, 64, BN> acc[M_TILES];
#pragma unroll
    for (usize m = 0; m < M_TILES; m++)
      acc[m].clear();

    for (usize block_k = 0; block_k < num_blocks_k; block_k++) {
      const usize q = block_k % Q_SIZE;
      if (q == 0)
        parity ^= 1;

      tile_full[q].wait_parity(parity);

      wgmma_fence();
      acc[0].template wgmma<false>(a_tile[q], b_tile[q][cid]);
      if constexpr (M_TILES > 1)
        acc[1].template wgmma_at_row<M_SUBTILE, false>(a_tile[q],
                                                       b_tile[q][cid]);
      wgmma_commit();
      wgmma_wait<0>();

      tile_empty[q].arrive();
    }

    // Stage this tile's accumulator into the swizzle-free output tile and TMA
    // it back. Each block owns a distinct output tile, so no cross-chunk store
    // serialization is needed.
    __barrier_sync_count(cid, 128);

    acc[0].template copy_to_rows<BN, BM_MMA, Swizzle::None, Majority::K, 0>(d_out[cid]);
    if constexpr (M_TILES > 1)
      acc[1].template copy_to_rows<BN, BM_MMA, Swizzle::None, Majority::K, M_SUBTILE>(
          d_out[cid]);

    async_proxy_fence_shared();
    __barrier_sync_count(cid, 128);

    if (tid == 0) {
      res.tiles[rows - 1].store_async(d_out[cid].raw_data(),
                                      (num_block_n + cid) * BN, expert_offset);
      tma_store_commit();
    }

    tma_store_wait_read<0>();
  } else {
    // ===== INT4-quantized experts (Kimi-K2): the producer streams packed
    // weights + per-group scales, a dequant warpgroup unpacks them into bf16 B
    // tiles, and the WGMMA consumer runs on the dequantized tiles. =====
    constexpr usize BK_PACK = BK / 8;
    constexpr usize b_packed_tiles_size =
        Q_SIZE * CONSUMERS * BN * BK_PACK * sizeof(u32);
    constexpr usize b_scale_tiles_size =
        Q_SIZE * CONSUMERS * BN * 4 * sizeof(u32);

    StateTile *a_tile = reinterpret_cast<StateTile *>(smem);
    u32(*b_packed_tile)[CONSUMERS][BN * BK_PACK] =
        reinterpret_cast<u32(*)[CONSUMERS][BN * BK_PACK]>(
            smem + Q_SIZE * sizeof(StateTile));
    ExpertTile(*b_tile)[CONSUMERS] = reinterpret_cast<ExpertTile(*)[CONSUMERS]>(
        smem + Q_SIZE * sizeof(StateTile) + b_packed_tiles_size);
    u32(*b_scale_tile)[CONSUMERS][BN * 4] =
        reinterpret_cast<u32(*)[CONSUMERS][BN * 4]>(
            smem +
            Q_SIZE * (sizeof(StateTile) + CONSUMERS * sizeof(ExpertTile)) +
            b_packed_tiles_size);
    OutTile *d_out = reinterpret_cast<OutTile *>(
        smem + Q_SIZE * (sizeof(StateTile) + CONSUMERS * sizeof(ExpertTile)) +
        b_packed_tiles_size + b_scale_tiles_size);

    __shared__ Barrier tile_full[Q_SIZE];
    __shared__ Barrier tile_empty[Q_SIZE];
    __shared__ Barrier dequant_ready[Q_SIZE];
    __shared__ Barrier write_sync[CONSUMERS];

    constexpr usize DEQUANT_WG = 1;
    const bool dequant = threadIdx.x < 128;
    const bool producer = threadIdx.x >= (DEQUANT_WG + CONSUMERS) * 128;
    const usize tid =
        dequant ? threadIdx.x : (threadIdx.x - DEQUANT_WG * 128) % 128;
    const usize cid = dequant ? 0 : (threadIdx.x - DEQUANT_WG * 128) / 128;

    if (threadIdx.x == 0) {
      for (usize q = 0; q < Q_SIZE; q++) {
        tile_full[q].init(1);
        tile_empty[q].init(CONSUMERS * 128);
        dequant_ready[q].init(128);
      }
      for (usize c = 0; c < CONSUMERS; c++)
        write_sync[c].init(128);
      async_proxy_fence_shared();
    }

    __syncthreads();

    // ---- Producer: stream A (state), packed B weights and per-group scales --
    if (producer) {
      if (tid != 0)
        return;

      i32 parity = 0;

      constexpr usize a_bytes = BM * BK * sizeof(bf16);
      constexpr usize b_bytes = CONSUMERS * BN * BK_PACK * sizeof(u32);
      constexpr usize s_bytes = CONSUMERS * BN * 4 * sizeof(u32);

      for (usize block_k = 0; block_k < num_blocks_k; block_k++) {
        const usize q = block_k % Q_SIZE;
        const usize k_base = block_k * BK;

        tile_empty[q].wait_parity(parity);

        tile_full[q].arrive_expect_tx_relaxed(a_bytes + b_bytes + s_bytes);

        for (usize c = 0; c < CONSUMERS; c++) {
          experts_packed.load_async(b_packed_tile[q][c], tile_full[q],
                                    k_base >> 3, (num_block_n + c) * BN, expert);
          experts_scale.load_async(b_scale_tile[q][c], tile_full[q],
                                   block_k & ~3, (num_block_n + c) * BN, expert);
        }

        state.load_async(a_tile[q].raw_data(), tile_full[q], k_base,
                         expert_offset);

        parity ^= q == (Q_SIZE - 1);
      }

      return;
    }

    // ---- Dequant warpgroup: unpack packed B + scales into bf16 B tiles ----
    if (dequant) {
      i32 parity = 1;
      for (usize block_k = 0; block_k < num_blocks_k; block_k++) {
        const usize q = block_k % Q_SIZE;
        if (q == 0)
          parity ^= 1;

        tile_full[q].wait_parity(parity);

        // One dequant warpgroup unpacks every consumer's B stripe so a single
        // producer + A-tile load is shared across all `CONSUMERS` WGMMA stripes.
        for (usize c = 0; c < CONSUMERS; c++)
          dequant_experts_int4_tile<BN>(b_tile[q][c].raw_data(),
                                        b_packed_tile[q][c], b_scale_tile[q][c],
                                        block_k & 3, tid);

        async_proxy_fence_shared();
        dequant_ready[q].arrive();
      }

      return;
    }

    // ---- Consumers: WGMMA K-loop on dequantized tiles -> TMA store back ----
    i32 parity = 1;

    WgmmaAcc<f32, 64, BN> acc[M_TILES];
#pragma unroll
    for (usize m = 0; m < M_TILES; m++)
      acc[m].clear();

    for (usize q = 0; q < Q_SIZE; q++)
      tile_empty[q].arrive();

    for (usize block_k = 0; block_k < num_blocks_k; block_k++) {
      const usize q = block_k % Q_SIZE;
      if (q == 0)
        parity ^= 1;

      dequant_ready[q].wait_parity(parity);

      wgmma_fence();
      acc[0].template wgmma<false>(a_tile[q], b_tile[q][cid]);
      if constexpr (M_TILES > 1)
        acc[1].template wgmma_at_row<M_SUBTILE, false>(a_tile[q],
                                                       b_tile[q][cid]);
      wgmma_commit();
      wgmma_wait<0>();

      tile_empty[q].arrive();
    }

    // Two-phase barrier across the consumer warpgroup: drain any in-flight
    // store of `d_out` before overwriting it, then publish the new tile.
    write_sync[cid].arrive();
    write_sync[cid].wait_parity(0);
    tma_store_wait_read<0>();

    acc[0].template copy_to_rows<BN, BM_MMA, Swizzle::None, Majority::K, 0>(d_out[cid]);
    if constexpr (M_TILES > 1)
      acc[1].template copy_to_rows<BN, BM_MMA, Swizzle::None, Majority::K, M_SUBTILE>(
          d_out[cid]);

    async_proxy_fence_shared();

    write_sync[cid].arrive();
    write_sync[cid].wait_parity(1);

    if (tid == 0) {
      res.tiles[rows - 1].store_async(d_out[cid].raw_data(),
                                      (num_block_n + cid) * BN, expert_offset);
      tma_store_commit();
    }

    tma_store_wait_read<0>();
  }
}

// ---------------------------------------------------------------------------
// Shared helpers for the marlin-class decode MoE kernels below (and their
// tests): tensor-core mma.m16n8k16 with the expert's shuffled rows as M
// (zero-padded to 16; padding rows are discarded).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_m16n8k16_bf16(f32 c[4], const u32 a[4],
                                                  const u32 b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Load the four A-fragment registers of an m16n8k16 tile from row-major smem:
// lane i addresses the 16B row segment (row = i%8 + (i/8%2)*8, k-seg = i/16).
__device__ __forceinline__ void ldmatrix_x4(u32 a[4], const bf16 *base) {
  u32 addr = (u32)__cvta_generic_to_shared(base);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

// 16B async copy to smem; src_size 0 zero-fills (invalid A rows).
__device__ __forceinline__ void cp_async_16(void *smem, const void *gmem,
                                            bool valid) {
  u32 saddr = (u32)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(saddr),
               "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}
__device__ __forceinline__ void cp_async_wait0() {
  asm volatile("cp.async.wait_group 0;");
}
// wait_group with a compile-time-constant count.
__device__ __forceinline__ void cp_async_waitn(usize n) {
  if (n == 0)
    asm volatile("cp.async.wait_group 0;");
  else if (n == 1)
    asm volatile("cp.async.wait_group 1;");
  else
    asm volatile("cp.async.wait_group 2;");
}


// ---------------------------------------------------------------------------
// Marlin-class int4 decode MoE kernels (batched decode, routed in [16, 2048]).
// The weights arrive marlin-packed ([N][G][4] fragment order -- see the note
// at dequant_experts_int4_tile). A single lop3 per bf16x2 --
// (w >> 4i & 0x000F000F) | 0x43004300 -- yields exactly the B fragments lane
// (j = lane&3) needs for the group's two mma.m16n8k16 k-tiles (col =
// lane>>2): tiles get b = {h0, h1} and {h2, h3}. The 32-wide scale group spans
// exactly one word's k range, so all 8 values share one scale. ~2x less
// dequant ALU and 4x fewer smem B-loads than the k-adjacent nibble-pair path.
// ---------------------------------------------------------------------------

// Dequant one marlin-order word into the four bf16x2 B-fragment registers of
// the scale group's two mma k16 tiles, scaled: b = {t0.k, t0.k+8, t1.k+16,
// t1.k+24} pairs. Bit-identical to int4_pair_dequant_bf16x2 per pair:
// (0x4300|q as bf16) - 136 is exact, then a single-rounding bf16 multiply.
__device__ __forceinline__ void marlin_dequant8(u32 w, bf16x2 scale2,
                                                u32 b[4]) {
  const bf16 bias = __float2bfloat16(136.0f);
  const bf16x2 bias2 = {bias, bias};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const u32 h = lop3_and_or(w >> (4 * i), 0x000F000Fu, 0x43004300u);
    bf16x2 v = *reinterpret_cast<const bf16x2 *>(&h);
    v = __hsub2(v, bias2);
    v = __hmul2(v, scale2);
    b[i] = *reinterpret_cast<const u32 *>(&v);
  }
}

// 8B async copy (cp.async.ca; .cg is 16B-only).
__device__ __forceinline__ void cp_async_8(void *smem, const void *gmem) {
  u32 saddr = (u32)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(saddr),
               "l"(gmem));
}

// Vectorized per-col scale-row load (KG*2 bytes) for the marlin decode
// kernels: one wide smem read per tile instead of a bank-conflicted 2B read
// per (group, tile) (per-tile cols sit 8 rows apart, i.e. KG*16 B -- a whole
// bank cycle for the 16B rows at KG=8, so the scalar reads go 8-way).
template <usize KG>
__device__ __forceinline__ void marlin_load_scales(bf16 *dst,
                                                   const bf16 *src) {
  if (KG % 8 == 0) {
#pragma unroll
    for (usize q = 0; q < KG / 8; q++)
      *reinterpret_cast<uint4 *>(dst + q * 8) =
          *reinterpret_cast<const uint4 *>(src + q * 8);
  } else if (KG % 4 == 0) {
#pragma unroll
    for (usize q = 0; q < KG / 4; q++)
      *reinterpret_cast<uint2 *>(dst + q * 4) =
          *reinterpret_cast<const uint2 *>(src + q * 4);
  } else {
#pragma unroll
    for (usize q = 0; q < KG; q++)
      dst[q] = src[q];
  }
}

// Fused gate_up + SiLU over the marlin layout. One block per (expert, grouped
// row, or 16-row chunk; COLS-col gate/up pair tile); K streamed in fixed-width
// chunks through a multi-stage cp.async pipeline. Half the warps own the gate
// cols and half the up cols;
// silu(gate)*up fuses through smem.
// WARPS: 4, 8, or 16; the four-warp specialization uses COLS=16, WPS=2,
// and TPW=1. Existing 8/16-warp launchers retain their 32/64-column tiles.
template <usize N_EXPERTS, usize KC = 128, usize STAGES = 3, usize MINB = 4,
          usize WARPS = 8, bool STATE_GATHER = false,
          bool ROW_SCHEDULE = false, bool CHUNK_SCHEDULE = false,
          usize COLS = 64, bool COMPACT_CHUNKS = false>
__global__ __launch_bounds__(WARPS * 32, MINB) void
matmul_experts_int4_decode_marlin_gate_silu(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const u32 *__restrict__ experts_marlin,
    const bf16 *__restrict__ experts_scale, const u32 *__restrict__ counts,
    const u32 *__restrict__ offsets, const u32 *__restrict__ row_sources,
    const u32 *__restrict__ row_experts,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(!(ROW_SCHEDULE && CHUNK_SCHEDULE),
                "row and chunk schedules are mutually exclusive");
  static_assert(!COMPACT_CHUNKS || (CHUNK_SCHEDULE && N_EXPERTS < 4096),
                "packed chunk tasks require chunk scheduling and 12-bit experts");
  constexpr bool ROUTED_SCHEDULE = ROW_SCHEDULE || CHUNK_SCHEDULE;
  // Dense tasks pack the grouped-row start, expert, and count-minus-one.
  // 0xffffffff is an unused task; its expert is outside the supported range.
  const u32 packed = COMPACT_CHUNKS ? row_experts[blockIdx.y] : 0;
  const usize scheduled_row = COMPACT_CHUNKS ? packed & 0xffffu : blockIdx.y;
  const usize expert = COMPACT_CHUNKS
                           ? (packed >> 16) & 0xfffu
                           : (ROUTED_SCHEDULE ? row_experts[scheduled_row]
                                             : scheduled_row);
  const usize pt = blockIdx.x; // COLS-col gate/up pair tile; n/COLS of them
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;

  if (expert >= N_EXPERTS)
    return;
  const usize expert_cnt = COMPACT_CHUNKS
                               ? (packed >> 28) + 1
                               : (ROW_SCHEDULE ? 1 : counts[expert]);
  if (expert_cnt == 0)
    return;
  const usize expert_row_end = COMPACT_CHUNKS
                                  ? scheduled_row + expert_cnt
                                  : (ROW_SCHEDULE ? scheduled_row + 1
                                                  : offsets[expert]);
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (expert_cnt > expert_row_end || expert_row_end > (usize)gridDim.y))
    return;
  const usize expert_row_begin = expert_row_end - expert_cnt;
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (scheduled_row < expert_row_begin || scheduled_row >= expert_row_end ||
       (scheduled_row - expert_row_begin) % 16 != 0))
    return;
  const usize cnt = CHUNK_SCHEDULE
                        ? min(expert_row_end - scheduled_row, (usize)16)
                        : expert_cnt;
  const usize row_begin =
      CHUNK_SCHEDULE ? scheduled_row : expert_row_begin;

  constexpr usize GC = KC / 32;     // scale groups per chunk
  constexpr usize WPS = WARPS / 2;  // warps per side (gate/up)
  static_assert(WARPS == 4 || WARPS == 8 || WARPS == 16,
                "WARPS must be 4, 8, or 16");
  static_assert(WARPS == 8 || KC >= 256,
                "WARPS=4 or 16 requires KC >= 256");
  static_assert(COLS == 16 || COLS == 32 || COLS == 64,
                "COLS must be 16, 32, or 64");
  static_assert((WARPS == 4) == (COLS == 16),
                "WARPS=4 and COLS=16 must be used together");
  static_assert(COLS % (WPS * 8) == 0,
                "COLS must divide evenly across n8 tiles per side");
  constexpr usize TPW = COLS / WPS / 8; // n8 tiles per warp
  static_assert(WARPS != 4 || (WPS == 2 && TPW == 1),
                "the four-warp tile requires WPS=2 and TPW=1");
  const usize kg = k >> 5;               // total scale groups (marlin dim 1)
  const usize n2 = n << 1;               // gate rows + up rows per expert
  const usize k_chunks = k / KC;

  const usize gate0 = pt * COLS;   // gate weight rows [gate0, gate0+COLS)
  const usize up0 = n + pt * COLS; // up rows follow the n gate rows

  // Smem weight tile per chunk: [2*COLS rows][GC groups][4 words] with a +4-word
  // row pad -- a warp's per-(group, tile) B reads hit addresses col*WS_ROW +
  // g*4 + (lane&3), and (lane>>2)*WS_ROW mod 32 covers 8 distinct quads
  // (conflict-free: WS_ROW % 32 in {4,12,20,28}). A/scale strides are
  // 16B-aligned and spread banks ((KC/2+4) % 32 = 4 for KC % 128 == 0).
  constexpr usize WS_ROW = GC * 4 + 4;  // u32 words per staged row
  constexpr usize ASM_STRIDE = KC + 8;  // bf16/row
  constexpr usize SSM_STRIDE = GC < 8 ? 8 : GC; // bf16/row
  static_assert(KC % 128 == 0, "KC must be a multiple of 128");
  static_assert(STAGES >= 2 && STAGES <= 4, "cp.async pipeline depth");
  static_assert(2 * COLS * WS_ROW * sizeof(u32) >=
                    16 * COLS * sizeof(f32),
                "weight stage must hold one accumulator tile");
  __shared__ u32 wsm[STAGES][2 * COLS * WS_ROW];
  __shared__ bf16 ssm[STAGES][2 * COLS * SSM_STRIDE];
  __shared__ bf16 asm_[STAGES][16 * ASM_STRIDE];
  // The gate/up f32 accumulator tiles ALIAS the weight pipeline buffers: the
  // epilogue runs after cp_async_wait0() (no in-flight staging) and the next
  // m-chunk's prologue only restages after the epilogue's closing barrier.
  f32 *const acc_g = reinterpret_cast<f32 *>(&wsm[0][0]);
  f32 *const acc_u = reinterpret_cast<f32 *>(&wsm[1][0]);

  const u32 j4 = lane & 3; // marlin word within the (group, col) unit
  const usize gr = lane >> 2;

  const u32 *exp_m = experts_marlin + expert * kg * n2 * 4;
  const bf16 *exp_s = experts_scale + expert * n2 * kg;

  for (usize m0 = 0; m0 < cnt; m0 += 16) {
    const usize mn = min(cnt - m0, (usize)16);

    f32 c[TPW][4];
#pragma unroll
    for (usize t = 0; t < TPW; t++)
#pragma unroll
      for (usize j = 0; j < 4; j++)
        c[t][j] = 0.0f;

    auto stage_chunk = [&](usize chunk) {
      const usize buf = chunk % STAGES;
      const usize g0 = chunk * GC;
      // Weights: 2*COLS rows x GC 16B units (each row's chunk window is
      // contiguous in the [N][G][4] layout).
#pragma unroll
      for (usize it = 0; it < 2 * COLS * GC / (WARPS * 32); it++) {
        const usize i = threadIdx.x + it * WARPS * 32;
        const usize r = i / GC, u = i % GC;
        const usize wrow = r < COLS ? gate0 + r : up0 + (r - COLS);
        cp_async_16(&wsm[buf][r * WS_ROW + u * 4],
                    exp_m + wrow * (kg * 4) + (g0 + u) * 4, true);
      }
      // Scales: GC groups per row (8B at GC=4, 16B at GC=8).
      if (threadIdx.x < 2 * COLS) {
        const usize r = threadIdx.x;
        const usize wrow = r < COLS ? gate0 + r : up0 + (r - COLS);
        if (GC == 4) {
          cp_async_8(&ssm[buf][r * SSM_STRIDE], exp_s + wrow * kg + g0);
        } else {
          cp_async_16(&ssm[buf][r * SSM_STRIDE], exp_s + wrow * kg + g0, true);
          if (GC == 16)
            cp_async_16(&ssm[buf][r * SSM_STRIDE + 8], exp_s + wrow * kg + g0 + 8,
                        true);
        }
      }
      // A rows for this m-chunk: 16 rows x KC/8 16B units.
#pragma unroll
      for (usize it = 0; it < 2 * KC / (WARPS * 32); it++) {
        const usize i = threadIdx.x + it * WARPS * 32;
        const usize m = i / (KC / 8), kq = i % (KC / 8);
        const usize arow = m0 + m;
        const usize routed_row = row_begin + min(arow, cnt - 1);
        const usize source_row =
            STATE_GATHER ? row_sources[routed_row] : routed_row;
        const bf16 *srcrow = state + source_row * state_stride;
        cp_async_16(&asm_[buf][m * ASM_STRIDE + kq * 8],
                    srcrow + chunk * KC + kq * 8, m < mn);
      }
    };

#pragma unroll
    for (usize s = 0; s < STAGES - 1; s++) {
      if (s < k_chunks)
        stage_chunk(s);
      cp_async_commit();
    }

    const usize col_base = (warp % WPS) * (TPW * 8); // cols per warp per side
    const usize wsm_side = (warp / WPS) * COLS;      // 0 = gate, COLS = up

    for (usize chunk = 0; chunk < k_chunks; chunk++) {
      const usize buf = chunk % STAGES;
      cp_async_waitn(STAGES - 2);
      __syncthreads();
      // Refill the slot the previous chunk just vacated (all threads passed
      // the barrier above, i.e. finished its compute).
      if (chunk + STAGES - 1 < k_chunks)
        stage_chunk(chunk + STAGES - 1);
      cp_async_commit();
    // ldmatrix lane addressing for the A fragment: 16B row segment
    // (ldm_row, ldm_koff) of the chunk's A tile.
    const usize ldm_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const usize ldm_koff = (lane >> 4) * 8;
#pragma unroll
      for (usize g = 0; g < GC; g++) {
        u32 a0[4], a1[4];
        ldmatrix_x4(a0, &asm_[buf][ldm_row * ASM_STRIDE + g * 32 + ldm_koff]);
        ldmatrix_x4(a1,
                    &asm_[buf][ldm_row * ASM_STRIDE + g * 32 + 16 + ldm_koff]);
#pragma unroll
        for (usize t = 0; t < TPW; t++) {
          const usize col16 = wsm_side + col_base + t * 8 + gr;
          const u32 w = wsm[buf][col16 * WS_ROW + g * 4 + j4];
          const bf16 sc = ssm[buf][col16 * SSM_STRIDE + g];
          const bf16x2 ss = {sc, sc};
          u32 b[4];
          marlin_dequant8(w, ss, b);
          mma_m16n8k16_bf16(c[t], a0, &b[0]);
          mma_m16n8k16_bf16(c[t], a1, &b[2]);
        }
      }
    }
    cp_async_wait0();
    // The acc tiles alias pipeline buffers: all warps must be done reading
    // the staged weights before the accumulator exchange overwrites them.
    __syncthreads();

    // Fuse: gate accs live in the first WPS warps, up in the rest.
    const usize col16 = (warp % WPS) * (TPW * 8);
#pragma unroll
    for (usize t = 0; t < TPW; t++) {
      const usize cc = col16 + t * 8 + (lane & 3) * 2;
      f32 *dst = (warp < WPS) ? acc_g : acc_u;
      dst[gr * COLS + cc] = c[t][0];
      dst[gr * COLS + cc + 1] = c[t][1];
      dst[(gr + 8) * COLS + cc] = c[t][2];
      dst[(gr + 8) * COLS + cc + 1] = c[t][3];
    }
    __syncthreads();
    // silu(gate)*up over the [16, COLS] tile; store rows < mn.
    for (usize i = threadIdx.x; i < 16 * COLS; i += WARPS * 32) {
      const usize m = i / COLS, cc = i % COLS;
      if (m < mn) {
        const f32 g = acc_g[m * COLS + cc];
        const f32 u = acc_u[m * COLS + cc];
        out[(row_begin + m0 + m) * out_stride + pt * COLS + cc] =
            (bf16)(silu_one(g) * u);
      }
    }
    __syncthreads();
  }
}

// TMA-staged sibling. Original integer weights, BF16 scales/activations,
// mma order, routing and epilogue are unchanged. Only bulk weight/scale
// movement and the corresponding swizzled shared address differ.
template <usize N_EXPERTS, usize KC = 128, usize STAGES = 3, usize MINB = 4,
          usize WARPS = 8, bool STATE_GATHER = false,
          bool ROW_SCHEDULE = false, bool CHUNK_SCHEDULE = false,
          usize COLS = 64, bool COMPACT_CHUNKS = false>
__global__ __launch_bounds__(WARPS * 32, MINB) void
matmul_experts_int4_decode_marlin_gate_silu_tma_weights(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const __grid_constant__ TmaMap<SharedMemoryTile<u32, 32, COLS,
        Swizzle::Swizzle128B, Majority::K>> weights_tma,
    const __grid_constant__ TmaMap<SharedMemoryTile<bf16, KC / 32, COLS,
        Swizzle::None, Majority::K>> scales_tma,
    const u32 *__restrict__ counts,
    const u32 *__restrict__ offsets, const u32 *__restrict__ row_sources,
    const u32 *__restrict__ row_experts,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(!(ROW_SCHEDULE && CHUNK_SCHEDULE),
                "row and chunk schedules are mutually exclusive");
  static_assert(!COMPACT_CHUNKS || (CHUNK_SCHEDULE && N_EXPERTS < 4096),
                "packed chunk tasks require chunk scheduling and 12-bit experts");
  constexpr bool ROUTED_SCHEDULE = ROW_SCHEDULE || CHUNK_SCHEDULE;
  // Dense tasks pack the grouped-row start, expert, and count-minus-one.
  // 0xffffffff is an unused task; its expert is outside the supported range.
  const u32 packed = COMPACT_CHUNKS ? row_experts[blockIdx.y] : 0;
  const usize scheduled_row = COMPACT_CHUNKS ? packed & 0xffffu : blockIdx.y;
  const usize expert = COMPACT_CHUNKS
                           ? (packed >> 16) & 0xfffu
                           : (ROUTED_SCHEDULE ? row_experts[scheduled_row]
                                             : scheduled_row);
  const usize pt = blockIdx.x; // COLS-col gate/up pair tile; n/COLS of them
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;

  if (expert >= N_EXPERTS)
    return;
  const usize expert_cnt = COMPACT_CHUNKS
                               ? (packed >> 28) + 1
                               : (ROW_SCHEDULE ? 1 : counts[expert]);
  if (expert_cnt == 0)
    return;
  const usize expert_row_end = COMPACT_CHUNKS
                                  ? scheduled_row + expert_cnt
                                  : (ROW_SCHEDULE ? scheduled_row + 1
                                                  : offsets[expert]);
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (expert_cnt > expert_row_end || expert_row_end > (usize)gridDim.y))
    return;
  const usize expert_row_begin = expert_row_end - expert_cnt;
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (scheduled_row < expert_row_begin || scheduled_row >= expert_row_end ||
       (scheduled_row - expert_row_begin) % 16 != 0))
    return;
  const usize cnt = CHUNK_SCHEDULE
                        ? min(expert_row_end - scheduled_row, (usize)16)
                        : expert_cnt;
  const usize row_begin =
      CHUNK_SCHEDULE ? scheduled_row : expert_row_begin;

  constexpr usize GC = KC / 32;     // scale groups per chunk
  constexpr usize WPS = WARPS / 2;  // warps per side (gate/up)
  static_assert(WARPS == 4 || WARPS == 8 || WARPS == 16,
                "WARPS must be 4, 8, or 16");
  static_assert(WARPS == 8 || KC >= 256,
                "WARPS=4 or 16 requires KC >= 256");
  static_assert(COLS == 16 || COLS == 32 || COLS == 64,
                "COLS must be 16, 32, or 64");
  static_assert((WARPS == 4) == (COLS == 16),
                "WARPS=4 and COLS=16 must be used together");
  static_assert(COLS % (WPS * 8) == 0,
                "COLS must divide evenly across n8 tiles per side");
  constexpr usize TPW = COLS / WPS / 8; // n8 tiles per warp
  static_assert(WARPS != 4 || (WPS == 2 && TPW == 1),
                "the four-warp tile requires WPS=2 and TPW=1");
  const usize n2 = n << 1;               // gate rows + up rows per expert
  const usize k_chunks = k / KC;

  const usize gate0 = pt * COLS;   // gate weight rows [gate0, gate0+COLS)
  const usize up0 = n + pt * COLS; // up rows follow the n gate rows

  // Each 128-byte K sector has independently swizzled gate/up weight tiles.
  // No row pad is needed; A/scale strides remain 16-byte aligned.
  static_assert(KC == 256 || KC == 512, "TMA sibling uses 128-byte weight sectors");
  constexpr usize WS_ROW = GC * 4;
  constexpr usize ASM_STRIDE = KC + 8;  // bf16/row
  constexpr usize SSM_STRIDE = GC < 8 ? 8 : GC; // bf16/row
  static_assert(KC % 128 == 0, "KC must be a multiple of 128");
  static_assert(STAGES >= 2 && STAGES <= 4, "cp.async pipeline depth");
  static_assert(2 * COLS * WS_ROW * sizeof(u32) >=
                    16 * COLS * sizeof(f32),
                "weight stage must hold one accumulator tile");
  __shared__ __align__(1024) u32 wsm[STAGES][2 * COLS * WS_ROW];
  __shared__ __align__(128) bf16 ssm[STAGES][2 * COLS * SSM_STRIDE];
  __shared__ Barrier tma_ready[STAGES];
  __shared__ bf16 asm_[STAGES][16 * ASM_STRIDE];
  // The gate/up f32 accumulator tiles ALIAS the weight pipeline buffers: the
  // epilogue runs after cp_async_wait0() (no in-flight staging) and the next
  // m-chunk's prologue only restages after the epilogue's closing barrier.
  f32 *const acc_g = reinterpret_cast<f32 *>(&wsm[0][0]);
  f32 *const acc_u = reinterpret_cast<f32 *>(&wsm[1][0]);

  const u32 j4 = lane & 3; // marlin word within the (group, col) unit
  const usize gr = lane >> 2;

  if (threadIdx.x == 0) {
    prefetch_tma_descriptor(weights_tma.raw());
    prefetch_tma_descriptor(scales_tma.raw());
  }

  for (usize m0 = 0; m0 < cnt; m0 += 16) {
    const usize mn = min(cnt - m0, (usize)16);
    if (threadIdx.x == 0) {
#pragma unroll
      for (usize s = 0; s < STAGES; s++) tma_ready[s].init(1);
      barrier_init_fence();
    }
    __syncthreads();
    async_proxy_fence_shared();

    f32 c[TPW][4];
#pragma unroll
    for (usize t = 0; t < TPW; t++)
#pragma unroll
      for (usize j = 0; j < 4; j++)
        c[t][j] = 0.0f;

    auto stage_chunk = [&](usize chunk) {
      const usize buf = chunk % STAGES;
      const usize g0 = chunk * GC;
      // Bulk transactions replace per-thread weight/scale cp.async.
      // The expected byte count covers both gate/up tiles and both scale tiles.
      if (threadIdx.x == 0) {
        tma_ready[buf].arrive_expect_tx_relaxed(
            2 * COLS * GC * (4 * sizeof(u32) + sizeof(bf16)));
#pragma unroll
        for (usize sector = 0; sector < KC / 256; sector++) {
          // Each sector remains a legal 128-byte TMA inner box. Shared layout
          // is [K-sector][gate/up][COLS][32 words], each independently swizzled.
          weights_tma.load_async(&wsm[buf][sector * 2 * COLS * 32], tma_ready[buf],
              chunk * (KC / 8) + sector * 32, expert * n2 + gate0);
          weights_tma.load_async(&wsm[buf][sector * 2 * COLS * 32 + COLS * 32], tma_ready[buf],
              chunk * (KC / 8) + sector * 32, expert * n2 + up0);
        }
        scales_tma.load_async(&ssm[buf][0], tma_ready[buf],
            g0, expert * n2 + gate0);
        scales_tma.load_async(&ssm[buf][COLS * SSM_STRIDE], tma_ready[buf],
            g0, expert * n2 + up0);
      }
      // A rows for this m-chunk: 16 rows x KC/8 16B units.
#pragma unroll
      for (usize it = 0; it < 2 * KC / (WARPS * 32); it++) {
        const usize i = threadIdx.x + it * WARPS * 32;
        const usize m = i / (KC / 8), kq = i % (KC / 8);
        const usize arow = m0 + m;
        const usize routed_row = row_begin + min(arow, cnt - 1);
        const usize source_row =
            STATE_GATHER ? row_sources[routed_row] : routed_row;
        const bf16 *srcrow = state + source_row * state_stride;
        cp_async_16(&asm_[buf][m * ASM_STRIDE + kq * 8],
                    srcrow + chunk * KC + kq * 8, m < mn);
      }
    };

#pragma unroll
    for (usize s = 0; s < STAGES - 1; s++) {
      if (s < k_chunks)
        stage_chunk(s);
      cp_async_commit();
    }

    const usize col_base = (warp % WPS) * (TPW * 8); // cols per warp per side
    const usize wsm_side = (warp / WPS) * COLS;      // 0 = gate, COLS = up

    for (usize chunk = 0; chunk < k_chunks; chunk++) {
      const usize buf = chunk % STAGES;
      cp_async_waitn(STAGES - 2);
      tma_ready[buf].wait_parity((chunk / STAGES) & 1);
      __syncthreads();
      // Refill the slot the previous chunk just vacated (all threads passed
      // the barrier above, i.e. finished its compute).
      if (chunk + STAGES - 1 < k_chunks)
        stage_chunk(chunk + STAGES - 1);
      cp_async_commit();
      // ldmatrix lane addressing for the A fragment: 16B row segment
      // (ldm_row, ldm_koff) of the chunk's A tile.
      const usize ldm_row = (lane & 7) + ((lane >> 3) & 1) * 8;
      const usize ldm_koff = (lane >> 4) * 8;
#pragma unroll
      for (usize g = 0; g < GC; g++) {
        u32 a0[4], a1[4];
        ldmatrix_x4(a0, &asm_[buf][ldm_row * ASM_STRIDE + g * 32 + ldm_koff]);
        ldmatrix_x4(a1,
                    &asm_[buf][ldm_row * ASM_STRIDE + g * 32 + 16 + ldm_koff]);
#pragma unroll
        for (usize t = 0; t < TPW; t++) {
          const usize col16 = wsm_side + col_base + t * 8 + gr;
          const usize swizzled_group = (g & 7) ^ (col16 & 7);
          const u32 w = wsm[buf][(g / 8) * 2 * COLS * 32 + col16 * 32 + swizzled_group * 4 + j4];
          const bf16 sc = ssm[buf][col16 * SSM_STRIDE + g];
          const bf16x2 ss = {sc, sc};
          u32 b[4];
          marlin_dequant8(w, ss, b);
          mma_m16n8k16_bf16(c[t], a0, &b[0]);
          mma_m16n8k16_bf16(c[t], a1, &b[2]);
        }
      }
    }
    cp_async_wait0();
    // The acc tiles alias pipeline buffers: all warps must be done reading
    // the staged weights before the accumulator exchange overwrites them.
    __syncthreads();

    // Fuse: gate accs live in the first WPS warps, up in the rest.
    const usize col16 = (warp % WPS) * (TPW * 8);
#pragma unroll
    for (usize t = 0; t < TPW; t++) {
      const usize cc = col16 + t * 8 + (lane & 3) * 2;
      f32 *dst = (warp < WPS) ? acc_g : acc_u;
      dst[gr * COLS + cc] = c[t][0];
      dst[gr * COLS + cc + 1] = c[t][1];
      dst[(gr + 8) * COLS + cc] = c[t][2];
      dst[(gr + 8) * COLS + cc + 1] = c[t][3];
    }
    __syncthreads();
    // silu(gate)*up over the [16, COLS] tile; store rows < mn.
    for (usize i = threadIdx.x; i < 16 * COLS; i += WARPS * 32) {
      const usize m = i / COLS, cc = i % COLS;
      if (m < mn) {
        const f32 g = acc_g[m * COLS + cc];
        const f32 u = acc_u[m * COLS + cc];
        out[(row_begin + m0 + m) * out_stride + pt * COLS + cc] =
            (bf16)(silu_one(g) * u);
      }
    }
    __syncthreads();
  }
}

// Down-projection over the marlin layout: one block per (expert, grouped row,
// or 16-row chunk; NTILE-col tile). The weight tile streams in through SPLIT
// column-half cp.async commit groups (SPLIT=1: whole-tile burst; the first
// m-chunk's compute
// starts once NTILE/SPLIT cols have landed), then lop3-dequant mma over the
// KG scale groups (compile-time: strides strength-reduce and the g-loop
// fully unrolls, so each tile's scale row is ONE vectorized preload).
template <usize N_EXPERTS, usize KG, usize NTILE = 256, usize MINB = 3,
          usize SPLIT = 1, bool ROW_SCHEDULE = false,
          bool CHUNK_SCHEDULE = false, bool COMPACT_CHUNKS = false>
__global__ __launch_bounds__(256, MINB) void matmul_experts_int4_decode_marlin_down(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const u32 *__restrict__ experts_marlin,
    const bf16 *__restrict__ experts_scale, const u32 *__restrict__ counts,
    const u32 *__restrict__ offsets, const u32 *__restrict__ row_experts,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(NTILE == 128 || NTILE == 256, "cols per block");
  static_assert(SPLIT == 1 || SPLIT == 2, "staged column halves");
  static_assert(KG >= 1 && KG <= 16, "k = 32*KG <= 512");
  static_assert(!(ROW_SCHEDULE && CHUNK_SCHEDULE),
                "row and chunk schedules are mutually exclusive");
  constexpr usize K = KG * 32;
  constexpr usize TPW = NTILE / 64; // n8 tiles per warp (4 or 2)
  constexpr usize TPH = TPW / SPLIT;
  static_assert(!COMPACT_CHUNKS || (CHUNK_SCHEDULE && N_EXPERTS < 4096),
                "packed chunk tasks require chunk scheduling and 12-bit experts");
  constexpr bool ROUTED_SCHEDULE = ROW_SCHEDULE || CHUNK_SCHEDULE;
  // Dense tasks pack the grouped-row start, expert, and count-minus-one.
  // 0xffffffff is an unused task; its expert is outside the supported range.
  const u32 packed = COMPACT_CHUNKS ? row_experts[blockIdx.y] : 0;
  const usize scheduled_row = COMPACT_CHUNKS ? packed & 0xffffu : blockIdx.y;
  const usize expert = COMPACT_CHUNKS
                           ? (packed >> 16) & 0xfffu
                           : (ROUTED_SCHEDULE ? row_experts[scheduled_row]
                                             : scheduled_row);
  const usize n0 = blockIdx.x * NTILE;
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;

  if (expert >= N_EXPERTS)
    return;
  const usize expert_cnt = COMPACT_CHUNKS
                               ? (packed >> 28) + 1
                               : (ROW_SCHEDULE ? 1 : counts[expert]);
  if (expert_cnt == 0)
    return;
  const usize expert_row_end = COMPACT_CHUNKS
                                  ? scheduled_row + expert_cnt
                                  : (ROW_SCHEDULE ? scheduled_row + 1
                                                  : offsets[expert]);
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (expert_cnt > expert_row_end || expert_row_end > (usize)gridDim.y))
    return;
  const usize expert_row_begin = expert_row_end - expert_cnt;
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (scheduled_row < expert_row_begin || scheduled_row >= expert_row_end ||
       (scheduled_row - expert_row_begin) % 16 != 0))
    return;
  const usize cnt = CHUNK_SCHEDULE
                        ? min(expert_row_end - scheduled_row, (usize)16)
                        : expert_cnt;
  const usize row_begin =
      CHUNK_SCHEDULE ? scheduled_row : expert_row_begin;

  const u32 j4 = lane & 3;
  const usize gr = lane >> 2;

  constexpr usize A_STRIDE = K + 8; // bf16/row (16B-aligned, spreads banks)
  __shared__ bf16 ssm[NTILE * KG];
  // [NTILE rows][KG groups][4 words] with a +4-word row pad: a warp's per-(g,
  // tile) B reads hit col*WS_ROW + g*4 + (lane&3), and (lane>>2)*WS_ROW mod
  // 32 covers 8 distinct quads for KG*4+4 in {12,20,36,68} (conflict-free).
  constexpr usize WS_ROW = KG * 4 + 4;
  extern __shared__ u32 wsm[]; // NTILE * WS_ROW words, then the A tile
  bf16 *const a_sm = reinterpret_cast<bf16 *>(&wsm[NTILE * WS_ROW]);

  const u32 *exp_m = experts_marlin + expert * KG * n * 4;
  const bf16 *exp_s = experts_scale + expert * n * KG;

  // Stage the block's weight tile in SPLIT column halves (one commit group
  // each): each row's KG*4 words are contiguous in the [N][G][4] layout
  // (KG 16B units per row); scales are KG bf16 per col in 16B pieces.
#pragma unroll
  for (usize h = 0; h < SPLIT; h++) {
    const usize r0 = h * (NTILE / SPLIT);
    for (usize u = threadIdx.x; u < KG * (NTILE / SPLIT); u += 256) {
      const usize r = r0 + u / KG, g = u % KG;
      cp_async_16(&wsm[r * WS_ROW + g * 4], exp_m + (n0 + r) * (KG * 4) + g * 4,
                  true);
    }
    for (usize u = threadIdx.x; u < (NTILE / SPLIT) * (KG / 8); u += 256) {
      const usize cc = r0 + u / (KG / 8), q8 = u % (KG / 8);
      cp_async_16(&ssm[cc * KG + q8 * 8], exp_s + (n0 + cc) * KG + q8 * 8,
                  true);
    }
    cp_async_commit();
  }

  f32 c[TPW][4];

  const usize ldm_row = (lane & 7) + ((lane >> 3) & 1) * 8;
  const usize ldm_koff = (lane >> 4) * 8;

  for (usize m0 = 0; m0 < cnt; m0 += 16) {
    const usize mn = min(cnt - m0, (usize)16);

#pragma unroll
    for (usize t = 0; t < TPW; t++)
#pragma unroll
      for (usize j = 0; j < 4; j++)
        c[t][j] = 0.0f;

    // Stage this m-chunk's A rows (16 x k bf16) in smem (plain loads; the
    // activations are L2-hot and overlap the weight cp.asyncs on chunk 0).
    for (usize i = threadIdx.x; i < 16 * (K / 8); i += 256) {
      const usize m = i / (K / 8), kq = i % (K / 8); // uint4 granularity
      const usize arow = m0 + m;
      const bf16 *srcrow =
          state + (row_begin + min(arow, cnt - 1)) * state_stride;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (m < mn)
        v = *reinterpret_cast<const uint4 *>(srcrow + kq * 8);
      *reinterpret_cast<uint4 *>(&a_sm[m * A_STRIDE + kq * 8]) = v;
    }

    // Half h of the tile covers strided warp tiles t in [h*TPH, (h+1)*TPH).
    // Chunk 0 waits each half's commit group in turn (weights land once per
    // block); later chunks have all weights resident and only need the A
    // rows published.
    if (m0 > 0)
      __syncthreads();
#pragma unroll
    for (usize h = 0; h < SPLIT; h++) {
      if (m0 == 0) {
        cp_async_waitn(SPLIT - 1 - h);
        __syncthreads();
      }
      // One vectorized scale-row preload per tile, then the g-loop reads no
      // scale smem.
      bf16 scv[TPH][KG];
#pragma unroll
      for (usize tt = 0; tt < TPH; tt++) {
        const usize col = ((h * TPH + tt) * 8 + warp) * 8 + gr;
        marlin_load_scales<KG>(scv[tt], &ssm[col * KG]);
      }
#pragma unroll
      for (usize g = 0; g < KG; g++) {
        u32 a0[4], a1[4];
        ldmatrix_x4(a0, &a_sm[ldm_row * A_STRIDE + g * 32 + ldm_koff]);
        ldmatrix_x4(a1, &a_sm[ldm_row * A_STRIDE + g * 32 + 16 + ldm_koff]);
#pragma unroll
        for (usize tt = 0; tt < TPH; tt++) {
          const usize t = h * TPH + tt;
          const usize col = (t * 8 + warp) * 8 + gr;
          const u32 w = wsm[col * WS_ROW + g * 4 + j4];
          const bf16x2 ss = {scv[tt][g], scv[tt][g]};
          u32 b[4];
          marlin_dequant8(w, ss, b);
          mma_m16n8k16_bf16(c[t], a0, &b[0]);
          mma_m16n8k16_bf16(c[t], a1, &b[2]);
        }
      }
    }

    // Store: lane holds C rows (gr, gr+8), col pairs 2*(l%4)+{0,1}.
#pragma unroll
    for (usize t = 0; t < TPW; t++) {
      const usize col = n0 + (t * 8 + warp) * 8 + (lane & 3) * 2;
      if (gr < mn) {
        bf16 *orow = out + (row_begin + m0 + gr) * out_stride + col;
        bf16x2 v = {(bf16)c[t][0], (bf16)c[t][1]};
        *reinterpret_cast<bf16x2 *>(orow) = v;
      }
      if (gr + 8 < mn) {
        bf16 *orow = out + (row_begin + m0 + gr + 8) * out_stride + col;
        bf16x2 v = {(bf16)c[t][2], (bf16)c[t][3]};
        *reinterpret_cast<bf16x2 *>(orow) = v;
      }
    }
    __syncthreads(); // a_sm reuse next m-chunk
  }
}


// Exact-arithmetic TMA sibling: unchanged compact tasks and MMA tree.
template <usize N_EXPERTS, usize KG, usize NTILE = 256, usize MINB = 3,
          usize SPLIT = 1, bool ROW_SCHEDULE = false,
          bool CHUNK_SCHEDULE = false, bool COMPACT_CHUNKS = false>
__global__ __launch_bounds__(256, MINB) void matmul_experts_int4_decode_marlin_down_tma_weights(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const __grid_constant__ TmaMap<SharedMemoryTile<u32, KG * 4, NTILE,
        Swizzle::Swizzle128B, Majority::K>> weights_tma,
    const __grid_constant__ TmaMap<SharedMemoryTile<bf16, KG, NTILE,
        Swizzle::None, Majority::K>> scales_tma,
    const u32 *__restrict__ counts,
    const u32 *__restrict__ offsets, const u32 *__restrict__ row_experts,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(NTILE == 128 || NTILE == 256, "cols per block");
  static_assert(SPLIT == 1 || SPLIT == 2, "staged column halves");
  static_assert(KG == 8 && SPLIT == 1 && COMPACT_CHUNKS, "TMA down is compact K256 only");
  static_assert(!(ROW_SCHEDULE && CHUNK_SCHEDULE),
                "row and chunk schedules are mutually exclusive");
  constexpr usize K = KG * 32;
  constexpr usize TPW = NTILE / 64; // n8 tiles per warp (4 or 2)
  constexpr usize TPH = TPW / SPLIT;
  static_assert(!COMPACT_CHUNKS || (CHUNK_SCHEDULE && N_EXPERTS < 4096),
                "packed chunk tasks require chunk scheduling and 12-bit experts");
  constexpr bool ROUTED_SCHEDULE = ROW_SCHEDULE || CHUNK_SCHEDULE;
  // Dense tasks pack the grouped-row start, expert, and count-minus-one.
  // 0xffffffff is an unused task; its expert is outside the supported range.
  const u32 packed = COMPACT_CHUNKS ? row_experts[blockIdx.y] : 0;
  const usize scheduled_row = COMPACT_CHUNKS ? packed & 0xffffu : blockIdx.y;
  const usize expert = COMPACT_CHUNKS
                           ? (packed >> 16) & 0xfffu
                           : (ROUTED_SCHEDULE ? row_experts[scheduled_row]
                                             : scheduled_row);
  const usize n0 = blockIdx.x * NTILE;
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;

  if (expert >= N_EXPERTS)
    return;
  const usize expert_cnt = COMPACT_CHUNKS
                               ? (packed >> 28) + 1
                               : (ROW_SCHEDULE ? 1 : counts[expert]);
  if (expert_cnt == 0)
    return;
  const usize expert_row_end = COMPACT_CHUNKS
                                  ? scheduled_row + expert_cnt
                                  : (ROW_SCHEDULE ? scheduled_row + 1
                                                  : offsets[expert]);
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (expert_cnt > expert_row_end || expert_row_end > (usize)gridDim.y))
    return;
  const usize expert_row_begin = expert_row_end - expert_cnt;
  if (CHUNK_SCHEDULE && !COMPACT_CHUNKS &&
      (scheduled_row < expert_row_begin || scheduled_row >= expert_row_end ||
       (scheduled_row - expert_row_begin) % 16 != 0))
    return;
  const usize cnt = CHUNK_SCHEDULE
                        ? min(expert_row_end - scheduled_row, (usize)16)
                        : expert_cnt;
  const usize row_begin =
      CHUNK_SCHEDULE ? scheduled_row : expert_row_begin;

  const u32 j4 = lane & 3;
  const usize gr = lane >> 2;

  constexpr usize A_STRIDE = K + 8; // bf16/row (16B-aligned, spreads banks)
  __shared__ __align__(128) bf16 ssm[NTILE * KG];
  __shared__ Barrier weights_ready;
  // The 128-byte TMA swizzle replaces the ordinary four-word row pad.
  constexpr usize WS_ROW = KG * 4;
  extern __shared__ __align__(1024) u32 wsm[]; // NTILE * WS_ROW words, then the A tile
  bf16 *const a_sm = reinterpret_cast<bf16 *>(&wsm[NTILE * WS_ROW]);

  // The two bulk transfers carry the original packed integers and BF16
  // scales. No dequantization, reduction, activation, routing or output changes.
  if (threadIdx.x == 0) {
    prefetch_tma_descriptor(weights_tma.raw());
    prefetch_tma_descriptor(scales_tma.raw());
    weights_ready.init(1);
    barrier_init_fence();
  }
  __syncthreads();
  async_proxy_fence_shared();
  if (threadIdx.x == 0) {
    weights_ready.arrive_expect_tx_relaxed(NTILE * KG * (4 * sizeof(u32) + sizeof(bf16)));
    weights_tma.load_async(wsm, weights_ready, 0, expert * n + n0);
    scales_tma.load_async(ssm, weights_ready, 0, expert * n + n0);
  }

  f32 c[TPW][4];

  const usize ldm_row = (lane & 7) + ((lane >> 3) & 1) * 8;
  const usize ldm_koff = (lane >> 4) * 8;

  for (usize m0 = 0; m0 < cnt; m0 += 16) {
    const usize mn = min(cnt - m0, (usize)16);

#pragma unroll
    for (usize t = 0; t < TPW; t++)
#pragma unroll
      for (usize j = 0; j < 4; j++)
        c[t][j] = 0.0f;

    // Stage this m-chunk's A rows (16 x k bf16) in smem (plain loads; the
    // activations are L2-hot and overlap the weight TMA transfers on chunk 0).
    for (usize i = threadIdx.x; i < 16 * (K / 8); i += 256) {
      const usize m = i / (K / 8), kq = i % (K / 8); // uint4 granularity
      const usize arow = m0 + m;
      const bf16 *srcrow =
          state + (row_begin + min(arow, cnt - 1)) * state_stride;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (m < mn)
        v = *reinterpret_cast<const uint4 *>(srcrow + kq * 8);
      *reinterpret_cast<uint4 *>(&a_sm[m * A_STRIDE + kq * 8]) = v;
    }

    // Chunk 0 waits for both bulk weight/scale transfers. Later chunks keep
    // those tiles resident and only need the new A rows published.
    if (m0 > 0)
      __syncthreads();
#pragma unroll
    for (usize h = 0; h < SPLIT; h++) {
      if (m0 == 0) {
        weights_ready.wait_parity(0);
        __syncthreads();
      }
      // One vectorized scale-row preload per tile, then the g-loop reads no
      // scale smem.
      bf16 scv[TPH][KG];
#pragma unroll
      for (usize tt = 0; tt < TPH; tt++) {
        const usize col = ((h * TPH + tt) * 8 + warp) * 8 + gr;
        marlin_load_scales<KG>(scv[tt], &ssm[col * KG]);
      }
#pragma unroll
      for (usize g = 0; g < KG; g++) {
        u32 a0[4], a1[4];
        ldmatrix_x4(a0, &a_sm[ldm_row * A_STRIDE + g * 32 + ldm_koff]);
        ldmatrix_x4(a1, &a_sm[ldm_row * A_STRIDE + g * 32 + 16 + ldm_koff]);
#pragma unroll
        for (usize tt = 0; tt < TPH; tt++) {
          const usize t = h * TPH + tt;
          const usize col = (t * 8 + warp) * 8 + gr;
          const usize swizzled_group = g ^ (col & 7);
          const u32 w = wsm[col * WS_ROW + swizzled_group * 4 + j4];
          const bf16x2 ss = {scv[tt][g], scv[tt][g]};
          u32 b[4];
          marlin_dequant8(w, ss, b);
          mma_m16n8k16_bf16(c[t], a0, &b[0]);
          mma_m16n8k16_bf16(c[t], a1, &b[2]);
        }
      }
    }

    // Store: lane holds C rows (gr, gr+8), col pairs 2*(l%4)+{0,1}.
#pragma unroll
    for (usize t = 0; t < TPW; t++) {
      const usize col = n0 + (t * 8 + warp) * 8 + (lane & 3) * 2;
      if (gr < mn) {
        bf16 *orow = out + (row_begin + m0 + gr) * out_stride + col;
        bf16x2 v = {(bf16)c[t][0], (bf16)c[t][1]};
        *reinterpret_cast<bf16x2 *>(orow) = v;
      }
      if (gr + 8 < mn) {
        bf16 *orow = out + (row_begin + m0 + gr + 8) * out_stride + col;
        bf16x2 v = {(bf16)c[t][2], (bf16)c[t][3]};
        *reinterpret_cast<bf16x2 *>(orow) = v;
      }
    }
    __syncthreads(); // a_sm reuse next m-chunk
  }
}


// int4x8 -> 8 f32 via the bf16 magic-number trick: placing a nibble into the
// low mantissa bits of bf16 128.0 (0x4300) yields 128+q exactly; subtracting
// 136 gives q-8 with no integer->float conversion. Products with the per-group
// scale are rounded to bf16 here -- matching the WGMMA int4 prefill kernel's
// dequant semantics exactly (it materializes bf16 weights before the MMA).
__device__ __forceinline__ void int4x8_dequant_f32(u32 word, f32 scale_bf16f,
                                                   f32 out[8]) {
  const bf16 s = (bf16)scale_bf16f;
  const bf16x2 ss = {s, s};
#pragma unroll
  for (usize h = 0; h < 4; h++) {
    // nibbles (h, h+4) land at bf16x2 halves
    const u32 t = ((word >> (4 * h)) & 0x000F000Fu) | 0x43004300u;
    bf16x2 q2 = *reinterpret_cast<const bf16x2 *>(&t);
    const bf16x2 bias = {(bf16)136.0f, (bf16)136.0f};
    q2 = __hsub2(q2, bias);
    q2 = __hmul2(q2, ss);
    const f32x2 qf = __bfloat1622float2(q2);
    out[h] = qf.x;
    out[h + 4] = qf.y;
  }
}

// Four-column bs=1 direct decode gate_up kernel. One CTA owns
// four adjacent gate/up row pairs and stages the routed state once in padded
// shared memory for reuse by all columns and both gate/up warp halves. Padding
// each 32-value group to 34 bf16 values makes the per-lane u32 reads
// conflict-free (group stride = 17 words). Weight and scale traffic remains
// one complete gate/up row per output column.
template <usize N_EXPERTS, usize STATE_GATHER = 1>
__global__ __launch_bounds__(256, 4) void
matmul_experts_int4_decode_direct_silu_c4(
    bf16 *__restrict__ out, const bf16 *__restrict__ state,
    const u32 *__restrict__ experts_packed,
    const bf16 *__restrict__ experts_scale, const u32 *__restrict__ row_experts,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride, const __grid_constant__ usize m,
    const __grid_constant__ usize n, const __grid_constant__ usize k) {
  constexpr usize COLS_PER_BLOCK = 4;

  const usize row = blockIdx.y;
  const usize col0 = blockIdx.x * COLS_PER_BLOCK;
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;

  if (row >= m || col0 >= n)
    return;

  const usize expert = row_experts[row];
  if (expert >= N_EXPERTS)
    return;

  const usize k_packed = k >> 3;
  const usize k_scale = k >> 5;
  const usize full_n = n << 1;
  const bf16 *__restrict__ state_global =
      state + (row / STATE_GATHER) * state_stride;

  // Four consecutive state vectors make one 32-value quantization group.
  // Global reads are contiguous/coalesced. Shared stores add one u32 of pad
  // per group so a warp subsequently reading one group per lane has no bank
  // conflicts at a fixed element index.
  extern __shared__ __align__(16) u32 state_shared[];
  const usize state_vecs = k >> 3;
  for (usize vec = threadIdx.x; vec < state_vecs; vec += blockDim.x) {
    const uint4 xv =
        *reinterpret_cast<const uint4 *>(state_global + (vec << 3));
    u32 *dst = state_shared + (vec >> 2) * 17 + (vec & 3) * 4;
    dst[0] = xv.x;
    dst[1] = xv.y;
    dst[2] = xv.z;
    dst[3] = xv.w;
  }
  __syncthreads();

  const bool is_up = warp >= 4;
  const usize kw = warp & 3;
  const usize words_per = k_packed >> 2;
  const usize groups_per = words_per >> 2;
  const usize group_base = (kw * words_per) >> 2;

  // Two accumulation chains per output column expose eight independent FMA
  // chains while preserving each direct-kernel dot-product order.
  f32 acc[COLS_PER_BLOCK];
  f32 acc2[COLS_PER_BLOCK];
#pragma unroll
  for (usize ci = 0; ci < COLS_PER_BLOCK; ci++) {
    acc[ci] = 0.0f;
    acc2[ci] = 0.0f;
  }

  for (usize grp = lane; grp < groups_per; grp += 32) {
    const u32 *sg = state_shared + (group_base + grp) * 17;
    const u32 xs[16] = {sg[0],  sg[1],  sg[2],  sg[3],  sg[4],  sg[5],
                        sg[6],  sg[7],  sg[8],  sg[9],  sg[10], sg[11],
                        sg[12], sg[13], sg[14], sg[15]};
#pragma unroll
    for (usize ci = 0; ci < COLS_PER_BLOCK; ci++) {
      const usize col = col0 + ci;
      if (col < n) {
        const usize w_col = is_up ? (n + col) : col;
        const usize packed_base =
            (expert * full_n + w_col) * k_packed + kw * words_per;
        const usize scale_base =
            (expert * full_n + w_col) * k_scale + group_base;
        const uint4 wv = *reinterpret_cast<const uint4 *>(
            experts_packed + packed_base + grp * 4);
        const u32 words[4] = {wv.x, wv.y, wv.z, wv.w};
        const f32 scale = (f32)experts_scale[scale_base + grp];
#pragma unroll
        for (usize j = 0; j < 4; j++) {
          f32 dq[8];
          int4x8_dequant_f32(words[j], scale, dq);
#pragma unroll
          for (usize i = 0; i < 8; i++) {
            const usize e =
                2 * j + (i < 4 ? 8 * i : 8 * (i - 4) + 1);
            const f32 x = (f32)__ushort_as_bfloat16(
                (u16)(xs[e >> 1] >> ((e & 1) * 16)));
            if (i < 4)
              acc[ci] += x * dq[i];
            else
              acc2[ci] += x * dq[i];
          }
        }
      }
    }
  }

  __shared__ f32 partials[8][COLS_PER_BLOCK];
#pragma unroll
  for (usize ci = 0; ci < COLS_PER_BLOCK; ci++) {
    acc[ci] = warp_reduce_sum(acc[ci] + acc2[ci]);
    if (lane == 0)
      partials[warp][ci] = acc[ci];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
#pragma unroll
    for (usize ci = 0; ci < COLS_PER_BLOCK; ci++) {
      const usize col = col0 + ci;
      if (col < n) {
        const bf16 gate =
            (bf16)(partials[0][ci] + partials[1][ci] +
                   partials[2][ci] + partials[3][ci]);
        const bf16 up =
            (bf16)(partials[4][ci] + partials[5][ci] +
                   partials[6][ci] + partials[7][ci]);
        const bf16 act = (bf16)silu_one((f32)gate);
        out[row * out_stride + col] = (bf16)((f32)act * (f32)up);
      }
    }
  }
}


// Fused decode down GEMV + weighted top-k unshuffle-add. One block per
// (batch token, col-tile) with TOP_K warps: warp `w` computes the full
// N_TILE-col tile for top `w` in parallel (the previous version ran the 8 tops
// serially per col -- a latency-bound chain, ~31us per layer at bs=1 ->
// ~5us), then the block combines the per-top partials with their routing
// weights (same per-top bf16 rounding sequence as before) and adds into
// `hidden_state`.
//
// The shuffle is elided upstream: state rows and the router's raw
// expert_selection are both in routed order.
template <usize N_EXPERTS, usize TOP_K>
__global__ __launch_bounds__(256, 6) void
matmul_experts_int4_decode_direct_add_topk(
    bf16 *__restrict__ hidden_state, const bf16 *__restrict__ state,
    const u32 *__restrict__ experts_packed,
    const bf16 *__restrict__ experts_scale,
    const u32 *__restrict__ expert_selection,
    const f32 *__restrict__ expert_scale,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize state_stride,
    const __grid_constant__ usize batch_size, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  static_assert(TOP_K == 8, "one top per warp in an eight-warp block");
  constexpr usize N_TILE = 4;

  const usize batch = blockIdx.y;
  const usize n0 = blockIdx.x * N_TILE;
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5; // warp == top

  if (batch >= batch_size)
    return;

  const usize k_packed = k >> 3;
  const usize k_scale = k >> 5;
  // k_packed must be a multiple of 32 for the per-lane single-word loop
  // (stride-32 fallback below covers smaller k).
  const usize routed = batch * TOP_K + warp;
  const usize expert = expert_selection[routed];
  const bool valid = expert < N_EXPERTS;
  const bf16 *__restrict__ srow = state + routed * state_stride;

  __shared__ f32 partials[TOP_K][N_TILE];

  // Each warp sweeps the tile's cols, one k-row per col. Per-col accumulators
  // keep the cols' weight loads independent (memory-level parallelism); the
  // warp reductions are batched at the end (a per-col reduce would serialize
  // the loads behind shuffle latency chains).
  f32 acc[N_TILE];
#pragma unroll
  for (usize ci = 0; ci < N_TILE; ci++)
    acc[ci] = 0.0f;
  if (valid) {
#pragma unroll
    for (usize ci = 0; ci < N_TILE; ci++) {
      const usize col = n0 + ci;
      if (col < n) {
        const usize packed_base = (expert * n + col) * k_packed;
        const usize scale_base = (expert * n + col) * k_scale;
        for (usize pack = lane; pack < k_packed; pack += 32) {
          // Marlin word (g, j) = (pack>>2, pack&3): its nibbles sit at
          // k = 32g + 2j + {0,8,16,24,+1s} -- pull the 4 (k,k+1) state pairs
          // as 4B loads (pairs b and b+4 of dq[] share one load).
          const u32 word = experts_packed[packed_base + pack];
          const f32 scale = (f32)experts_scale[scale_base + (pack >> 2)];
          const bf16 *sg = srow + ((pack >> 2) << 5) + ((pack & 3) << 1);
          f32 dq[8];
          int4x8_dequant_f32(word, scale, dq);
          f32 a2 = 0.0f;
#pragma unroll
          for (usize b = 0; b < 4; b++) {
            const u32 xp = *reinterpret_cast<const u32 *>(sg + b * 8);
            const f32 xh = (f32)__ushort_as_bfloat16((u16)xp);
            const f32 xh4 = (f32)__ushort_as_bfloat16((u16)(xp >> 16));
            acc[ci] += xh * dq[b];
            a2 += xh4 * dq[b + 4];
          }
          acc[ci] += a2;
        }
      }
    }
  }
#pragma unroll
  for (usize ci = 0; ci < N_TILE; ci++) {
    const f32 a = warp_reduce_sum(acc[ci]);
    if (lane == 0) {
      // Same rounding sequence as the serial version: dot -> bf16, scale ->
      // bf16, product -> bf16.
      const bf16 v = (bf16)a;
      const bf16 scale = (bf16)expert_scale[routed];
      partials[warp][ci] = (f32)((bf16)((f32)v * (f32)scale));
    }
  }
  __syncthreads();

  if (threadIdx.x < N_TILE) {
    const usize col = n0 + threadIdx.x;
    if (col < n) {
      f32 total = 0.0f;
#pragma unroll
      for (usize w = 0; w < TOP_K; w++)
        total += partials[w][threadIdx.x];
      const usize off = batch * out_stride + col;
      hidden_state[off] = (bf16)((f32)hidden_state[off] + total);
    }
  }
}

#include "experts_continuation.cuh"

// Algorithm is from cutlass
__device__ __forceinline__ usize swizzle128(usize offset) {
  constexpr usize BBits = 3;
  constexpr usize MBase = 4;
  constexpr usize SShift = BBits;

  constexpr usize bit_msk = (1 << BBits) - 1;
  constexpr usize yyy_msk = bit_msk << (MBase + SShift);

  return offset ^ ((offset & yyy_msk) >> SShift);
}

__device__ constexpr usize div_ceil(usize a, usize b) {
  return (a % b != 0) ? (a / b + 1) : (a / b);
}

template <usize D, usize HEAD_TILES, usize HEAD_DIM, usize BN, usize K,
          class OutputTile>
__device__ __forceinline__ void
copy_attention_output_tile(WgmmaAcc<f32, 64, BN> (&acc)[HEAD_TILES],
                           OutputTile &out) {
  if constexpr (D < HEAD_TILES) {
    acc[D].template copy_to_rows<HEAD_DIM, BN, Swizzle::None, Majority::MN, D * K>(out);
    copy_attention_output_tile<D + 1, HEAD_TILES, HEAD_DIM, BN, K>(acc, out);
  }
}

template <class QueryTile, class KeyTile, class ValueTile, usize ATTN_HEADS,
          usize KV_HEADS, usize HEAD_DIM, usize MAX_POS, usize BN, bool PREFILL,
          usize Q_SIZE = 2, usize K = 64, usize BM = 64,
          AttentionLayerConfig CONF>
__device__ __forceinline__ void
do_attention(const TmaMap<QueryTile> &query_t, const TmaMap<KeyTile> &keys_t,
             const TmaMap<ValueTile> &values_t, const f32 &head_dim_rsqrt,
             usize batch_pos, usize pos_start, usize pos_end, usize cache_len,
             usize cache_slot, u32 *__restrict__ page_alloc_map,
             usize cache_layer) {
  extern __shared__ __align__(256) u8 smem[];

  constexpr usize WGMMA_TILES = BN == 8 ? 1 : BN / 16;
  constexpr usize WGMMA_TILE_SZ = BN == 8 ? 4 : 8;

  constexpr usize HEAD_RATIO = ATTN_HEADS / KV_HEADS;
  constexpr usize HEAD_TILES = HEAD_DIM / K;
  constexpr usize POS_PER_ITER = K;
  // Tokens packed per block. Derived from the query tile chosen by the host
  // launcher (`prefill_tiling`) so the host is the single source of truth: the
  // query StackedTile has `query_rows = BATCH_PER_ITER * HEAD_RATIO` rows.
  constexpr usize BATCH_PER_ITER = PREFILL ? QueryTile::nm_dim / HEAD_RATIO : 1;

  static_assert(QueryTile::k_dim == K);
  static_assert(QueryTile::nm_dim == BATCH_PER_ITER * HEAD_RATIO);
  static_assert(QueryTile::swizzle == Swizzle::Swizzle128B);
  static_assert(QueryTile::majority == Majority::K);
  static_assert(ValueTile::k_dim == K);
  static_assert(ValueTile::nm_dim == K);
  static_assert(ValueTile::swizzle == Swizzle::Swizzle128B);
  static_assert(ValueTile::majority == Majority::MN);

  u32 *__restrict__ slot_page_map =
      &page_alloc_map[cache_slot * div_ceil(MAX_POS, PAGE_TOKENS)];

  constexpr usize query_tile_size =
      BATCH_PER_ITER * HEAD_RATIO * HEAD_DIM * sizeof(bf16);
  constexpr usize key_tile_size = POS_PER_ITER * HEAD_DIM * sizeof(bf16);
  constexpr usize values_tile_size = POS_PER_ITER * HEAD_DIM * sizeof(bf16);

  using ScoreTile = SharedMemoryTile<bf16, BM, BN, Swizzle::None, Majority::MN>;
  using OutputTile =
      SharedMemoryTile<bf16, HEAD_DIM, BN, Swizzle::None, Majority::MN>;
  using WgmmaKTile =
      SharedMemoryTile<bf16, K, BM, Swizzle::Swizzle128B, Majority::K>;
  using WgmmaVTile =
      SharedMemoryTile<bf16, K, K, Swizzle::Swizzle128B, Majority::MN>;
  using WgmmaNTile =
      SharedMemoryTile<bf16, K, BN, Swizzle::Swizzle128B, Majority::K>;

  static_assert(KeyTile::k_dim == WgmmaKTile::k_dim);
  static_assert(KeyTile::nm_dim == WgmmaKTile::nm_dim);
  static_assert(KeyTile::swizzle == WgmmaKTile::swizzle);
  static_assert(KeyTile::majority == WgmmaKTile::majority);
  static_assert(QueryTile::tx_bytes * HEAD_TILES <= OutputTile::tx_bytes);
  static_assert(sizeof(KeyTile) == KeyTile::tx_bytes);
  static_assert(sizeof(ValueTile) == ValueTile::tx_bytes);
  static_assert(KeyTile::tx_bytes * HEAD_TILES == key_tile_size);
  static_assert(ValueTile::tx_bytes * HEAD_TILES == values_tile_size);

  union QueryOutputSMem {
    bf16 query[HEAD_TILES][QueryTile::elem_count];
    OutputTile output;
  };

  union KeyScoreSMem {
    KeyTile keys[HEAD_TILES];
    ScoreTile scores;
  };

  struct AttentionSMem {
    QueryOutputSMem query_output;
    ValueTile values[Q_SIZE][HEAD_TILES];
    KeyScoreSMem key_score[Q_SIZE];
    f32 rescale[BATCH_PER_ITER * HEAD_RATIO];
    f32 running_norm[BATCH_PER_ITER * HEAD_RATIO];
    bf16 max[BATCH_PER_ITER * HEAD_RATIO];
  };

  AttentionSMem &shared = *reinterpret_cast<AttentionSMem *>(smem);

  f32 *rescale = shared.rescale;
  f32 *running_norm = shared.running_norm;
  bf16 *max = shared.max;

  __shared__ Barrier tile_full[Q_SIZE];
  __shared__ Barrier tile_empty[Q_SIZE];
  __shared__ Barrier score_ready[Q_SIZE];

  auto warpgroup = cg::tiled_partition<128>(cg::this_thread_block());

  bool producer = warpgroup.meta_group_rank() == 2;
  bool writer = warpgroup.meta_group_rank() == 1;
  bool scorer = warpgroup.meta_group_rank() == 0;

  usize tid = warpgroup.thread_rank();

  usize kv_head = blockIdx.x;
  usize attn_head = kv_head * HEAD_RATIO;
  f32 softmax_scale = head_dim_rsqrt * 1.4426950408889634f;

  if (threadIdx.x == 0) {
    for (usize i = 0; i < Q_SIZE; i++) {
      tile_full[i].init(1);
      tile_empty[i].init(128);
      score_ready[i].init(128);
    }

    async_proxy_fence_shared();
  }

  __syncthreads();

  usize pos = pos_start;

  if (producer) {
    warpgroup_reg_dealloc<24>();

    i32 parity = 0;

    for (usize q = 0; q < Q_SIZE; q++)
      tile_empty[q].arrive();

    if (tid != 0)
      return;

    u32 page = CONF.get_page(pos, slot_page_map);

    tile_full[0].arrive_expect_tx_relaxed(query_tile_size + key_tile_size +
                                          values_tile_size);

    tile_empty[0].wait_parity(parity);

    // The query is loaded only once

    for (usize d = 0; d < HEAD_TILES; d++)
      query_t.load_async(shared.query_output.query[d], tile_full[0], d * 64,
                         attn_head, batch_pos);

    for (usize d = 0; d < HEAD_TILES; d++)
      keys_t.load_async(shared.key_score[0].keys[d].raw_data(), tile_full[0],
                        d * 64, kv_head, pos % PAGE_TOKENS, cache_layer, page);

    for (usize d = 0; d < HEAD_TILES; d++)
      values_t.load_async(shared.values[0][d].raw_data(), tile_full[0], d * K,
                          kv_head, pos % PAGE_TOKENS, cache_layer, page);

    for (pos += POS_PER_ITER; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      tile_empty[q].wait_parity(parity);

      u32 page = CONF.get_page(pos, slot_page_map);

      tile_full[q].arrive_expect_tx_relaxed(key_tile_size + values_tile_size);

      for (usize d = 0; d < HEAD_TILES; d++)
        keys_t.load_async(shared.key_score[q].keys[d].raw_data(), tile_full[q],
                          d * 64, kv_head, pos % PAGE_TOKENS, cache_layer,
                          page);

      for (usize d = 0; d < HEAD_TILES; d++)
        values_t.load_async(shared.values[q][d].raw_data(), tile_full[q], d * K,
                            kv_head, pos % PAGE_TOKENS, cache_layer, page);
    }

    return;
  }

  i32 parity = 1;

  // The scorer warpgroup produces the Si = Qi X Ki tiles
  if (scorer) {
    warpgroup_reg_alloc<BN == 8 ? 48 : 128>();

    WgmmaAcc<f32, 64, BN> score_acc;

    for (; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      // Wait for indication that tile is full
      tile_full[q].wait_parity(parity);

      wgmma_fence();

      // Each batch produces 64 * HEAD_RATIO scores
      auto &key_tile = shared.key_score[q].keys[0];
      auto &query_tile =
          *reinterpret_cast<WgmmaNTile *>(shared.query_output.query[0]);
      score_acc.template wgmma<true>(key_tile, query_tile);

      for (usize d = 1; d < HEAD_TILES; d++) {
        auto &key_tile = shared.key_score[q].keys[d];
        auto &query_tile =
            *reinterpret_cast<WgmmaNTile *>(shared.query_output.query[d]);
        score_acc.template wgmma<false>(key_tile, query_tile);
      }

      wgmma_commit();
      wgmma_wait<0>();

      __barrier_sync_count(warpgroup.meta_group_rank(), 128);

      auto &scores_tile = shared.key_score[q].scores;
      score_acc.copy_to(scores_tile);

      score_ready[q].arrive();
    }

    return;
  }

  if (writer) {
    warpgroup_reg_alloc<BN == 8 ? 48 : 128>();

    WgmmaAcc<f32, 64, BN> pv_acc[HEAD_TILES];

    usize warp_offset = cg::tiled_partition<32>(warpgroup).meta_group_rank();

    for (usize d = 0; d < HEAD_TILES; d++)
      pv_acc[d].clear();

    if (tid < HEAD_RATIO * BATCH_PER_ITER) {
      max[tid] = neg_inf_value<bf16>();
      running_norm[tid] = 0.0;
    }

    __barrier_sync_count(warpgroup.meta_group_rank(), 128);

    for (; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      bf16 *scores = shared.key_score[q].scores.raw_data();

      score_ready[q].wait_parity(parity);

      // At this stage dout contains HEAD_RATIO (up to 8) X POS_PER_ITER of the
      // QK tile, perfrom local max and store

      bool unpadded_tile =
          cache_len - pos >=
          POS_PER_ITER + BATCH_PER_ITER; // Tile is fully utilized and does
                                         // not require masking/padding

      if (unpadded_tile) {
        for (usize h = warp_offset; h < HEAD_RATIO * BATCH_PER_ITER; h += 4) {
          // Score for the current head
          bf16 *score = &scores[h * POS_PER_ITER];

          f32 local_norm = 0.0;
          bf16 local_max = max[h];
          bf16 old_max = local_max;

          // Get the new max value so far
          bf16x2 local_max_x2 = make_bfloat162(local_max, local_max);
          for (usize off = tid % 32; off < POS_PER_ITER / 2; off += 32)
            local_max_x2 = __hmax2(local_max_x2, ((bf16x2 *)score)[off]);

          local_max = __hmax(local_max_x2.x, local_max_x2.y);
          local_max = warp_reduce_max(local_max);

          // Online softmax
          for (usize off = tid % 32; off < POS_PER_ITER; off += 32) {
            f32 v = exp2f(
                (__bfloat162float(score[off]) - __bfloat162float(local_max)) *
                softmax_scale);
            score[off] = v;
            local_norm += v;
          }

          local_norm = warp_reduce_sum(local_norm);

          max[h] = local_max;
          f32 prev_norm = running_norm[h];

          __syncwarp();

          f32 rescale_factor =
              exp2f(__bfloat162float(old_max - local_max) * softmax_scale);
          running_norm[h] = rescale_factor * prev_norm + local_norm;
          rescale[h] = rescale_factor;
        }
      } else {
        for (usize h = warp_offset; h < HEAD_RATIO * BATCH_PER_ITER; h += 4) {
          usize left = min(POS_PER_ITER, (cache_len - (h / HEAD_RATIO) - pos));

          if (left == 0)
            break;

          // Score for the current head
          bf16 *score = &scores[h * POS_PER_ITER];

          f32 local_norm = 0.0;
          bf16 local_max = max[h];
          bf16 old_max = local_max;

          usize off = tid % 32;

          bool warp_leader = off == 0;

          for (; off < left; off += 32) {
            bf16 v = score[off];
            local_max = __hmax(local_max, v);
          }

          local_max = warp_reduce_max(local_max);

          for (off = tid % 32; off < left; off += 32) {
            f32 v = exp2f(
                (__bfloat162float(score[off]) - __bfloat162float(local_max)) *
                softmax_scale);
            score[off] = v;
            local_norm += v;
          }

          for (; off < POS_PER_ITER; off += 32)
            score[off] = 0.0;

          local_norm = warp_reduce_sum(local_norm);

          if (warp_leader) {
            max[h] = local_max;
            f32 rescale_factor =
                exp2f(__bfloat162float(old_max - local_max) * softmax_scale);
            running_norm[h] = rescale_factor * running_norm[h] + local_norm;
            rescale[h] = rescale_factor;
          }
        }
      }

      const usize score_base =
          static_cast<u32>(__cvta_generic_to_shared(scores));
      const usize swizzled_offset =
          (swizzle128(score_base + tid * 8) - score_base) / 8;

      __barrier_sync_count(warpgroup.meta_group_rank(), 128);

      // Perform manual swizzle for wgmma
      f32x2 swizzled_scores[BN / 8];

      for (usize i = 0; i < BN / 8; i++)
        swizzled_scores[i] = ((f32x2 *)scores)[tid + 128 * i];

      for (usize d = 0; d < HEAD_TILES; d++) {
        for (usize w = 0; w < WGMMA_TILES; w++) {
          usize wgmma_reg_idx = (tid % 4) * 2 + w * 16;
          f32 local_rescale0 = rescale[wgmma_reg_idx];
          f32 local_rescale1 = rescale[wgmma_reg_idx + 1];

          f32 *acc = pv_acc[d].data_ptr() + w * WGMMA_TILE_SZ;
          acc[0] *= local_rescale0;
          acc[1] *= local_rescale1;
          acc[2] *= local_rescale0;
          acc[3] *= local_rescale1;

          if constexpr (WGMMA_TILE_SZ > 4) {
            f32 local_rescale2 = rescale[wgmma_reg_idx + 8];
            f32 local_rescale3 = rescale[wgmma_reg_idx + 9];

            acc[4] *= local_rescale2;
            acc[5] *= local_rescale3;
            acc[6] *= local_rescale2;
            acc[7] *= local_rescale3;
          }
        }
      }

      __syncwarp();

      for (usize i = 0; i < BN / 8; i++)
        ((f32x2 *)scores)[swizzled_offset + 128 * i] = swizzled_scores[i];

      async_proxy_fence_shared();

      wgmma_fence();

      for (usize d = 0; d < HEAD_TILES; d++) {
        auto &value_tile = shared.values[q][d];
        auto &prob_tile = *reinterpret_cast<WgmmaNTile *>(scores);
        pv_acc[d].template wgmma<false>(value_tile, prob_tile);
      }

      wgmma_commit();
      wgmma_wait<0>();

      tile_empty[q].arrive();
    }

    // Final normalization
    for (usize d = 0; d < HEAD_TILES; d++) {
      for (usize w = 0; w < WGMMA_TILES; w++) {
        usize wgmma_reg_idx = (tid % 4) * 2 + w * 16;
        f32 local_rescale0 = running_norm[wgmma_reg_idx];
        f32 local_rescale1 = running_norm[wgmma_reg_idx + 1];

        f32 *acc = pv_acc[d].data_ptr() + w * WGMMA_TILE_SZ;
        acc[0] /= local_rescale0;
        acc[1] /= local_rescale1;
        acc[2] /= local_rescale0;
        acc[3] /= local_rescale1;

        if constexpr (WGMMA_TILE_SZ > 4) {
          f32 local_rescale2 = running_norm[wgmma_reg_idx + 8];
          f32 local_rescale3 = running_norm[wgmma_reg_idx + 9];

          acc[4] /= local_rescale2;
          acc[5] /= local_rescale3;
          acc[6] /= local_rescale2;
          acc[7] /= local_rescale3;
        }
      }
    }

    __barrier_sync_count(warpgroup.meta_group_rank(), 128);

    auto &output_tile = shared.query_output.output;
    copy_attention_output_tile<0, HEAD_TILES, HEAD_DIM, BN, K>(pv_acc,
                                                               output_tile);
  }
}

template <class AttnTile, class QueryTile, class KeyTile, class ValueTile,
          usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          usize BN = 8, usize Q_SIZE = 2, usize K = 64, usize BM = 64,
          bool PREFILL = false, AttentionLayerConfig CONF>
  requires(!PREFILL)
__global__ __launch_bounds__(2 * 128 + 128, 1) void flash_attention(
    const __grid_constant__ TmaMap<AttnTile> attn_t,
    const __grid_constant__ TmaMap<QueryTile> query_t,
    const __grid_constant__ TmaMap<KeyTile> keys_t,
    const __grid_constant__ TmaMap<ValueTile> values_t,
    const __grid_constant__ f32 head_dim_rsqrt,
    PromptParams *__restrict__ const params, u32 *__restrict__ page_alloc_map,
    usize cache_layer) {
  extern __shared__ __align__(256) u8 smem[];

  constexpr usize HEAD_RATIO = ATTN_HEADS / KV_HEADS;

  usize batch_pos = blockIdx.y;
  usize cache_len = params[batch_pos].position + 1;
  usize cache_slot = params[batch_pos].cache_slot;

  // Chunked attention starts the scan at the chunk boundary; full attention
  // scans from 0.
  usize pos_start;
  usize pos_end = cache_len;
  if constexpr (CONF.chunk_size != 0) {
    usize position = params[batch_pos].position;
    pos_start = position - position % CONF.chunk_size;
  } else {
    pos_start = 0;
  }

  do_attention<QueryTile, KeyTile, ValueTile, ATTN_HEADS, KV_HEADS, HEAD_DIM,
               MAX_POS, BN, false, Q_SIZE, K, BM, CONF>(
      query_t, keys_t, values_t, head_dim_rsqrt, batch_pos, pos_start, pos_end,
      cache_len, cache_slot, page_alloc_map, cache_layer);

  if (threadIdx.x / 128 == 1) {
    async_proxy_fence_shared();
    cg::tiled_partition<128>(cg::this_thread_block()).sync();

    usize kv_head = blockIdx.x;
    usize attn_head = kv_head * HEAD_RATIO;

    if (threadIdx.x % 128 == 0) {
      attn_t.store_async(smem, 0, attn_head, batch_pos);
      tma_store_commit();
      tma_store_wait_read<0>();
    }
  }
}

template <class AttnTile, class QueryTile, class KeyTile, class ValueTile,
          usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          usize BN = 64, usize Q_SIZE = 3, usize K = 64, usize BM = 64,
          bool PREFILL = true, AttentionLayerConfig CONF>
__global__ __launch_bounds__(2 * 128 + 128, 1) void flash_attention(
    const __grid_constant__
        PretiledTmaMap<AttnTile, BN / (ATTN_HEADS / KV_HEADS)>
            attn_t,
    const __grid_constant__ TmaMap<QueryTile> query_t,
    const __grid_constant__ TmaMap<KeyTile> keys_t,
    const __grid_constant__ TmaMap<ValueTile> values_t,
    const __grid_constant__ f32 head_dim_rsqrt,
    const PrefillInstruction *__restrict__ params,
    u32 *__restrict__ page_alloc_map, const __grid_constant__ usize cache_layer)
  requires(PREFILL)
{
  extern __shared__ __align__(256) u8 smem[];

  usize prefill_pos = blockIdx.y;
  usize len = prefill_len(params[prefill_pos]);
  usize cache_len = params[prefill_pos].position + len;
  usize cache_slot = params[prefill_pos].cache_slot;
  usize batch_pos = params[prefill_pos].batch_pos;

  usize pos_start;
  if constexpr (CONF.chunk_size != 0) {
    usize position = params[prefill_pos].position;
    pos_start = position - position % CONF.chunk_size;
  } else {
    pos_start = 0;
  }

  do_attention<QueryTile, KeyTile, ValueTile, ATTN_HEADS, KV_HEADS, HEAD_DIM,
               MAX_POS, BN, true, Q_SIZE, K, BM, CONF>(
      query_t, keys_t, values_t, head_dim_rsqrt, batch_pos, pos_start,
      cache_len, cache_len, cache_slot, page_alloc_map, cache_layer);

  if (threadIdx.x / 128 == 1) {
    async_proxy_fence_shared();
    cg::tiled_partition<128>(cg::this_thread_block()).sync();

    usize kv_head = blockIdx.x;
    usize attn_head = kv_head * (ATTN_HEADS / KV_HEADS);

    if (threadIdx.x % 128 == 0) {
      attn_t.tiles[len - 1].store_async(smem, 0, attn_head, batch_pos);
      tma_store_commit();
      tma_store_wait_read<0>();
    }
  }
}

__device__ __forceinline__ u8 fp8_e4m3_from_bf16(bf16 value) {
  return __nv_fp8_e4m3(value).__x;
}

__device__ __forceinline__ bf16 fp8_e4m3_to_bf16(u8 value) {
  __nv_fp8_e4m3 fp8;
  fp8.__x = value;
  return (bf16)fp8;
}

__device__ __forceinline__ u16 fp8_e4m3x2_from_f32x2(f32 lo, f32 hi) {
  u16 result;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
      : "=h"(result)
      : "f"(lo), "f"(hi));
  return result;
}

template <usize QK>
__global__ void mla_fp8_prepare(u8 *__restrict__ query_fp8,
                                const bf16 *__restrict__ query,
                                const __grid_constant__ usize num_heads,
                                const __grid_constant__ usize num_rows) {
  const usize idx = blockIdx.x * blockDim.x + threadIdx.x;
  const usize query_elements = num_rows * num_heads * QK;
  if (idx < query_elements)
    query_fp8[idx] = fp8_e4m3_from_bf16(query[idx]);
}

#include "fa3_primitives.cuh"
#include "fa3_exact.cuh"
#include "mla_decode.cuh"

template <usize HEAD_DIM>
__device__ __forceinline__ f32x2 rope_rotate_single(
    usize x, usize batch, bf16 *__restrict__ state, usize state_stride,
    const f32 *__restrict__ emb, const PromptParams *__restrict__ params) {
  const usize dim = HEAD_DIM / 2;

  usize pos = params[batch].position;

  usize row = x / dim;
  usize col = x % dim;

  f32 w = emb[col] * (f32)pos;

  f32 wcos, wsin;
  sincos(w, &wsin, &wcos);

  usize head_idx = batch * state_stride + row * HEAD_DIM;

  usize v_idx = head_idx + 2 * col;
  f32x2 vi = __bfloat1622float2(*(bf16x2 *)&state[v_idx]);

  return cuCmulf(make_float2(wcos, wsin), vi);
}

// Perform Rotary Position Embedding on a batch of vectors.
// Block dimensions: x - min(1024, len/2), y - 1, z - 1
// Grid dimensions: x - ceil(len/2/1024), y - batch size, z - 1
template <usize HEAD_DIM, usize HIDDEN_SIZE, bool WITH_NORM = false>
__global__ void rope(bf16 *__restrict__ r, const f32 *__restrict__ emb,
                     const PromptParams *__restrict__ params,
                     const __grid_constant__ f32 rms_eps,
                     const __grid_constant__ usize state_stride) {
  usize batch = blockIdx.y;

  constexpr usize SIZE = HIDDEN_SIZE / 2;
  constexpr usize DIM = HEAD_DIM / 2;

  for (usize x = threadIdx.x; x < SIZE; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(
        x, batch, r, state_stride, emb, params);

    if constexpr (WITH_NORM) {
      auto headtile = cg::tiled_partition<DIM>(cg::this_thread_block());

      z = __bfloat1622float2(__float22bfloat162_rn(z));
      f32 sqr_sum = z.x * z.x + z.y * z.y;
      sqr_sum = cg::reduce(headtile, sqr_sum, cg::plus<f32>());

      f32 scale = rsqrtf(sqr_sum / (f32)HEAD_DIM + rms_eps);

      z = make_float2(z.x * scale, z.y * scale);
    }

    ((bf16x2 *)(r + batch * state_stride))[x] = __float22bfloat162_rn(z);
  }
}

// Kimi-K2 MLA helpers for the native-direct prefill and absorbed decode paths.
//
// `rope_inplace` applies Rotary Position Embedding in place to the first
// `ROTARY_DIM` lanes of each head of a `[batch, num_heads, head_stride]`
// tensor (Neox/half-split convention, matching `compute_rope_factors`). It is
// used for the MLA partial RoPE: the query `q_pe` slice (one rope block per
// head) and the shared key `k_pe` (a single broadcast head).
// Grid: x - batch size. Block: num_heads warps.
template <usize ROTARY_DIM>
__global__ void rope_inplace(bf16 *__restrict__ v,
                             const f32 *__restrict__ inv_freq,
                             const PromptParams *__restrict__ params,
                             const __grid_constant__ usize num_heads,
                             const __grid_constant__ usize head_stride,
                             const __grid_constant__ usize batch_stride) {
  usize batch = blockIdx.x;

  usize pos = params[batch].position;

  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  for (usize head = warp.meta_group_rank(); head < num_heads;
       head += warp.meta_group_size()) {
    bf16 *v_out = &v[batch * batch_stride + head * head_stride];
    for (usize i = warp.thread_rank() * 2; i < ROTARY_DIM;
         i += warp.size() * 2) {
      f32 w = inv_freq[i / 2] * (f32)pos;

      f32 wcos, wsin;
      sincos(w, &wsin, &wcos);

      f32x2 vi = __bfloat1622float2(*(bf16x2 *)&v_out[i]);
      vi = cuCmulf(make_float2(wcos, wsin), vi);
      *(bf16x2 *)&v_out[i] = __float22bfloat162_rn(vi);
    }
  }
}

// Dense base (row offset into the compacted gather/scatter buffers) for the
// instruction `instr`: sum of `cache_len` over representatives preceding its
// slot's FIRST instruction. Every chunk of the same slot shares that base.
// Instructions are sorted position-DESC so each slot's first instruction
// carries its full history.
// O(instr^2) but `instr` is the (small) prefill group count.
__device__ __forceinline__ bool
mla_first_slot_instruction(const PrefillInstruction *__restrict__ params,
                           usize instr) {
  const usize slot = (usize)params[instr].cache_slot;
  for (usize j = 0; j < instr; j++)
    if ((usize)params[j].cache_slot == slot)
      return false;
  return true;
}

__device__ __forceinline__ usize
mla_dense_base(const PrefillInstruction *__restrict__ params, usize instr) {
  usize base = 0;
  for (usize j = 0; j < instr; j++) {
    // Later chunks must not count their own slot's full history again.
    if (params[j].cache_slot == params[instr].cache_slot)
      break;
    if (mla_first_slot_instruction(params, j))
      base += (usize)params[j].position + prefill_len(params[j]);
  }
  return base;
}

// Gather the paged MLA latent (kv_c | k_pe) for each prefill slot's entire
// attended history into DENSE contiguous buffers, so the up-projection can run
// as a single tensor-core GEMM. Representative-per-slot histories are packed
// consecutively at `mla_dense_base(instr)`.
//   kv_c_g: [total, KV_LORA]   k_pe_g: [total, QK_ROPE]
// Grid: x = logical page (0..num_pages), z = instruction. Block: 1024 threads; one warp owns each token.
template <usize KV_LORA, usize QK_ROPE, usize MAX_POS, bool FP8_CACHE = false>
__global__ void gather_mla_latent(
    bf16 *__restrict__ kv_c_g, bf16 *__restrict__ k_pe_g,
    const u8 *__restrict__ key_cache,
    const PrefillInstruction *__restrict__ params,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ usize total_cache_layers,
    const __grid_constant__ usize latent_cache_layer) {
  constexpr usize LATENT_W = KV_LORA + QK_ROPE;
  constexpr usize ALLOC_MAP_SIZE = div_ceil(MAX_POS, PAGE_TOKENS);

  const usize page_idx = blockIdx.x;
  const usize instr = blockIdx.z;
  const usize tid = threadIdx.x;

  const usize slot = (usize)params[instr].cache_slot;
  const usize cache_len =
      (usize)params[instr].position + prefill_len(params[instr]);

  // Only the representative (first) instruction of each slot materializes.
  for (usize j = 0; j < instr; j++)
    if ((usize)params[j].cache_slot == slot)
      return;

  const usize tok_base = page_idx * PAGE_TOKENS;
  if (tok_base >= cache_len)
    return;

  const usize dense_base = mla_dense_base(params, instr);
  const u32 *__restrict__ slot_map = &page_alloc_map[slot * ALLOC_MAP_SIZE];
  const u32 phys_page = slot_map[page_idx];
  const usize tok_end = min(tok_base + (usize)PAGE_TOKENS, cache_len);

  const usize lane = tid % 32;
  const usize warp = tid / 32;
  const usize warps = blockDim.x / 32;
  for (usize tok = tok_base + warp; tok < tok_end; tok += warps) {
    const usize pip = tok % PAGE_TOKENS;
    const u64 cache_row =
        ((u64)phys_page * total_cache_layers + latent_cache_layer) * PAGE_TOKENS + pip;
    const u64 latent_base = cache_row * LATENT_W;
    const u64 fp8_base = cache_row * LATENT_W;
    const usize d = dense_base + tok;
    for (usize i = lane; i < KV_LORA; i += 32) {
      if constexpr (FP8_CACHE)
        kv_c_g[d * KV_LORA + i] =
            fp8_e4m3_to_bf16(key_cache[fp8_base + i]);
      else
        kv_c_g[d * KV_LORA + i] =
            reinterpret_cast<const bf16 *>(key_cache)[latent_base + i];
    }
    for (usize i = lane; i < QK_ROPE; i += 32) {
      if constexpr (FP8_CACHE)
        k_pe_g[d * QK_ROPE + i] =
            fp8_e4m3_to_bf16(key_cache[fp8_base + KV_LORA + i]);
      else
        k_pe_g[d * QK_ROPE + i] =
            reinterpret_cast<const bf16 *>(key_cache)[latent_base + KV_LORA + i];
    }
  }
}

template <usize Q_LORA, usize KV_LORA, usize QK_ROPE>
__global__ void overlay_mla_current_latent(
    bf16 *__restrict__ kv_c_g, bf16 *__restrict__ k_pe_g,
    const bf16 *__restrict__ qkv_latent,
    const __grid_constant__ usize qkv_stride,
    const PrefillInstruction *__restrict__ params) {
  const usize instr = blockIdx.x;
  const usize len = prefill_len(params[instr]);
  const usize src_base = params[instr].batch_pos;
  __shared__ usize dst_base;
  if (threadIdx.x == 0) {
    usize representative = instr;
    for (usize j = 0; j < instr; j++) {
      if (params[j].cache_slot == params[instr].cache_slot) {
        representative = j;
        break;
      }
    }
    dst_base = mla_dense_base(params, representative) +
               (usize)params[instr].position;
  }
  __syncthreads();
  constexpr usize LATENT_W = KV_LORA + QK_ROPE;

  for (usize i = threadIdx.x; i < len * LATENT_W; i += blockDim.x) {
    const usize row = i / LATENT_W;
    const usize col = i % LATENT_W;
    bf16 value =
        qkv_latent[(src_base + len - 1 - row) * qkv_stride + Q_LORA + col];
    if (col < KV_LORA)
      kv_c_g[(dst_base + row) * KV_LORA + col] = value;
    else
      k_pe_g[(dst_base + row) * QK_ROPE + col - KV_LORA] = value;
  }
}

// Single-slot native FP8 attention staging. PrefillInstruction chunks are
// stored in descending position order and each chunk's batch rows are reversed;
// dense attention consumes one conventional forward-order sequence.
__device__ __forceinline__ usize
mla_single_slot_query_start(const PrefillInstruction *__restrict__ params,
                            usize num_instructions) {
  // FP8 eligibility has already validated one descending-contiguous slot.
  // The final instruction contains the earliest query row; rescanning every
  // instruction in every staging CTA makes this metadata work quadratic.
  return (usize)params[num_instructions - 1].position;
}

template <usize WIDTH>
__global__ void fa3_fp8_pack_q(
    u8 *__restrict__ dst, const bf16 *__restrict__ src,
    const PrefillInstruction *__restrict__ params,
    const __grid_constant__ usize dst_stride,
    const __grid_constant__ usize src_stride,
    const __grid_constant__ usize num_instructions) {
  const usize instr = blockIdx.x;
  if (instr >= num_instructions)
    return;
  constexpr usize ROWS_PER_BLOCK = 8;
  const usize len = prefill_len(params[instr]);
  const usize row_start = blockIdx.y * ROWS_PER_BLOCK;
  if (row_start >= len)
    return;
  const usize tile_rows = min(ROWS_PER_BLOCK, len - row_start);
  const usize dst_base =
      (usize)params[instr].position -
      mla_single_slot_query_start(params, num_instructions);
  // More independent CTAs, with the same saturated conversion and row order.
  for (usize x = threadIdx.x; x < tile_rows * WIDTH; x += blockDim.x) {
    const usize tok = row_start + x / WIDTH;
    const usize col = x % WIDTH;
    const usize src_row = (usize)params[instr].batch_pos + len - 1 - tok;
    dst[(dst_base + tok) * dst_stride + col] =
        fp8_e4m3_from_bf16(src[src_row * src_stride + col]);
  }
}

template <usize NUM_HEADS, usize QK_NOPE, usize QK_ROPE, usize V_HEAD>
__global__ void fa3_fp8_pack_kv(
    u8 *__restrict__ k_dst, u8 *__restrict__ k_pe_dst,
    u8 *__restrict__ v_dst, const bf16 *__restrict__ k_nope,
    const bf16 *__restrict__ k_pe,
    const bf16 *__restrict__ v_src,
    const __grid_constant__ usize k_nope_stride,
    const __grid_constant__ usize k_pe_stride,
    const __grid_constant__ usize v_src_stride,
    const __grid_constant__ usize rows) {
  // One warp owns a row/head. Batch eight rows per CTA instead of launching
  // a separate, tiny CTA for every row/head; conversion and layouts are unchanged.
  const usize lane = threadIdx.x % 32;
  const usize row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const usize head = blockIdx.y;
  if (row >= rows || head >= NUM_HEADS)
    return;
  u8 *__restrict__ kd = &k_dst[(row * NUM_HEADS + head) * QK_NOPE];
  u8 *__restrict__ vd = &v_dst[(row * NUM_HEADS + head) * V_HEAD];
  const bf16 *__restrict__ kn = &k_nope[row * k_nope_stride + head * QK_NOPE];
  const bf16 *__restrict__ vs = &v_src[row * v_src_stride + head * V_HEAD];
  for (usize i = lane; i < QK_NOPE; i += 32)
    kd[i] = fp8_e4m3_from_bf16(kn[i]);
  if (head == 0) {
    const bf16 *__restrict__ kp = &k_pe[row * k_pe_stride];
    for (usize i = lane; i < QK_ROPE; i += 32)
      k_pe_dst[row * QK_ROPE + i] = fp8_e4m3_from_bf16(kp[i]);
  }
  for (usize i = lane; i < V_HEAD; i += 32)
    vd[i] = fp8_e4m3_from_bf16(vs[i]);
}

// Values are packed once into [token_block32][head][channel][token32].
// Each warp converts a contiguous source row, then stores a contiguous token
// panel after a shared transpose. Nonaligned suffix updates preserve the prefix
// in the first block; the last block's unused tokens are zeroed for TMA/PV.
template <usize NUM_HEADS, usize QK_NOPE, usize QK_ROPE, usize V_HEAD>
__global__ void fa3_fp8_pack_kv_blocked_v(
    u8 *__restrict__ k_dst, u8 *__restrict__ k_pe_dst,
    u8 *__restrict__ v_dst, const bf16 *__restrict__ k_nope,
    const bf16 *__restrict__ k_pe, const bf16 *__restrict__ v_src,
    const __grid_constant__ usize k_nope_stride,
    const __grid_constant__ usize k_pe_stride,
    const __grid_constant__ usize v_src_stride,
    const __grid_constant__ usize rows,
    const __grid_constant__ usize dst_offset) {
  static_assert(V_HEAD % 32 == 0);
  // Four padding bytes rotate banks between token rows on the transposed read.
  __shared__ u8 staged[32][V_HEAD + 4];
  const usize lane = threadIdx.x % 32;
  const usize warp = threadIdx.x / 32;
  const usize block = dst_offset / 32 + blockIdx.x;
  const usize head = blockIdx.y;
  const usize end = dst_offset + rows;
  for (usize token = warp; token < 32; token += 8) {
    const usize position = block * 32 + token;
    const bool live = position >= dst_offset && position < end;
    if (live) {
      const usize row = position - dst_offset;
      const bf16 *kn = k_nope + row * k_nope_stride + head * QK_NOPE;
      u8 *kd = k_dst + (row * NUM_HEADS + head) * QK_NOPE;
      for (usize col = lane; col < QK_NOPE; col += 32)
        kd[col] = fp8_e4m3_from_bf16(kn[col]);
      if (head == 0) {
        for (usize col = lane; col < QK_ROPE; col += 32)
          k_pe_dst[row * QK_ROPE + col] =
              fp8_e4m3_from_bf16(k_pe[row * k_pe_stride + col]);
      }
    }
    for (usize col = lane; col < V_HEAD; col += 32)
      staged[token][col] =
          live ? fp8_e4m3_from_bf16(
                     v_src[(position - dst_offset) * v_src_stride +
                           head * V_HEAD + col])
               : 0;
  }
  __syncthreads();
  // Map FP8 WGMMA's physical two-byte core-matrix coordinates to tokens:
  // physical bits1/2/3 become logical bits3/1/2. This matches the retained
  // ldmatrix/byte_perm/stmatrix image, rather than a scalar byte transpose.
  const usize token = (lane & 17u) | ((lane & 2u) << 2) | ((lane & 12u) >> 1);
  if (block * 32 + token >= dst_offset) {
    for (usize col = warp; col < V_HEAD; col += 8)
      v_dst[((block * NUM_HEADS + head) * V_HEAD + col) * 32 + lane] =
          staged[token][col];
  }
}

// Test-only registration: compare raw PV images after the retained reference
// transpose and the blocked four-dimensional TMA load.
template <bool PROBE>
__global__ void fa3_fp8_v_shared_image_probe(
    const __grid_constant__ TmaMap<Fa3ExactFp8DenseVChunk> row_major_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8DenseValue<true>::Chunk> blocked_map,
    u8 *__restrict__ output) {
  struct Shared {
    Fa3ExactFp8DenseV reference;
    Fa3ExactFp8BlockedDenseV blocked;
    Barrier loaded;
  };
  static_assert(sizeof(Shared) <= 62464);
  extern __shared__ __align__(1024) u8 dynamic_shared[];
  auto &shared = *reinterpret_cast<Shared *>(dynamic_shared);
  const usize row = blockIdx.x * 160;
  const usize head = blockIdx.y;
  if (threadIdx.x == 0) {
    shared.loaded.init(1);
    barrier_init_fence();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    async_proxy_fence_shared();
    shared.loaded.arrive_expect_tx_relaxed(2 * Fa3ExactFp8DenseVChunk::tx_bytes);
    row_major_map.load_async(shared.reference.source, shared.loaded, 0, head, row);
    blocked_map.load_async(shared.blocked.transposed, shared.loaded, 0, 0, head, row / 32);
  }
  shared.loaded.wait_parity(0);
#pragma unroll
  for (usize token_tile = 0; token_tile < 5; token_tile++) {
#pragma unroll
    for (usize value_tile = 0; value_tile < 2; value_tile++)
      fa3_exact_transpose_fp8_64x32(shared.reference.source, token_tile,
                                  value_tile, shared.reference.transposed);
  }
  __syncthreads();
  const usize base = (blockIdx.x * gridDim.y + head) * 2 * 160 * 128;
  for (usize i = threadIdx.x; i < 160 * 128; i += blockDim.x) {
    output[base + i] = shared.reference.transposed[i];
    output[base + 160 * 128 + i] = shared.blocked.transposed[i];
  }
}

template <usize WIDTH>
__global__ void fa3_mla_unpack_o(
    bf16 *__restrict__ dst, const bf16 *__restrict__ src,
    const PrefillInstruction *__restrict__ params,
    const __grid_constant__ usize dst_stride,
    const __grid_constant__ usize src_stride,
    const __grid_constant__ usize num_instructions) {
  const usize instr = blockIdx.x;
  if (instr >= num_instructions)
    return;
  constexpr usize ROWS_PER_BLOCK = 8;
  const usize len = prefill_len(params[instr]);
  const usize row_start = blockIdx.y * ROWS_PER_BLOCK;
  if (row_start >= len)
    return;
  const usize tile_rows = min(ROWS_PER_BLOCK, len - row_start);
  const usize src_base =
      (usize)params[instr].position -
      mla_single_slot_query_start(params, num_instructions);
  for (usize x = threadIdx.x; x < tile_rows * WIDTH; x += blockDim.x) {
    const usize tok = row_start + x / WIDTH;
    const usize col = x % WIDTH;
    const usize dst_row = (usize)params[instr].batch_pos + len - 1 - tok;
    dst[dst_row * dst_stride + col] = src[(src_base + tok) * src_stride + col];
  }
}

// ===========================================================================
// Kimi-K2 MLA Phase B: latent KV cache + absorbed attention.
//
// The KV cache stores only one compact latent row per token (MQA, shared across
// heads): key = [kv_c (KV_LORA) | k_pe (ROPE)]. There is no separate value
// cache; absorbed attention aliases its values to key columns [0, KV_LORA).
// Instead of decompressing per-head K/V, the `kv_b_proj` up-projections are
// absorbed:
//   qa[h]      = W_UK[h]^T q_nope[h]          (per-head, into KV_LORA space)
//   score[h]   = qa[h]·kv_c + q_pe[h]·k_pe    (== the original 192-dim score)
//   o_latent[h]= softmax(score[h]) · kv_c     (stays in KV_LORA space)
//   out[h]     = W_UV[h] o_latent[h]          (up-projected afterwards)
// The two per-head absorptions (`W_UK^T` and `W_UV`) run as small grouped
// matmuls on the n new tokens only; the attention itself is MQA over the latent.
// ===========================================================================

// Number of warps per grouped absorb-matmul block; each warp owns one output.
#define GHM_WARPS 8
// Tokens per ghm block (the multi-token absorb-matmul block size).
#define GHM_TOKENS_PER_BLOCK 8

// In-place RMSNorm of one HIDDEN-wide row (bf16, 128-bit path). Same
// 256-thread geometry, smem staging and block_reduce_sum reduction as
// rmsnorm<1, HIDDEN>, so fused results are bit-identical to the standalone
// kernel. `vw` is caller-provided shared scratch of HIDDEN/2 f32x2.
template <usize HIDDEN>
__device__ __forceinline__ void
rmsnorm_row_inplace(bf16 *__restrict__ row, const bf16 *__restrict__ weight,
                    f32 eps, f32x2 *vw) {
  static_assert(HIDDEN % 8 == 0, "rmsnorm requires HIDDEN to be a multiple of 8");

  f32 rms = 0.0f;
  constexpr usize NVEC = HIDDEN / 8;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(row);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);

  for (usize j = threadIdx.x; j < NVEC; j += blockDim.x) {
    uint4 vv = v4[j];
    uint4 ww = w4[j];
    bf16x2 *vp = reinterpret_cast<bf16x2 *>(&vv);
    bf16x2 *wp = reinterpret_cast<bf16x2 *>(&ww);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 vi = __bfloat1622float2(vp[k]);
      f32x2 wi = __bfloat1622float2(wp[k]);
      vw[4 * j + k] = make_float2(vi.x * wi.x, vi.y * wi.y);
      rms += vi.x * vi.x + vi.y * vi.y;
    }
  }

  rms = block_reduce_sum(rms);
  f32 scale = rsqrtf(rms / (f32)HIDDEN + eps);

  uint4 *out4 = reinterpret_cast<uint4 *>(row);
  for (usize j = threadIdx.x; j < NVEC; j += blockDim.x) {
    uint4 o;
    bf16x2 *op = reinterpret_cast<bf16x2 *>(&o);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 s = vw[4 * j + k];
      op[k] = __float22bfloat162_rn(make_float2(s.x * scale, s.y * scale));
    }
    out4[j] = o;
  }
}

// Fused MLA latent front-end (decode-graph node-count cut): one launch
// replaces the q_latent RMSNorm, the kv_c RMSNorm, the shared k_pe RoPE and
// the paged-cache scatter. One CTA per batch row of the fused down-projection
// output [q_latent | kv_c | k_pe]: normalizes q_latent and kv_c in place
// (bit-identical to the standalone rmsnorms), rotates k_pe in place (same
// math as rope_inplace with a single broadcast head), then writes the
// [kv_c | k_pe] row into the paged key cache (u64 cache indexing; the paged
// latent cache exceeds 2^32 elements).
// Grid: x - batch size. Block: 256 threads (matches rmsnorm).
template <usize Q_LORA, usize KV_LORA, usize QK_ROPE, usize MAX_POS,
          bool FP8_CACHE = false>
__global__ void mla_qkv_norm_scatter(
    bf16 *__restrict__ qkv_latent, const __grid_constant__ usize qkv_stride,
    const bf16 *__restrict__ q_weight, const bf16 *__restrict__ kv_weight,
    const __grid_constant__ f32 eps, const f32 *__restrict__ inv_freq,
    const PromptParams *__restrict__ params, u8 *__restrict__ key_cache,
    const __grid_constant__ usize total_cache_layers,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ usize cache_layer) {
  constexpr usize QK = KV_LORA + QK_ROPE;
  const usize row = blockIdx.x;
  bf16 *rowq = qkv_latent + row * qkv_stride;
  bf16 *rowkv = rowq + Q_LORA;
  bf16 *rowpe = rowkv + KV_LORA;

  __shared__ f32x2 vw[Q_LORA / 2];

  rmsnorm_row_inplace<Q_LORA>(rowq, q_weight, eps, vw);
  // Barrier before reusing `vw` (and before the k_pe rope reads nothing that
  // pass 2 writes -- it is ordered after pass 2 purely by program order for
  // warp 0, but the scatter below consumes both passes' outputs).
  __syncthreads();
  rmsnorm_row_inplace<KV_LORA>(rowkv, kv_weight, eps, vw);

  // Partial RoPE on the shared key slice (single head): warp 0, one element
  // pair per lane -- identical math to rope_inplace<QK_ROPE>.
  if (threadIdx.x < 32) {
    const usize pos = params[row].position;
    for (usize i = threadIdx.x * 2; i < QK_ROPE; i += 64) {
      f32 w = inv_freq[i / 2] * (f32)pos;
      f32 wcos, wsin;
      sincos(w, &wsin, &wcos);
      f32x2 vi = __bfloat1622float2(*(bf16x2 *)&rowpe[i]);
      vi = cuCmulf(make_float2(wcos, wsin), vi);
      *(bf16x2 *)&rowpe[i] = __float22bfloat162_rn(vi);
    }
  }

  __syncthreads();

  // Scatter the latent into the paged key cache using 64-bit cache indexing.
  const usize pos = params[row].position;
  const usize slot = params[row].cache_slot;
  const u32 *__restrict__ slot_page_map =
      &page_alloc_map[slot * div_ceil(MAX_POS, PAGE_TOKENS)];
  const u64 page = slot_page_map[pos / PAGE_TOKENS];
  const usize pip = pos % PAGE_TOKENS;
  const u64 base =
      ((u64)page * total_cache_layers + cache_layer) * PAGE_TOKENS + pip;
  const usize cache_row_bytes = FP8_CACHE ? QK : QK * sizeof(bf16);
  u8 *krow = key_cache + base * cache_row_bytes;

  if constexpr (FP8_CACHE) {
    for (usize i = threadIdx.x; i < KV_LORA; i += blockDim.x)
      krow[i] = fp8_e4m3_from_bf16(rowkv[i]);
    for (usize i = threadIdx.x; i < QK_ROPE; i += blockDim.x)
      krow[KV_LORA + i] = fp8_e4m3_from_bf16(rowpe[i]);
  } else {
    for (usize i = threadIdx.x; i < KV_LORA; i += blockDim.x)
      reinterpret_cast<bf16 *>(krow)[i] = rowkv[i];
    for (usize i = threadIdx.x; i < QK_ROPE; i += blockDim.x)
      reinterpret_cast<bf16 *>(krow)[KV_LORA + i] = rowpe[i];
  }
}

template <usize QK_NOPE, usize KV_LORA, usize ROPE>
__global__ void mla_query_rope(
    bf16 *__restrict__ out, const __grid_constant__ usize out_token_stride,
    const __grid_constant__ usize out_head_stride, bf16 *__restrict__ query,
    const __grid_constant__ usize query_token_stride,
    const __grid_constant__ usize query_head_stride,
    const f32 *__restrict__ inv_freq, const PromptParams *__restrict__ params,
    const __grid_constant__ usize n) {
  const usize head = blockIdx.y;
  const usize tok0 = blockIdx.x * GHM_TOKENS_PER_BLOCK;
  const usize nt = min((usize)GHM_TOKENS_PER_BLOCK, n - tok0);
  const usize warp = threadIdx.x >> 5;
  const usize lane = threadIdx.x & 31;
  for (usize t = warp; t < nt; t += GHM_WARPS) {
    const usize token = tok0 + t;
    bf16 *src = query + token * query_token_stride +
                head * query_head_stride + QK_NOPE;
    bf16 *dst = out + token * out_token_stride + head * out_head_stride + KV_LORA;
    const usize pos = params[token].position;
    for (usize i = lane * 2; i < ROPE; i += 64) {
      f32 wcos, wsin;
      sincos(inv_freq[i / 2] * (f32)pos, &wsin, &wcos);
      f32x2 value = __bfloat1622float2(*(bf16x2 *)&src[i]);
      value = cuCmulf(make_float2(wcos, wsin), value);
      const bf16x2 rotated = __float22bfloat162_rn(value);
      *(bf16x2 *)&src[i] = rotated;
      *(bf16x2 *)&dst[i] = rotated;
    }
  }
}

// Native FP8 prefill keeps the engine's descending batch order. Rotate and
// quantize each prompt query once, retaining the intermediate BF16 rounding of
// the former rope_inplace + pack_q chain. Mixed batches still produce the
// decoded prefix's BF16 query and absorbed rotary tail in this same launch.
template <usize QK_NOPE, usize KV_LORA, usize ROPE>
__global__ void mla_prefill_fp8_query_rope(
    bf16 *__restrict__ out, bf16 *__restrict__ query,
    u8 *__restrict__ query_fp8, const f32 *__restrict__ inv_freq,
    const PromptParams *__restrict__ params,
    const __grid_constant__ usize out_stride,
    const __grid_constant__ usize query_stride,
    const __grid_constant__ usize fp8_stride,
    const __grid_constant__ usize n,
    const __grid_constant__ usize absorbed_rows) {
  constexpr usize QK = QK_NOPE + ROPE;
  constexpr usize Q_EFF = KV_LORA + ROPE;
  const usize head = blockIdx.y;
  const usize row = blockIdx.x * 8 + threadIdx.x / 32;
  const usize lane = threadIdx.x % 32;
  if (row >= n)
    return;
  bf16 *src = query + row * query_stride + head * QK;
  u8 *dst = row >= absorbed_rows
                ? query_fp8 + (row - absorbed_rows) * fp8_stride + head * QK
                : nullptr;
  if (dst) {
    for (usize col = lane; col < QK_NOPE; col += 32)
      dst[col] = fp8_e4m3_from_bf16(src[col]);
  }
  const usize position = params[row].position;
  for (usize i = lane * 2; i < ROPE; i += 64) {
    f32 wcos, wsin;
    sincos(inv_freq[i / 2] * (f32)position, &wsin, &wcos);
    f32x2 value = __bfloat1622float2(*(bf16x2 *)&src[QK_NOPE + i]);
    value = cuCmulf(make_float2(wcos, wsin), value);
    const bf16x2 rotated = __float22bfloat162_rn(value);
    if (dst) {
      dst[QK_NOPE + i] = fp8_e4m3_from_bf16(__low2bfloat16(rotated));
      dst[QK_NOPE + i + 1] = fp8_e4m3_from_bf16(__high2bfloat16(rotated));
    } else {
      *(bf16x2 *)&src[QK_NOPE + i] = rotated;
      bf16 *tail = out + row * out_stride + head * Q_EFF + KV_LORA;
      *(bf16x2 *)&tail[i] = rotated;
    }
  }
}

// Merge the `splits` partial `(m, l, o)` produced by
// `flash_attention_mla_wgmma2` for each (row, head) into the final normalized
// latent output. `WARPS` warps per (head, row) block, each owning a
// WARPS-strided subset of the splits (32-lane coalesced reads within a split,
// same access pattern as the single-warp version), combined via shared
// memory at the end.
//
// At short context most splits are "empty" (l == 0, the assigned position
// range never reached by the causal history) and skip their 512-wide partial
// read entirely -- cheap regardless of warp count. At long context EVERY
// split does real work (the full 64-way split-K fan covers real history), so
// a single warp serially reading ~64 * KV_LORA floats is latency-bound on
// just NUM_HEADS*n blocks (e.g. 8 blocks / ~132 SMs = 6% occupancy at n=1);
// spreading the splits across WARPS warps lets that many more loads be in
// flight per block (measured ~5.7x cost at ctx~9k vs ctx~100 with WARPS=1).
// Grid: x - NUM_HEADS, y - n token rows. Block: WARPS warps.
template <usize KV_LORA, usize NUM_HEADS, usize COL_SPLITS = 4>
__global__ void flash_attention_mla_reduce(
    bf16 *__restrict__ attn_out,
    const __grid_constant__ usize attn_out_stride,
    const f32 *__restrict__ partial_o, const f32 *__restrict__ partial_m,
    const f32 *__restrict__ partial_l, const __grid_constant__ usize splits,
    const __grid_constant__ f32 head_dim_rsqrt) {
  // Grid z splits the KV_LORA columns into COL_SPLITS independent slices
  // (each block reduces the SAME splits in the SAME order for its columns, so
  // the result is bit-identical to COL_SPLITS=1) -- 4x the blocks at n=1.
  constexpr usize WARPS = 8;
  constexpr usize COLS = KV_LORA / COL_SPLITS;
  constexpr usize OREG = COLS / 32;
  constexpr usize NTHREADS = WARPS * 32;

  const usize row = blockIdx.y;
  const usize head = blockIdx.x;
  const usize col_base = blockIdx.z * COLS;
  if (head >= NUM_HEADS)
    return;

  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;
  const f32 softmax_scale = head_dim_rsqrt * 1.4426950408889634f;
  const usize base = (row * NUM_HEADS + head) * splits;

  // Pass 1: block-wide max-scan (every thread strides across all splits, then
  // a warp butterfly + cross-warp shared-mem combine for the block max).
  f32 M = -1e30f;
  for (usize s = threadIdx.x; s < splits; s += NTHREADS)
    M = fmaxf(M, partial_m[base + s]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
  __shared__ f32 warp_max[WARPS];
  if (lane == 0)
    warp_max[warp] = M;
  __syncthreads();
  M = warp_max[0];
#pragma unroll
  for (usize w = 1; w < WARPS; w++)
    M = fmaxf(M, warp_max[w]);

  // Pass 2: warp `w` owns splits `w, w+WARPS, w+2*WARPS, ...`; its 32 lanes
  // cooperatively read each owned split's KV_LORA-wide row (same coalesced
  // pattern as the single-warp version).
  f32 L = 0.0f;
  f32 o[OREG];
#pragma unroll
  for (usize j = 0; j < OREG; j++)
    o[j] = 0.0f;

  for (usize s = warp; s < splits; s += WARPS) {
    // Empty splits have l == 0 exactly: they contribute nothing, so skip the
    // 512-wide partial read entirely (the dominant cost at high split counts
    // is reading zeroed partials).
    const f32 l_s = partial_l[base + s];
    if (l_s == 0.0f)
      continue;
    const f32 factor = exp2f((partial_m[base + s] - M) * softmax_scale);
    L += l_s * factor;
    const f32 *po = partial_o + (base + s) * KV_LORA + col_base;
#pragma unroll
    for (usize j = 0; j < OREG; j++)
      o[j] += po[lane + 32 * j] * factor;
  }

  // Cross-warp combine (WARPS is small; a single warp finishes the sum).
  __shared__ f32 warp_l[WARPS];
  __shared__ f32 warp_o[WARPS][OREG * 32];
  warp_l[warp] = L;
#pragma unroll
  for (usize j = 0; j < OREG; j++)
    warp_o[warp][lane + 32 * j] = o[j];
  __syncthreads();

  if (warp == 0) {
    f32 Lc = 0.0f;
    f32 oc[OREG];
#pragma unroll
    for (usize j = 0; j < OREG; j++)
      oc[j] = 0.0f;
#pragma unroll
    for (usize w = 0; w < WARPS; w++) {
      Lc += warp_l[w];
#pragma unroll
      for (usize j = 0; j < OREG; j++)
        oc[j] += warp_o[w][lane + 32 * j];
    }
    const f32 inv_l = Lc > 0.0f ? 1.0f / Lc : 0.0f;
    bf16 *oh = attn_out + row * attn_out_stride + head * KV_LORA + col_base;
#pragma unroll
    for (usize j = 0; j < OREG; j++)
      oh[lane + 32 * j] = __float2bfloat16(oc[j] * inv_l);
  }
}

template <usize HEAD_DIM, usize KV_SIZE, usize MAX_POSITION_EMBEDDINGS,
          bool DO_ROPE, bool WITH_NORM, AttentionLayerConfig CONF>
__global__ void scatter_key(const __grid_constant__ CUtensorMap key_cache,
                            bf16 *__restrict__ key,
                            const __grid_constant__ usize key_stride,
                            const f32 *__restrict__ emb,
                            const PromptParams *__restrict__ params,
                            const u32 *__restrict__ page_alloc_map,
                            const __grid_constant__ f32 rms_eps,
                            const __grid_constant__ usize cache_layer) {
  constexpr usize dim = HEAD_DIM / 2;

  usize batch = blockIdx.y;

  usize pos = params[batch].position;
  usize slot = params[batch].cache_slot;

  usize page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  __shared__ __align__(256) bf16x2 loc[KV_SIZE / 2];

  // Grid-stride over the KV_SIZE/2 packed elements. The launch caps block_x at
  // 1024, which is smaller than KV_SIZE/2 for wide (many-head) shards, so a
  // single loc[threadIdx.x] write would leave the tail of `loc` uninitialized
  // and the TMA below would store that shared-memory garbage into the KV cache
  // (matching scatter_value, which already loops).
  for (usize x = threadIdx.x; x < KV_SIZE / 2; x += blockDim.x) {
    if constexpr (DO_ROPE) {
      f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, key, key_stride,
                                                      emb, params);
      loc[x] = __float22bfloat162_rn(z);
    } else {
      loc[x] = ((bf16x2 *)(key + batch * key_stride))[x];
    }
  }

  if constexpr (DO_ROPE && WITH_NORM) {
    __syncthreads();

    constexpr usize num_heads = KV_SIZE / HEAD_DIM;

    for (usize head_idx = threadIdx.x / 32; head_idx < num_heads;
         head_idx += (KV_SIZE / 2 / 32)) {
      usize head_start = head_idx * dim;

      f32 sqr_sum = 0.0;

      for (usize i = head_start + threadIdx.x % 32; i < head_start + dim;
           i += 32) {
        f32x2 v = __bfloat1622float2(loc[i]);
        sqr_sum += v.x * v.x + v.y * v.y;
      }

      sqr_sum = warp_reduce_sum(sqr_sum);
      f32 scale = rsqrtf(sqr_sum / HEAD_DIM + rms_eps);

      for (usize i = head_start + threadIdx.x % 32; i < head_start + dim;
           i += 32) {
        f32x2 v = __bfloat1622float2(loc[i]);
        loc[i] = __float22bfloat162_rn(make_float2(v.x * scale, v.y * scale));
      }
    }
  }

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &key_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}

template <typename T, usize KV_SIZE, usize MAX_POSITION_EMBEDDINGS,
          AttentionLayerConfig CONF>
__global__ void scatter_value(const __grid_constant__ CUtensorMap value_cache,
                              const T *__restrict__ entries,
                              const __grid_constant__ usize entries_stride,
                              const PromptParams *__restrict__ params,
                              const u32 *__restrict__ page_alloc_map,
                              const __grid_constant__ usize cache_layer) {
  usize batch = blockIdx.y;

  usize pos = params[batch].position;
  usize slot = params[batch].cache_slot;

  u64 page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  __shared__ __align__(256) T loc[KV_SIZE];

  for (usize x = threadIdx.x; x < KV_SIZE; x += blockDim.x)
    loc[x] = entries[batch * entries_stride + x];

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(
        ptx::space_global, ptx::space_shared, &value_cache,
        {0, 0, pos % PAGE_TOKENS, cache_layer, page}, loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}

// Fused QK-RoPE + KV scatter. One CTA per batch row applies rotary position
// embeddings to the query (in place) and the key, optionally RMS-normalizes
// both per head, then stages the rotated key and the value into shared memory
// and writes each into its paged KV-cache slot with a TMA store. This collapses
// the previous three kernels (rope on Q, scatter_key with rope on K,
// scatter_value on V) and their inter-stream synchronization into one launch.
// Block dimensions: x - min(1024, q_len/2)
// Grid dimensions: x - 1, y - batch size
template <usize HEAD_DIM, usize Q_SIZE, usize KV_SIZE,
          usize MAX_POSITION_EMBEDDINGS, bool WITH_NORM, typename V_T,
          AttentionLayerConfig CONF>
__global__ void rope_scatter_fused(
    bf16 *__restrict__ q, const __grid_constant__ usize q_stride,
    bf16 *__restrict__ k, const __grid_constant__ usize k_stride,
    const V_T *__restrict__ v, const __grid_constant__ usize v_stride,
    const f32 *__restrict__ emb, const PromptParams *__restrict__ params,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ f32 rms_eps,
    const __grid_constant__ usize cache_layer,
    const __grid_constant__ CUtensorMap key_cache,
    const __grid_constant__ CUtensorMap value_cache) {
  constexpr usize DIM = HEAD_DIM / 2;
  constexpr usize Q_PAIRS = Q_SIZE / 2;
  constexpr usize KV_PAIRS = KV_SIZE / 2;

  const usize batch = blockIdx.y;
  const usize pos = params[batch].position;
  const usize slot = params[batch].cache_slot;
  const u64 page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  // --- Query RoPE (rotated in place, written back to `q`). ---
  for (usize x = threadIdx.x; x < Q_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, q, q_stride, emb,
                                                   params);

    if constexpr (WITH_NORM) {
      auto headtile = cg::tiled_partition<DIM>(cg::this_thread_block());

      z = __bfloat1622float2(__float22bfloat162_rn(z));
      f32 sqr_sum = z.x * z.x + z.y * z.y;
      sqr_sum = cg::reduce(headtile, sqr_sum, cg::plus<f32>());

      f32 scale = rsqrtf(sqr_sum / (f32)HEAD_DIM + rms_eps);
      z = make_float2(z.x * scale, z.y * scale);
    }

    ((bf16x2 *)(q + batch * q_stride))[x] = __float22bfloat162_rn(z);
  }

  __shared__ __align__(256) bf16x2 key_loc[KV_PAIRS];
  __shared__ __align__(256) V_T value_loc[KV_SIZE];

  // --- Key RoPE staged into shared memory. ---
  for (usize x = threadIdx.x; x < KV_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, k, k_stride, emb,
                                                    params);
    key_loc[x] = __float22bfloat162_rn(z);
  }

  // --- Value copied into shared memory. ---
  for (usize x = threadIdx.x; x < KV_SIZE; x += blockDim.x)
    value_loc[x] = v[batch * v_stride + x];

  if constexpr (WITH_NORM) {
    __syncthreads();

    constexpr usize num_heads = KV_SIZE / HEAD_DIM;
    const usize warp_count = blockDim.x / 32;

    for (usize head_idx = threadIdx.x / 32; head_idx < num_heads;
         head_idx += warp_count) {
      const usize head_start = head_idx * DIM;

      f32 sqr_sum = 0.0;
      for (usize i = head_start + threadIdx.x % 32; i < head_start + DIM;
           i += 32) {
        f32x2 vv = __bfloat1622float2(key_loc[i]);
        sqr_sum += vv.x * vv.x + vv.y * vv.y;
      }

      sqr_sum = warp_reduce_sum(sqr_sum);
      f32 scale = rsqrtf(sqr_sum / HEAD_DIM + rms_eps);

      for (usize i = head_start + threadIdx.x % 32; i < head_start + DIM;
           i += 32) {
        f32x2 vv = __bfloat1622float2(key_loc[i]);
        key_loc[i] =
            __float22bfloat162_rn(make_float2(vv.x * scale, vv.y * scale));
      }
    }
  }

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &key_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              key_loc);
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared,
                              &value_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              value_loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}

template <usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline usize logit_offset(const usize batch, const usize vocab_idx) {
  if constexpr (TP_LOGITS_COLS != VOCAB_SIZE) {
    usize shard = vocab_idx / TP_LOGITS_COLS;
    usize col = vocab_idx % TP_LOGITS_COLS;
    usize shard_stride = gridDim.y * TP_LOGITS_COLS;
    return shard * shard_stride + batch * TP_LOGITS_COLS + col;
  }

  return batch * VOCAB_SIZE + vocab_idx;
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline T read_logit(const T *__restrict__ logits, const usize batch,
                               const usize vocab_idx) {
  return logits[logit_offset<VOCAB_SIZE, TP_LOGITS_COLS>(batch, vocab_idx)];
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline void write_logit(T *__restrict__ logits, const usize batch,
                                   const usize vocab_idx, const T value) {
  logits[logit_offset<VOCAB_SIZE, TP_LOGITS_COLS>(batch, vocab_idx)] = value;
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE,
          usize TP_LOGITS_COLS>
__device__ void sample_argmax(u32 *__restrict__ tokens,
                              const T *__restrict__ logits,
                              PromptParams *__restrict__ params) {
  usize x = blockIdx.x * blockDim.x + threadIdx.x;
  usize y = blockIdx.y;

  T max_val = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, 0);
  usize max_idx = 0;

  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    T logit = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, offset);
    if (logit > max_val) {
      max_val = logit;
      max_idx = offset;
    }
  }

  max_val = block_reduce_argmax(max_val, &max_idx);

  // If part of a cluster.
  if (gridDim.x > 1) {
    cg::cluster_group g = cg::this_cluster();

    __shared__ T cluster_max;
    __shared__ usize cluster_idx;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_idx = max_idx;
    }

    g.sync();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
      for (usize rank = 0; rank < gridDim.x; rank++) {
        T other_max = *g.map_shared_rank(&cluster_max, rank);
        usize other_idx = *g.map_shared_rank(&cluster_idx, rank);

        if (other_max == max_val) {
          max_idx = min(max_idx, other_idx);
        } else if (other_max > max_val) {
          max_val = other_max;
          max_idx = other_idx;
        }
      }
    }

    g.sync();
  }

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    tokens[y] = max_idx;
    params[y].token = max_idx;
  }
}

__device__ inline u16 bf16_to_radix_key(bf16 f) {
  u16 key = *(u16 *)&f;
  return (key & 0x8000) ? ~key : key ^ 0x8000;
}

template <typename T, usize SLICE_SIZE>
__device__ void distributed_prefix_sum(T *data) {
  __shared__ T max[32];

  cg::cluster_group cluster = cg::this_cluster();

  cluster.sync();

  // Perform prefix sum on the data in place
  usize lane_id = threadIdx.x % 32;

  for (usize offset = 0; offset < SLICE_SIZE; offset += blockDim.x) {
    // Sum at the warp level
    T v = 0;

    if (offset + threadIdx.x < SLICE_SIZE)
      v = data[offset + threadIdx.x];

    for (usize i = 1; i <= 32; i *= 2) {
      T t = __shfl_up_sync(0xffffffff, v, i);
      if (lane_id >= i)
        v += t;
    }

    if (offset + threadIdx.x < SLICE_SIZE)
      data[offset + threadIdx.x] = v;

    __syncthreads();

    // Sum at the CTA level
    if (threadIdx.x < 32) {
      T v = 0;

      if (offset + lane_id * 32 + 31 < SLICE_SIZE)
        v = data[offset + lane_id * 32 + 31];

      for (usize i = 1; i <= 32; i *= 2) {
        T t = __shfl_up_sync(0xffffffff, v, i);
        if (lane_id >= i)
          v += t;
      }

      max[lane_id] = v;
    }

    __syncthreads();

    // Add CTA level max
    if (threadIdx.x >= 32 && offset + threadIdx.x < SLICE_SIZE)
      data[offset + threadIdx.x] += max[threadIdx.x / 32 - 1];

    __syncthreads();
  }

  // Sum at the slice level
  usize n_slices = (SLICE_SIZE + 1023) / blockDim.x;

  if (threadIdx.x < n_slices) {
    T v = 0;

    if ((lane_id + 1) * blockDim.x - 1 < SLICE_SIZE)
      v = data[(lane_id + 1) * blockDim.x - 1];

    u32 mask = (1 << n_slices) - 1;

    for (usize i = 1; i <= n_slices; i *= 2) {
      T t = __shfl_up_sync(mask, v, i);
      if (lane_id >= i)
        v += t;
    }

    max[lane_id] = v;
  }

  __syncthreads();

  // Add slice level max

  for (usize offset = 1; offset < n_slices; offset++) {
    if (offset * blockDim.x + threadIdx.x < SLICE_SIZE)
      data[offset * blockDim.x + threadIdx.x] += max[offset - 1];
  }

  __syncthreads();

  // Record this block's total (= prefix of the last element) for the
  // cross-block carry below. Computing it from `data[SLICE_SIZE - 1]` is
  // correct for any SLICE_SIZE, including SLICE_SIZE < blockDim and partial
  // trailing chunks, where the slice-level scan above would otherwise miss the
  // tail.
  if (threadIdx.x == 0)
    max[n_slices - 1] = data[SLICE_SIZE - 1];

  cluster.sync();

  // Add cluster level max

  for (usize c = 0; c < blockIdx.x; c++) {
    T other_max = *cluster.map_shared_rank(&max[n_slices - 1], c);

    for (usize offset = 0; offset < n_slices; offset++) {
      if (offset * blockDim.x + threadIdx.x < SLICE_SIZE)
        data[offset * blockDim.x + threadIdx.x] += other_max;
    }
  }

  cluster.sync();
}

// Because the logits are only 16-bit, we can use counting sort to sort them
// as this fits neatly into distributed shared memory and is faster (and
// stabler) than parallel radix sort.
template <usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void counting_sort(const bf16 *logits, const usize batch,
                              bf16 *sorted_logits, u32 *sorted_indices,
                              u32 *buckets) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;
  const usize BUCKET_SLICE_SIZE = (64 * 1024) / SAMPLE_CLUSTER_SIZE;

  static_assert(BUCKET_SLICE_SIZE % 32 == 0);

  cg::cluster_group cluster = cg::this_cluster();

  const usize x = blockIdx.x * blockDim.x + threadIdx.x;

  // Initialize the buckets to zero
  for (usize offset = threadIdx.x; offset < BUCKET_SLICE_SIZE;
       offset += blockDim.x)
    buckets[offset] = 0;

  cluster.sync();

  // For each possible value, count the number of occurrences in distributed
  // shared buckets
  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    u16 key = bf16_to_radix_key(
        read_logit<bf16, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset));

    u32 key_slice = key / BUCKET_SLICE_SIZE;
    u32 key_offset = key % BUCKET_SLICE_SIZE;

    atomicAdd(cluster.map_shared_rank(&buckets[key_offset], key_slice), 1);
  }

  distributed_prefix_sum<u32, BUCKET_SLICE_SIZE>(buckets);

  // Finally sort the values in distributed shared memory

  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    bf16 logit =
        read_logit<bf16, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset);
    u16 key = bf16_to_radix_key(logit);

    u32 key_slice = key / BUCKET_SLICE_SIZE;
    u32 key_offset = key % BUCKET_SLICE_SIZE;

    // Position is in reversed order (descending)
    u32 sorted_position =
        VOCAB_SIZE -
        atomicSub(cluster.map_shared_rank(&buckets[key_offset], key_slice), 1);

    u32 slice = sorted_position / SLICE_SIZE;
    u32 off = sorted_position % SLICE_SIZE;

    *cluster.map_shared_rank(&sorted_logits[off], slice) = logit;
    *cluster.map_shared_rank(&sorted_indices[off], slice) = offset;
  }

  cluster.sync();
}

// Perform softmax adjusting for temperature. We know the largest logit is the
// first one, so no need to scan for it again, hence "fast". Limit the softmax
// computations to the first `top_k` values.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__device__ inline void fast_softmax(T *sorted_logits, const f32 temperature,
                                    const u32 top_k) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  cg::cluster_group cluster = cg::this_cluster();

  f32 max = __bfloat162float(*cluster.map_shared_rank(&sorted_logits[0], 0)) /
            temperature;
  f32 prob_sum = 0.0;

  cluster.sync();

  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize off = threadIdx.x; off < SLICE_SIZE && (off + global_off < top_k);
       off += blockDim.x) {
    f32 prob = expf((__bfloat162float(sorted_logits[off]) / temperature) - max);
    prob_sum += prob;
    sorted_logits[off] = __float2bfloat16(prob);
  }

  prob_sum = cluster_reduce_sum<f32, SAMPLE_CLUSTER_SIZE>(prob_sum);

  for (usize off = threadIdx.x; off < SLICE_SIZE && (off + global_off < top_k);
       off += blockDim.x) {
    sorted_logits[off] =
        __float2bfloat16(__bfloat162float(sorted_logits[off]) / prob_sum);
  }

  __syncthreads();
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void apply_penalties(T *__restrict__ logits,
                                u32 *__restrict__ frequencies,
                                f32 presence_penalty, f32 repetition_penalty,
                                f32 frequency_penalty, const usize batch) {
  for (usize offset = blockIdx.x * blockDim.x + threadIdx.x;
       offset < VOCAB_SIZE; offset += gridDim.x * blockDim.x) {
    u32 count = frequencies[offset];

    if (count == 0) {
      continue;
    }

    f32 logit =
        read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset);

    if (logit <= 0.0)
      logit *= repetition_penalty;
    else
      logit /= repetition_penalty;

    f32 new_logit = logit - f32(count) * frequency_penalty - presence_penalty;

    write_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset,
                                               __float2bfloat16(new_logit));
  }
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE,
          usize TP_LOGITS_COLS>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void sample(u32 *__restrict__ tokens,
                                           T *__restrict__ logits,
                                           PromptParams *__restrict__ params,
                                           u32 *__restrict__ frequencies) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  static_assert(VOCAB_SIZE % SAMPLE_CLUSTER_SIZE == 0);

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, (u32)VOCAB_SIZE);

  if (params[y].skip_sampling == 1)
    return;

  if (temperature == 0.0 || top_k < 2)
    return sample_argmax<T, SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, TP_LOGITS_COLS>(
        tokens, logits, params);

  // Clamp the temperature minimal value to prevent numerical errors
  temperature = max(temperature, MIN_TEMP);

  if (params[y].use_penalties) {
    apply_penalties<T, VOCAB_SIZE, TP_LOGITS_COLS>(
        logits, &frequencies[params[y].cache_slot * VOCAB_SIZE],
        params[y].presence_penalty, params[y].repetition_penalty,
        params[y].frequency_penalty, y);

    cg::this_cluster().sync();
  }

  // Perform sort so logits are ordered from most to least probable
  counting_sort<SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, TP_LOGITS_COLS>(
      logits, y, sorted_logits, sorted_indices, buckets);

  // Perform softmax on the first top_k logits (top_k defaults to u32::MAX)
  fast_softmax<T, SAMPLE_CLUSTER_SIZE, VOCAB_SIZE>(sorted_logits, temperature,
                                                   top_k);

  // Compute accumulative distribution
  distributed_prefix_sum<T, SLICE_SIZE>(sorted_logits);

  // Finally find the largest position such that its cumulative probability <
  // top_p
  bf16 thresh = __float2bfloat16(params[y].rand * params[y].top_p);

  u32 max_idx = 0;
  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize offset = threadIdx.x;
       offset < SLICE_SIZE && (offset + global_off < top_k);
       offset += blockDim.x) {
    T prob = sorted_logits[offset];
    if (prob < thresh) {
      max_idx = offset;
    }
  }

  max_idx = cluster_reduce_max<u32, SAMPLE_CLUSTER_SIZE>(max_idx);

  if (threadIdx.x == 0 && blockIdx.x == 0) {

    u32 idx_slice = max_idx / SLICE_SIZE;
    u32 idx_offset = max_idx % SLICE_SIZE;

    u32 out_token =
        *cluster.map_shared_rank(&sorted_indices[idx_offset], idx_slice);

    tokens[y] = out_token;
    params[y].token = out_token;
  }

  cluster.sync();
}

// ---- Distributed (tensor-parallel) sampling ----
//
// To avoid an all-gather of the full logits onto rank 0, sampling is split into
// two stages. `sample_topk` runs on every TP rank over that rank's vocabulary
// shard: it applies penalties, sorts the shard and writes the local top-K
// candidates (logit + GLOBAL token id) into compact buffers. The small per-rank
// candidate lists are gathered to rank 0 and finalized by `sample_merged`. The
// merge is approximate: only the union of the per-rank top-K participates in the
// softmax / top-p nucleus, which is effectively exact for any realistic top_p.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize SHARD_COLS, usize TOP_K>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1, 1) void
sample_topk(T *__restrict__ cand_logits, u32 *__restrict__ cand_indices,
            T *__restrict__ logits, PromptParams *__restrict__ params,
            u32 *__restrict__ frequencies,
            const __grid_constant__ u32 rank_offset,
            const __grid_constant__ u32 valid_cols,
            const __grid_constant__ u32 full_vocab_size) {
  const usize SLICE_SIZE = SHARD_COLS / SAMPLE_CLUSTER_SIZE;

  static_assert(SHARD_COLS % SAMPLE_CLUSTER_SIZE == 0);
  static_assert(TOP_K <= SHARD_COLS / SAMPLE_CLUSTER_SIZE,
                "top-K must fit inside the first cluster slice");

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;
  const usize x = blockIdx.x * blockDim.x + threadIdx.x;
  const usize stride = gridDim.x * blockDim.x;

  if (params[y].skip_sampling == 1)
    return;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, valid_cols);

  // Greedy / argmax path: emit only this rank's single best token.
  if (temperature == 0.0 || top_k < 2) {
    T max_val = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, 0);
    usize max_idx = 0;

    for (usize offset = x; offset < valid_cols; offset += stride) {
      T logit = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset);
      if (logit > max_val) {
        max_val = logit;
        max_idx = offset;
      }
    }

    max_val = block_reduce_argmax(max_val, &max_idx);

    __shared__ T cluster_max;
    __shared__ usize cluster_idx;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_idx = max_idx;
    }

    cluster.sync();

    if (blockIdx.x == 0) {
      // Pad the candidate list cooperatively: a serial per-thread fill of
      // TOP_K slots dominated this path at TOP_K=512.
      for (usize i = 1 + threadIdx.x; i < TOP_K; i += blockDim.x) {
        cand_logits[y * TOP_K + i] = min_value<bf16>();
        cand_indices[y * TOP_K + i] = 0;
      }
      if (threadIdx.x == 0) {
        for (usize rank = 0; rank < gridDim.x; rank++) {
          T other_max = *cluster.map_shared_rank(&cluster_max, rank);
          usize other_idx = *cluster.map_shared_rank(&cluster_idx, rank);

          if (other_max == max_val) {
            max_idx = min(max_idx, other_idx);
          } else if (other_max > max_val) {
            max_val = other_max;
            max_idx = other_idx;
          }
        }

        cand_logits[y * TOP_K] = max_val;
        cand_indices[y * TOP_K] = rank_offset + (u32)max_idx;
      }
    }

    cluster.sync();
    return;
  }

  temperature = max(temperature, MIN_TEMP);

  // Mask padding columns (only the last rank has valid_cols < SHARD_COLS).
  for (usize offset = x; offset < SHARD_COLS; offset += stride) {
    if (offset >= valid_cols)
      logits[y * SHARD_COLS + offset] = min_value<bf16>();
  }

  // Apply penalties over the valid shard columns, indexing the replicated
  // full-vocab frequency table at this rank's global offset.
  if (params[y].use_penalties) {
    u32 *freq =
        &frequencies[params[y].cache_slot * full_vocab_size + rank_offset];
    f32 presence = params[y].presence_penalty;
    f32 repetition = params[y].repetition_penalty;
    f32 frequency = params[y].frequency_penalty;

    for (usize offset = x; offset < valid_cols; offset += stride) {
      u32 count = freq[offset];
      if (count == 0)
        continue;

      f32 logit = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset);

      if (logit <= 0.0)
        logit *= repetition;
      else
        logit /= repetition;

      f32 new_logit = logit - f32(count) * frequency - presence;
      write_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset,
                                             __float2bfloat16(new_logit));
    }
  }

  // counting_sort begins with bucket-init + cluster.sync, which also publishes
  // the masking / penalty writes above to the rest of the cluster.
  counting_sort<SAMPLE_CLUSTER_SIZE, SHARD_COLS, SHARD_COLS>(
      logits, y, sorted_logits, sorted_indices, buckets);

  // The top-K positions live entirely in the first cluster slice (block 0).
  if (blockIdx.x == 0) {
    for (usize i = threadIdx.x; i < TOP_K; i += blockDim.x) {
      cand_logits[y * TOP_K + i] = sorted_logits[i];
      cand_indices[y * TOP_K + i] = rank_offset + sorted_indices[i];
    }
  }

  cluster.sync();
}

// Stage 2 (rank 0): finalize sampling over the gathered per-rank candidate
// lists. The gathered buffers are laid out [TP, batch, TOP_K_PER_RANK], which is
// exactly the sharded addressing of `logit_offset<MERGED_N, TOP_K_PER_RANK>`, so
// the existing counting_sort / softmax / prefix-sum machinery can be reused over
// the merged candidate set. `cand_indices` carries the GLOBAL token id for each
// candidate, so the final selection is a single indirection.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize MERGED_N,
          usize TOP_K_PER_RANK>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1, 1) void
sample_merged(u32 *__restrict__ tokens, T *__restrict__ cand_logits,
              const u32 *__restrict__ cand_indices,
              PromptParams *__restrict__ params) {
  const usize SLICE_SIZE = MERGED_N / SAMPLE_CLUSTER_SIZE;

  static_assert(MERGED_N % SAMPLE_CLUSTER_SIZE == 0);

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;
  const usize x = blockIdx.x * blockDim.x + threadIdx.x;
  const usize stride = gridDim.x * blockDim.x;

  if (params[y].skip_sampling == 1)
    return;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, (u32)MERGED_N);

  // Greedy / argmax path: pick the candidate with the largest logit (ties go to
  // the smallest global token id, matching the dense argmax path).
  if (temperature == 0.0 || top_k < 2) {
    T max_val = read_logit<T, MERGED_N, TOP_K_PER_RANK>(cand_logits, y, 0);
    u32 max_token =
        cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, 0)];

    for (usize offset = x; offset < MERGED_N; offset += stride) {
      T logit = read_logit<T, MERGED_N, TOP_K_PER_RANK>(cand_logits, y, offset);
      u32 token =
          cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, offset)];

      if (logit > max_val || (logit == max_val && token < max_token)) {
        max_val = logit;
        max_token = token;
      }
    }

    usize max_idx = max_token;
    max_val = block_reduce_argmax(max_val, &max_idx);
    max_token = (u32)max_idx;

    __shared__ T cluster_max;
    __shared__ u32 cluster_token;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_token = max_token;
    }

    cluster.sync();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
      for (usize rank = 0; rank < gridDim.x; rank++) {
        T other_max = *cluster.map_shared_rank(&cluster_max, rank);
        u32 other_token = *cluster.map_shared_rank(&cluster_token, rank);

        if (other_max == max_val) {
          max_token = min(max_token, other_token);
        } else if (other_max > max_val) {
          max_val = other_max;
          max_token = other_token;
        }
      }

      tokens[y] = max_token;
      params[y].token = max_token;
    }

    cluster.sync();
    return;
  }

  temperature = max(temperature, MIN_TEMP);

  // Sort the merged candidates from most to least probable.
  counting_sort<SAMPLE_CLUSTER_SIZE, MERGED_N, TOP_K_PER_RANK>(
      cand_logits, y, sorted_logits, sorted_indices, buckets);

  fast_softmax<T, SAMPLE_CLUSTER_SIZE, MERGED_N>(sorted_logits, temperature,
                                                 top_k);

  distributed_prefix_sum<T, SLICE_SIZE>(sorted_logits);

  bf16 thresh = __float2bfloat16(params[y].rand * params[y].top_p);

  u32 max_idx = 0;
  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize offset = threadIdx.x;
       offset < SLICE_SIZE && (offset + global_off < top_k);
       offset += blockDim.x) {
    T prob = sorted_logits[offset];
    if (prob < thresh) {
      max_idx = offset + global_off;
    }
  }

  max_idx = cluster_reduce_max<u32, SAMPLE_CLUSTER_SIZE>(max_idx);

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    u32 idx_slice = max_idx / SLICE_SIZE;
    u32 idx_offset = max_idx % SLICE_SIZE;

    // The sorted index is a logical position into the merged candidate set;
    // map it back to a global token via `cand_indices`.
    u32 logical = *cluster.map_shared_rank(&sorted_indices[idx_offset], idx_slice);
    u32 out_token =
        cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, logical)];

    tokens[y] = out_token;
    params[y].token = out_token;
  }

  cluster.sync();
}

__global__ void scatter_sampled_tokens(
    PromptParams *__restrict__ params, u32 *tokens,
    const u32 *sampled_tokens, const u32 *__restrict__ sample_slots,
    const __grid_constant__ usize n) {
  const usize i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  const usize slot = sample_slots[i];
  const u32 token = sampled_tokens[i];
  tokens[slot] = token;
  params[slot].token = token;
}

// Top-1 router: per token, argmax over NUM_EXPERTS routing scores, write the
// selected expert + sigmoid scale, and accumulate the per-expert token count
// (`expert_count`) and the exclusive prefix sum of those counts
// (`expert_offsets`, i.e. each expert's start row in the shuffled buffer).
//
// Each warp handles one token (full-mask `warp_reduce_argmax`). A block grids
// over many tokens and aggregates its histogram in shared memory, so the global
// counters receive at most one `atomicAdd` per expert per block for the count
// and one for the offset -- instead of the previous ~NUM_EXPERTS global atomics
// *per token*, which serialized badly on the few (16) counters at prefill batch
// sizes. `expert_count` / `expert_offsets` are pre-zeroed by the caller.
template <usize NUM_EXPERTS>
__global__ void
router(u32 *__restrict__ expert_selection, f32 *__restrict__ expert_scale,
       u32 *__restrict__ expert_count, u32 *__restrict__ expert_offsets,
       bf16 *__restrict__ const routing_scores,
       const __grid_constant__ u32 batch_size,
       const __grid_constant__ usize score_stride) {
  constexpr u32 WARP = 32;
  const u32 lane = threadIdx.x % WARP;
  const u32 warp_id = threadIdx.x / WARP;
  const u32 warps = blockDim.x / WARP;

  __shared__ u32 s_count[NUM_EXPERTS];
  for (u32 e = threadIdx.x; e < NUM_EXPERTS; e += blockDim.x)
    s_count[e] = 0;
  __syncthreads();

  for (u32 batch = blockIdx.y * warps + warp_id; batch < batch_size;
       batch += gridDim.y * warps) {
    usize i = lane;
    bf16 score = lane < NUM_EXPERTS ? routing_scores[batch * score_stride + lane]
                                    : min_value<bf16>();

    score = warp_reduce_argmax(score, &i);

    if (lane == 0) {
      f32 scale = 1.0f / (1.0f + expf(__bfloat162float(-score)));
      expert_selection[batch] = (u32)i;
      expert_scale[batch] = scale;
      atomicAdd(&s_count[i], 1u);
    }
  }
  __syncthreads();

  // Flush this block's histogram to the global counters with a single atomic
  // per expert each. `expert_offsets[e]` accumulates the block-local exclusive
  // prefix sum, summing across all blocks to the global exclusive prefix sum.
  if (threadIdx.x < NUM_EXPERTS) {
    const u32 e = threadIdx.x;
    const u32 c = s_count[e];
    if (c != 0)
      atomicAdd(&expert_count[e], c);

    u32 prefix = 0;
    for (u32 j = 0; j < e; j++)
      prefix += s_count[j];
    if (prefix != 0)
      atomicAdd(&expert_offsets[e], prefix);
  }
}

template <usize HIDDEN_STATE_SIZE>
__global__ void shuffle_for_experts(bf16 *__restrict__ shuffled_hidden_state,
                                    u32 *__restrict__ expert_selection,
                                    u32 *__restrict__ expert_offsets,
                                    bf16 *__restrict__ const hidden_state,
                                    f32 *__restrict__ const expert_scale) {
  usize batch = blockIdx.y;

  __shared__ u32 target;

  u32 expert = expert_selection[batch];

  if (threadIdx.x == 0) {
    target = atomicAdd(&expert_offsets[expert], 1);
    expert_selection[batch] = target;
  }

  bf16 factor = expert_scale[batch];
  bf16x2 factor_x2 = __halves2bfloat162(factor, factor);

  cg::this_thread_block().sync();

  // Copy and scale using 128-bit (uint4 = 8 bf16) loads/stores: fewer memory
  // instructions and more bytes in flight per thread than the old bf16x2 path,
  // which only ran at ~half HBM bandwidth.
  constexpr usize VEC = 8;
  constexpr usize NVEC = HIDDEN_STATE_SIZE / VEC;
  const uint4 *src4 =
      reinterpret_cast<const uint4 *>(&hidden_state[batch * HIDDEN_STATE_SIZE]);
  uint4 *dst4 = reinterpret_cast<uint4 *>(
      &shuffled_hidden_state[target * HIDDEN_STATE_SIZE]);

  for (usize j = threadIdx.x; j < NVEC; j += blockDim.x) {
    uint4 v = src4[j];
    bf16x2 *p = reinterpret_cast<bf16x2 *>(&v);
    p[0] = p[0] * factor_x2;
    p[1] = p[1] * factor_x2;
    p[2] = p[2] * factor_x2;
    p[3] = p[3] * factor_x2;
    dst4[j] = v;
  }

  // Tail for HIDDEN_STATE_SIZE not divisible by 8 (none of the current MoE
  // models hit this, but keep it general).
  for (usize off = NVEC * VEC + threadIdx.x * 2; off < HIDDEN_STATE_SIZE;
       off += blockDim.x * 2)
    *(bf16x2 *)(&shuffled_hidden_state[target * HIDDEN_STATE_SIZE + off]) =
        *((bf16x2 *)&hidden_state[batch * HIDDEN_STATE_SIZE + off]) * factor_x2;
}

template <usize HIDDEN_STATE_SIZE>
__global__ void
unshuffle_and_add_for_experts(bf16 *__restrict__ hidden_state,
                              bf16 *__restrict__ const shuffled_hidden_state,
                              u32 *__restrict__ expert_selection) {
  usize batch = blockIdx.y;

  u32 source = expert_selection[batch];

  // Gather + add with 128-bit (uint4) loads/stores. The gather (scattered
  // source rows) is latency-bound, so wide per-thread loads matter most here.
  constexpr usize VEC = 8;
  constexpr usize NVEC = HIDDEN_STATE_SIZE / VEC;
  uint4 *dst4 =
      reinterpret_cast<uint4 *>(&hidden_state[batch * HIDDEN_STATE_SIZE]);
  const uint4 *src4 = reinterpret_cast<const uint4 *>(
      &shuffled_hidden_state[source * HIDDEN_STATE_SIZE]);

  for (usize j = threadIdx.x; j < NVEC; j += blockDim.x) {
    uint4 a = dst4[j];
    uint4 b = src4[j];
    bf16x2 *pa = reinterpret_cast<bf16x2 *>(&a);
    bf16x2 *pb = reinterpret_cast<bf16x2 *>(&b);
    pa[0] = pa[0] + pb[0];
    pa[1] = pa[1] + pb[1];
    pa[2] = pa[2] + pb[2];
    pa[3] = pa[3] + pb[3];
    dst4[j] = a;
  }

  for (usize off = NVEC * VEC + threadIdx.x * 2; off < HIDDEN_STATE_SIZE;
       off += blockDim.x * 2)
    *(bf16x2 *)(&hidden_state[batch * HIDDEN_STATE_SIZE + off]) +=
        *((bf16x2 *)&shuffled_hidden_state[source * HIDDEN_STATE_SIZE + off]);
}

// ===== Kimi-K2 (DeepSeek-V3) MoE routing: sigmoid scores + per-expert bias,
// top-k selection, weights normalized over the top-k and scaled. =====
__device__ __forceinline__ bool router_topk_better(f32 candidate_rank,
                                                   u32 candidate_expert,
                                                   f32 current_rank,
                                                   u32 current_expert) {
  return candidate_rank > current_rank ||
         (candidate_rank == current_rank && candidate_expert < current_expert);
}

template <usize TOP_K>
__device__ __forceinline__ void
router_insert_topk(f32 candidate_rank, f32 candidate_prob, u32 candidate_expert,
                   f32 (&top_rank_scores)[TOP_K], f32 (&top_prob_scores)[TOP_K],
                   u32 (&top_experts)[TOP_K]) {
  if (!router_topk_better(candidate_rank, candidate_expert,
                          top_rank_scores[TOP_K - 1], top_experts[TOP_K - 1]))
    return;

  usize insert = TOP_K - 1;
  while (insert > 0 && router_topk_better(candidate_rank, candidate_expert,
                                          top_rank_scores[insert - 1],
                                          top_experts[insert - 1])) {
    top_rank_scores[insert] = top_rank_scores[insert - 1];
    top_prob_scores[insert] = top_prob_scores[insert - 1];
    top_experts[insert] = top_experts[insert - 1];
    --insert;
  }

  top_rank_scores[insert] = candidate_rank;
  top_prob_scores[insert] = candidate_prob;
  top_experts[insert] = candidate_expert;
}

// Sigmoid top-k router (one block per token). Writes expert selection, scale,
// and the per-expert token count. With n_group=1, Kimi routing is a plain top-k
// over sigmoid(logit) + bias; output weights use the selected sigmoid values.
template <usize NUM_EXPERTS, usize TOP_K>
__global__ void router_sigmoid_topk(u32 *__restrict__ expert_selection,
                                    f32 *__restrict__ expert_scale,
                                    u32 *__restrict__ expert_count,
                                    bf16 *__restrict__ const routing_scores,
                                    f32 *__restrict__ const routing_bias,
                                    const __grid_constant__ f32 routing_scale,
                                    const __grid_constant__ usize score_stride) {
  static_assert(TOP_K > 0);
  static_assert(TOP_K <= NUM_EXPERTS);

  extern __shared__ __align__(16) u8 smem[];
  f32 *shared_rank_scores = reinterpret_cast<f32 *>(smem);
  f32 *shared_prob_scores = shared_rank_scores + blockDim.x * TOP_K;
  u32 *shared_experts =
      reinterpret_cast<u32 *>(shared_prob_scores + blockDim.x * TOP_K);

  constexpr usize WARP_SIZE = 32;
  usize batch = blockIdx.x;
  usize lane = threadIdx.x % WARP_SIZE;
  usize warp = threadIdx.x / WARP_SIZE;
  usize num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

  f32 top_rank_scores[TOP_K];
  f32 top_prob_scores[TOP_K];
  u32 top_experts[TOP_K];

  for (usize k = 0; k < TOP_K; ++k) {
    top_rank_scores[k] = -3.402823466e+38F;
    top_prob_scores[k] = 0.0f;
    top_experts[k] = 0xffffffffu;
  }

  for (usize expert = threadIdx.x; expert < NUM_EXPERTS; expert += blockDim.x) {
    f32 logit = __bfloat162float(routing_scores[batch * score_stride + expert]);
    f32 prob_score = 1.0f / (1.0f + expf(-logit));
    f32 rank_score = prob_score + routing_bias[expert];

    router_insert_topk(rank_score, prob_score, expert, top_rank_scores,
                       top_prob_scores, top_experts);
  }

  constexpr u32 FULL_MASK = 0xffffffffu;
  for (usize k = 0; k < TOP_K; ++k) {
    f32 best_rank = top_rank_scores[0];
    f32 best_prob = top_prob_scores[0];
    u32 best_expert = top_experts[0];
    u32 best_lane = lane;

#pragma unroll
    for (usize delta = WARP_SIZE / 2; delta > 0; delta >>= 1) {
      f32 other_rank = __shfl_down_sync(FULL_MASK, best_rank, delta);
      f32 other_prob = __shfl_down_sync(FULL_MASK, best_prob, delta);
      u32 other_expert = __shfl_down_sync(FULL_MASK, best_expert, delta);
      u32 other_lane = __shfl_down_sync(FULL_MASK, best_lane, delta);

      if (lane + delta < WARP_SIZE &&
          router_topk_better(other_rank, other_expert, best_rank, best_expert)) {
        best_rank = other_rank;
        best_prob = other_prob;
        best_expert = other_expert;
        best_lane = other_lane;
      }
    }

    best_lane = __shfl_sync(FULL_MASK, best_lane, 0);

    if (lane == 0) {
      usize warp_offset = warp * TOP_K + k;
      shared_rank_scores[warp_offset] = best_rank;
      shared_prob_scores[warp_offset] = best_prob;
      shared_experts[warp_offset] = best_expert;
    }

    if (lane == best_lane) {
      for (usize i = 0; i + 1 < TOP_K; ++i) {
        top_rank_scores[i] = top_rank_scores[i + 1];
        top_prob_scores[i] = top_prob_scores[i + 1];
        top_experts[i] = top_experts[i + 1];
      }
      top_rank_scores[TOP_K - 1] = -3.402823466e+38F;
      top_prob_scores[TOP_K - 1] = 0.0f;
      top_experts[TOP_K - 1] = 0xffffffffu;
    }
  }

  cg::this_thread_block().sync();

  if (threadIdx.x == 0) {
    for (usize k = 0; k < TOP_K; ++k) {
      top_rank_scores[k] = -3.402823466e+38F;
      top_prob_scores[k] = 0.0f;
      top_experts[k] = 0xffffffffu;
    }

    for (usize idx = 0; idx < num_warps * TOP_K; ++idx)
      router_insert_topk(shared_rank_scores[idx], shared_prob_scores[idx],
                         shared_experts[idx], top_rank_scores, top_prob_scores,
                         top_experts);

    f32 sum = 0.0f;
    for (usize k = 0; k < TOP_K; ++k)
      sum += top_prob_scores[k];

    f32 inv_sum = __fdividef(1.0f, sum);

    for (usize k = 0; k < TOP_K; ++k) {
      shared_experts[k] = top_experts[k];
      shared_prob_scores[k] = top_prob_scores[k] * inv_sum * routing_scale;
    }
  }

  cg::this_thread_block().sync();

  // One thread per selected expert writes its slot and bumps its count.
  if (threadIdx.x < TOP_K) {
    const usize k = threadIdx.x;
    const u32 expert = shared_experts[k];
    expert_selection[batch * TOP_K + k] = expert;
    expert_scale[batch * TOP_K + k] = shared_prob_scores[k];
    atomicAdd(&expert_count[expert], 1);
  }
}

// Warp-per-row sigmoid top-k for decode batches (no histogram): each lane
// owns NUM_EXPERTS/32 experts in registers and runs TOP_K rounds of
// warp-argmax (5 butterfly shuffles each). The block-wide kernel's
// per-warp merge + serial thread-0 combine costs ~9us at n=1; this is
// ~1.5-2us. Bit-identical selection: same sigmoid/bias math, same
// (rank desc, expert asc) tie-break, same normalization order.
template <usize NUM_EXPERTS, usize TOP_K, bool HISTOGRAM = false>
__global__ void router_sigmoid_topk_warp(u32 *__restrict__ expert_selection,
                                         f32 *__restrict__ expert_scale,
                                         bf16 *__restrict__ const routing_scores,
                                         f32 *__restrict__ const routing_bias,
                                         const __grid_constant__ f32 routing_scale,
                                         const __grid_constant__ usize batch_sz,
                                         u32 *__restrict__ expert_count,
                                         const __grid_constant__ usize score_stride) {
  constexpr usize EPL = (NUM_EXPERTS + 31) / 32;
  const usize row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const u32 lane = threadIdx.x & 31;
  if (row >= batch_sz)
    return;

  const bf16 *scores = routing_scores + row * score_stride;
  f32 rank[EPL];
  f32 prob[EPL];
#pragma unroll
  for (usize j = 0; j < EPL; j++) {
    const usize e = lane * EPL + j;
    const f32 logit = __bfloat162float(scores[e]);
    prob[j] = 1.0f / (1.0f + expf(-logit));
    rank[j] = prob[j] + routing_bias[e];
  }

  u32 sel_exp[TOP_K];
  f32 sel_prob[TOP_K];
#pragma unroll
  for (usize k = 0; k < TOP_K; k++) {
    // Lane-local best remaining (rank desc, then expert id asc).
    f32 br = -3.402823466e+38F;
    f32 bp = 0.0f;
    u32 be = 0xffffffffu;
#pragma unroll
    for (usize j = 0; j < EPL; j++) {
      const u32 e = lane * EPL + j;
      if (rank[j] > br || (rank[j] == br && e < be)) {
        br = rank[j];
        bp = prob[j];
        be = e;
      }
    }
#pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
      const f32 o_r = __shfl_xor_sync(0xffffffffu, br, off);
      const f32 o_p = __shfl_xor_sync(0xffffffffu, bp, off);
      const u32 o_e = __shfl_xor_sync(0xffffffffu, be, off);
      if (o_r > br || (o_r == br && o_e < be)) {
        br = o_r;
        bp = o_p;
        be = o_e;
      }
    }
    sel_exp[k] = be;
    sel_prob[k] = bp;
    // Winner lane invalidates its entry (compile-time unrolled compare:
    // dynamic register indexing would demote rank[] to local memory).
#pragma unroll
    for (usize j = 0; j < EPL; j++)
      if (lane * EPL + j == be)
        rank[j] = -3.402823466e+38F;
  }

  f32 sum = 0.0f;
#pragma unroll
  for (usize k = 0; k < TOP_K; k++)
    sum += sel_prob[k];
  const f32 inv_sum = __fdividef(1.0f, sum);

  // One lane per selected expert writes its slot (unrolled compare: no
  // dynamic register indexing).
#pragma unroll
  for (usize k = 0; k < TOP_K; k++) {
    if (lane == k) {
      expert_selection[row * TOP_K + k] = sel_exp[k];
      expert_scale[row * TOP_K + k] = sel_prob[k] * inv_sum * routing_scale;
    }
  }
  // HISTOGRAM: bump per-expert counts; expert_count_prefix_sum turns them
  // into the shuffle's begin offsets (replaces the block kernel's serial
  // thread-0 merge + prefix atomics in the grouped decode path).
  if constexpr (HISTOGRAM) {
#pragma unroll
    for (usize k = 0; k < TOP_K; k++)
      if (lane == k)
        atomicAdd(&expert_count[sel_exp[k]], 1);
  }
}

// Inclusive count/chunk scan using warp shuffles and two CTA barriers.
// Every lane participates, including the zero-padded expert tail.
template <usize WARPS>
__device__ __forceinline__ void expert_prefix_warp_scan(
    u32 count, u32 chunks, u32 &end, u32 &chunk_end, u32 &total_chunks) {
  static_assert(WARPS >= 1 && WARPS <= 32, "one CTA of scan warps");
  __shared__ u32 warp_counts[WARPS];
  __shared__ u32 warp_chunks[WARPS];
  const usize lane = threadIdx.x & 31;
  const usize warp = threadIdx.x >> 5;
#pragma unroll
  for (u32 off = 1; off < 32; off <<= 1) {
    const u32 other_count = __shfl_up_sync(0xffffffffu, count, off);
    const u32 other_chunks = __shfl_up_sync(0xffffffffu, chunks, off);
    if (lane >= off) {
      count += other_count;
      chunks += other_chunks;
    }
  }
  if (lane == 31) {
    warp_counts[warp] = count;
    warp_chunks[warp] = chunks;
  }
  __syncthreads();
  if (warp == 0) {
    u32 sum = lane < WARPS ? warp_counts[lane] : 0;
    u32 chunk_sum = lane < WARPS ? warp_chunks[lane] : 0;
#pragma unroll
    for (u32 off = 1; off < 32; off <<= 1) {
      const u32 other_sum = __shfl_up_sync(0xffffffffu, sum, off);
      const u32 other_chunks = __shfl_up_sync(0xffffffffu, chunk_sum, off);
      if (lane >= off) {
        sum += other_sum;
        chunk_sum += other_chunks;
      }
    }
    if (lane < WARPS) {
      warp_counts[lane] = sum;
      warp_chunks[lane] = chunk_sum;
    }
  }
  __syncthreads();
  end = count + (warp == 0 ? 0 : warp_counts[warp - 1]);
  chunk_end = chunks + (warp == 0 ? 0 : warp_chunks[warp - 1]);
  total_chunks = warp_chunks[WARPS - 1];
}

// Zero the per-expert count histogram before router_count's atomics accrue
// into it. A tiny SM-side kernel instead of cudaMemsetAsync: captured as a
// graph MEMSET node, the memset runs on the copy engine and the compute
// engine idles waiting for it to reach its turn in that engine's own queue --
// measured 100+us of real per-rank idle time in the replayed decode graph
// (variable per rank, a major contributor to collective arrival skew), vastly
// more than the actual 1.5KB transfer. A kernel on the SAME stream stays on
// the compute engine, so it is just another graph node in this stream's
// dependency chain -- no cross-engine wait.
template <usize NUM_EXPERTS>
__global__ void clear_expert_count(u32 *__restrict__ expert_count) {
  const usize tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < NUM_EXPERTS) expert_count[tid] = 0;
}

template <usize NUM_EXPERTS>
__global__ void expert_count_prefix_sum(u32 *__restrict__ expert_offsets,
                                        const u32 *__restrict__ expert_count) {
  __shared__ u32 scan[NUM_EXPERTS];

  usize tid = threadIdx.x;
  if (tid < NUM_EXPERTS)
    scan[tid] = expert_count[tid];
  cg::this_thread_block().sync();

  for (usize stride = 1; stride < NUM_EXPERTS; stride <<= 1) {
    u32 v = 0;
    if (tid >= stride && tid < NUM_EXPERTS)
      v = scan[tid - stride];
    cg::this_thread_block().sync();
    if (tid < NUM_EXPERTS)
      scan[tid] += v;
    cg::this_thread_block().sync();
  }

  if (tid < NUM_EXPERTS)
    expert_offsets[tid] = tid == 0 ? 0 : scan[tid - 1];
}

// Build the compact map from raw warp-router selections. The histogram is
// initialized and accumulated in shared memory here, so the preceding router
// can retain its multi-CTA parallelism without a clear node or global atomics.
template <usize NUM_EXPERTS, usize TOP_K>
__global__ void expert_compact_selection_map(
    u32 *__restrict__ expert_offsets, u32 *__restrict__ expert_count,
    u32 *__restrict__ expert_selection, u32 *__restrict__ row_experts,
    u32 *__restrict__ row_sources, const __grid_constant__ usize routed) {
  static_assert(NUM_EXPERTS <= 512 && NUM_EXPERTS < 4096,
                "one histogram lane per expert and 12-bit packed expert IDs");
  __shared__ u32 counts[NUM_EXPERTS];
  const usize tid = threadIdx.x;
  if (tid < NUM_EXPERTS)
    counts[tid] = 0;
  __syncthreads();
  for (usize pair = tid; pair < routed; pair += 512)
    atomicAdd(&counts[expert_selection[pair]], 1);
  __syncthreads();
  const u32 count = tid < NUM_EXPERTS ? counts[tid] : 0;
  const u32 chunks = div_ceil(count, (u32)16);
  u32 end, chunk_end, total_chunks;
  expert_prefix_warp_scan<16>(count, chunks, end, chunk_end, total_chunks);
  if (tid < NUM_EXPERTS) {
    expert_count[tid] = count;
    const usize begin = end - count;
    expert_offsets[tid] = begin;
    const usize chunk_begin = chunk_end - chunks;
    for (usize row = 0; row < count; row += 16) {
      const u32 rows = min(count - row, (usize)16);
      row_experts[chunk_begin + row / 16] =
          (begin + row) | (tid << 16) | ((rows - 1) << 28);
    }
  }
  const usize capacity = min(routed, (usize)NUM_EXPERTS +
                                       (routed > NUM_EXPERTS
                                            ? (routed - NUM_EXPERTS) / 16
                                            : 0));
  for (usize task = total_chunks + tid; task < capacity; task += 512)
    row_experts[task] = 0xffffffffu;
  __syncthreads();
  for (usize pair = tid; pair < routed; pair += 512) {
    const u32 expert = expert_selection[pair];
    const u32 target = atomicAdd(&expert_offsets[expert], 1);
    expert_selection[pair] = target;
    row_sources[target] = pair / TOP_K;
  }
}

// Prefix scan + mapping-only dispatch in one block/graph node for the Marlin
// gather path. The first NUM_EXPERTS threads scan counts into begin offsets;
// after the block barrier, one thread per routed pair claims its grouped row
// and records the source token. Atomic target assignment matches the separate
// map kernel; every downstream operation remains keyed through that mapping.
template <usize NUM_EXPERTS, usize TOP_K, bool COMPACT_CHUNKS = false>
__global__ void expert_count_prefix_map(
    u32 *__restrict__ expert_offsets, const u32 *__restrict__ expert_count,
    u32 *__restrict__ expert_selection, u32 *__restrict__ row_experts,
    u32 *__restrict__ row_sources, const __grid_constant__ usize routed) {
  static_assert(!COMPACT_CHUNKS || NUM_EXPERTS < 4096,
                "compact chunk tasks store 12-bit expert IDs");
  __shared__ u32 scan[NUM_EXPERTS];
  __shared__ u32 chunk_scan[NUM_EXPERTS];
  const usize tid = threadIdx.x;
  const u32 count = tid < NUM_EXPERTS ? expert_count[tid] : 0;
  if (tid < NUM_EXPERTS) {
    scan[tid] = count;
    if constexpr (COMPACT_CHUNKS)
      chunk_scan[tid] = div_ceil(count, (u32)16);
  }
  __syncthreads();
  for (usize stride = 1; stride < NUM_EXPERTS; stride <<= 1) {
    u32 v = 0, chunks = 0;
    if (tid >= stride && tid < NUM_EXPERTS) {
      v = scan[tid - stride];
      if constexpr (COMPACT_CHUNKS)
        chunks = chunk_scan[tid - stride];
    }
    __syncthreads();
    if (tid < NUM_EXPERTS) {
      scan[tid] += v;
      if constexpr (COMPACT_CHUNKS)
        chunk_scan[tid] += chunks;
    }
    __syncthreads();
  }
  if (tid < NUM_EXPERTS) {
    const usize begin = tid == 0 ? 0 : scan[tid - 1];
    expert_offsets[tid] = begin;
    if constexpr (COMPACT_CHUNKS) {
      const usize chunk_begin = tid == 0 ? 0 : chunk_scan[tid - 1];
      for (usize row = 0; row < count; row += 16) {
        const u32 rows = min(count - row, (usize)16);
        row_experts[chunk_begin + row / 16] =
            (begin + row) | (tid << 16) | ((rows - 1) << 28);
      }
    }
  }
  if constexpr (COMPACT_CHUNKS) {
    // At most E first chunks, plus one additional chunk per 16 remaining
    // routed rows. Initialize every unused task on every graph replay.
    const usize capacity = min(routed, (usize)NUM_EXPERTS +
                                          (routed > NUM_EXPERTS
                                               ? (routed - NUM_EXPERTS) / 16
                                               : 0));
    for (usize task = chunk_scan[NUM_EXPERTS - 1] + tid; task < capacity;
         task += blockDim.x)
      row_experts[task] = 0xffffffffu;
  }
  __syncthreads();
  for (usize pair = tid; pair < routed; pair += blockDim.x) {
    const u32 expert = expert_selection[pair];
    const u32 target = atomicAdd(&expert_offsets[expert], 1);
    expert_selection[pair] = target;
    if constexpr (!COMPACT_CHUNKS)
      row_experts[target] = expert;
    row_sources[target] = pair / TOP_K;
  }
}

template <usize NUM_EXPERTS, usize TOP_K>
__global__ void expert_sort_map_32(
    u32 *__restrict__ expert_count, u32 *__restrict__ expert_offsets,
    u32 *__restrict__ expert_selection, u32 *__restrict__ row_experts,
    u32 *__restrict__ row_sources,
    const __grid_constant__ usize routed) {
  const u32 tid = threadIdx.x;
  if (tid < NUM_EXPERTS) {
    expert_count[tid] = 0;
    expert_offsets[tid] = 0;
  }
  __syncthreads();

  if (tid >= 32)
    return;
  const u32 lane = tid;
  u32 key = lane < routed ? expert_selection[lane] : 0xffffffffu;
  u32 pair = lane;
#pragma unroll
  for (u32 size = 2; size <= 32; size <<= 1) {
#pragma unroll
    for (u32 stride = size >> 1; stride > 0; stride >>= 1) {
      const u32 other_key = __shfl_xor_sync(0xffffffffu, key, stride);
      const u32 other_pair = __shfl_xor_sync(0xffffffffu, pair, stride);
      const bool other_less =
          other_key < key || (other_key == key && other_pair < pair);
      const u32 low_key = other_less ? other_key : key;
      const u32 low_pair = other_less ? other_pair : pair;
      const u32 high_key = other_less ? key : other_key;
      const u32 high_pair = other_less ? pair : other_pair;
      const bool ascending = (lane & size) == 0;
      const bool take_low = ((lane & stride) == 0) == ascending;
      key = take_low ? low_key : high_key;
      pair = take_low ? low_pair : high_pair;
    }
  }

  const u32 active = __ballot_sync(0xffffffffu, lane < routed);
  if (lane < routed) {
    row_experts[lane] = key;
    row_sources[lane] = pair / TOP_K;
    expert_selection[pair] = lane;
    const u32 peers = __match_any_sync(active, key);
    const u32 leader = __ffs(peers) - 1;
    if (lane == leader) {
      const u32 count = __popc(peers);
      expert_count[key] = count;
      expert_offsets[key] = leader + count;
    }
  }
}

// Top-k shuffle: one block per routed (token, k) pair (grid.y = batch * TOP_K).
// Advances `expert_offsets[expert]` as a cursor to claim a row in the shuffled
// buffer, overwrites `expert_selection[routed_batch]` with that row (so the
// unshuffle can read it back), and copies the token's hidden state there. Also
// records `row_experts[target] = expert`, the inverse map the decode GEMVs use
// to look up each shuffled row's expert without an O(N_EXPERTS) scan.
template <usize HIDDEN_STATE_SIZE, usize TOP_K>
__global__ void
shuffle_for_experts_topk(bf16 *__restrict__ shuffled_hidden_state,
                         u32 *__restrict__ expert_selection,
                         u32 *__restrict__ expert_offsets,
                         bf16 *__restrict__ const hidden_state,
                         u32 *__restrict__ row_experts) {
  static_assert(TOP_K > 0);

  // Routed (token, k) pair index. Indexed on `blockIdx.x` (max 2^31-1) rather
  // than `blockIdx.y` (max 65535): `batch_sz * TOP_K` overflows the y-dimension
  // limit at large chunks (e.g. 8192 tokens * top_k 8 = 65536 > 65535).
  usize routed_batch = blockIdx.x;
  usize batch = routed_batch / TOP_K;

  __shared__ u32 target;

  if (threadIdx.x == 0) {
    u32 expert = expert_selection[routed_batch];
    target = atomicAdd(&expert_offsets[expert], 1);
    expert_selection[routed_batch] = target;
    row_experts[target] = expert;
  }

  cg::this_thread_block().sync();

  constexpr usize VEC = 8;
  constexpr usize NVEC = HIDDEN_STATE_SIZE / VEC;
  const uint4 *src4 =
      reinterpret_cast<const uint4 *>(&hidden_state[batch * HIDDEN_STATE_SIZE]);
  uint4 *dst4 = reinterpret_cast<uint4 *>(
      &shuffled_hidden_state[target * HIDDEN_STATE_SIZE]);

  for (usize j = threadIdx.x; j < NVEC; j += blockDim.x)
    dst4[j] = src4[j];

  for (usize off = NVEC * VEC + threadIdx.x * 2; off < HIDDEN_STATE_SIZE;
       off += blockDim.x * 2)
    *(bf16x2 *)(&shuffled_hidden_state[target * HIDDEN_STATE_SIZE + off]) =
        *((bf16x2 *)&hidden_state[batch * HIDDEN_STATE_SIZE + off]);
}

// Top-k unshuffle: one block per token (grid.x = batch). Sums the token's TOP_K
// expert outputs (each weighted by its routed scale) into `hidden_state`.
// One block per (token, 1024-col tile): at decode batch sizes the
// one-block-per-token version leaves most SMs idle (64 blocks on 132 SMs).
template <usize HIDDEN_STATE_SIZE, usize TOP_K>
__global__ void unshuffle_and_add_for_experts_topk(
    bf16 *__restrict__ hidden_state,
    bf16 *__restrict__ const shuffled_hidden_state,
    u32 *__restrict__ expert_selection, f32 *__restrict__ const expert_scale) {
  static_assert(TOP_K > 0);
  constexpr usize TILE = 1024; // bf16 columns per block (16B-aligned)

  const usize batch = blockIdx.y;
  const usize c0 = blockIdx.x * TILE;
  const usize cols = min((usize)TILE, (usize)HIDDEN_STATE_SIZE - c0);

  __shared__ u32 sources[TOP_K];
  __shared__ bf16x2 scales[TOP_K];

  if (threadIdx.x < TOP_K) {
    usize routed_batch = batch * TOP_K + threadIdx.x;
    sources[threadIdx.x] = expert_selection[routed_batch];
    bf16 scale = __float2bfloat16_rn(expert_scale[routed_batch]);
    scales[threadIdx.x] = __halves2bfloat162(scale, scale);
  }

  cg::this_thread_block().sync();

  constexpr usize VEC = 8;
  const usize nvec = cols / VEC;
  uint4 *dst4 = reinterpret_cast<uint4 *>(
      &hidden_state[batch * HIDDEN_STATE_SIZE + c0]);

  for (usize j = threadIdx.x; j < nvec; j += blockDim.x) {
    uint4 acc = dst4[j];
    bf16x2 *pacc = reinterpret_cast<bf16x2 *>(&acc);
#pragma unroll
    for (usize k = 0; k < TOP_K; ++k) {
      const uint4 *src4 = reinterpret_cast<const uint4 *>(
          &shuffled_hidden_state[sources[k] * HIDDEN_STATE_SIZE + c0]);
      uint4 v = src4[j];
      bf16x2 *pv = reinterpret_cast<bf16x2 *>(&v);
      pacc[0] += pv[0] * scales[k];
      pacc[1] += pv[1] * scales[k];
      pacc[2] += pv[2] * scales[k];
      pacc[3] += pv[3] * scales[k];
    }
    dst4[j] = acc;
  }

  for (usize off = nvec * VEC + threadIdx.x * 2; off < cols;
       off += blockDim.x * 2) {
    bf16x2 acc =
        *((bf16x2 *)&hidden_state[batch * HIDDEN_STATE_SIZE + c0 + off]);
#pragma unroll
    for (usize k = 0; k < TOP_K; ++k)
      acc += *((bf16x2 *)&shuffled_hidden_state[sources[k] *
                                                    HIDDEN_STATE_SIZE +
                                                c0 + off]) *
             scales[k];

    *(bf16x2 *)(&hidden_state[batch * HIDDEN_STATE_SIZE + c0 + off]) = acc;
  }
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void test_sort(T *__restrict__ logits,
                                              u32 *__restrict__ indices) {

  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  // u32 arrays first (4-byte aligned from the 256-aligned base), bf16 last, so
  // an odd SLICE_SIZE cannot misalign the u32 accesses.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  static_assert(VOCAB_SIZE % SAMPLE_CLUSTER_SIZE == 0);

  counting_sort<SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, VOCAB_SIZE>(
      logits, 0, sorted_logits, sorted_indices, buckets);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    logits[blockIdx.x * SLICE_SIZE + off] = sorted_logits[off];
  }

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    indices[blockIdx.x * SLICE_SIZE + off] = sorted_indices[off];
  }

  cg::this_cluster().sync();
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void test_prefix_sum(T *__restrict__ logits) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  extern __shared__ __align__(256) u8 smem[];
  T *local_logits = reinterpret_cast<T *>(smem);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    local_logits[off] = logits[blockIdx.x * SLICE_SIZE + off];
  }

  cg::this_cluster().sync();

  distributed_prefix_sum<T, SLICE_SIZE>(local_logits);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    logits[blockIdx.x * SLICE_SIZE + off] = local_logits[off];
  }

  cg::this_cluster().sync();
}
