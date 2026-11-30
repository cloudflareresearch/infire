#pragma once

// Shared tile types and online-softmax helpers for the Infire-native SM90a
// direct MLA prefill kernel.

using Fa3ExactQChunk =
    SharedMemoryTile<bf16, 64, 64, Swizzle::Swizzle128B, Majority::K>;
using Fa3ExactKChunk =
    SharedMemoryTile<bf16, 64, 128, Swizzle::Swizzle128B, Majority::K>;
using Fa3ExactVChunk =
    SharedMemoryTile<bf16, 64, 128, Swizzle::Swizzle128B, Majority::MN>;
using Fa3ExactQ = Fa3SharedBf16Tile<Majority::K, 64, 192>;
using Fa3ExactK = Fa3SharedBf16Tile<Majority::K, 128, 192>;
using Fa3ExactV = Fa3SharedBf16Tile<Majority::MN, 128, 128>;
__device__ __forceinline__ void fa3_exact_rescale(
    Fa3CFragmentF32<128> &output, f32 correction0, f32 correction1) {
  auto &rows = *reinterpret_cast<f32(*)[16][4]>(output.data);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    rows[fragment][0] *= correction0;
    rows[fragment][1] *= correction0;
    rows[fragment][2] *= correction1;
    rows[fragment][3] *= correction1;
  }
}

__device__ __forceinline__ void fa3_exact_rescale_spill(
    f32 *spill, usize tid, f32 correction0, f32 correction1) {
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    spill[(4 * fragment) * 128 + tid] *= correction0;
    spill[(4 * fragment + 1) * 128 + tid] *= correction0;
    spill[(4 * fragment + 2) * 128 + tid] *= correction1;
    spill[(4 * fragment + 3) * 128 + tid] *= correction1;
  }
}

__device__ __forceinline__ void fa3_exact_store_fp8_output(
    Fa3CFragmentF32<128> &output, f32 *spill, usize tid) {
#pragma unroll
  for (usize reg = 0; reg < 64; reg++) {
    spill[reg * 128 + tid] = output.data[reg];
    output.data[reg] = 0.0f;
  }
}

__device__ __forceinline__ void fa3_exact_flush_fp8_output(
    Fa3CFragmentF32<128> &output, f32 *spill, usize tid) {
#pragma unroll
  for (usize reg = 0; reg < 64; reg++) {
    spill[reg * 128 + tid] += output.data[reg];
    output.data[reg] = 0.0f;
  }
}

__device__ __forceinline__ void fa3_exact_merge_fp8_output(
    Fa3CFragmentF32<128> &output, const f32 *spill, usize tid) {
#pragma unroll
  for (usize reg = 0; reg < 64; reg++)
    output.data[reg] += spill[reg * 128 + tid];
}

// ---------------------------------------------------------------------------
// fa3_native_exact_direct_192_128 -- instruction-driven variant that reads
// the MLA up-projection GEMM outputs DIRECTLY, eliminating the entire
// dense-k/scatter/pack/unpack materialization pipeline:
//   * Grid = (num_instructions, kv_heads), one CTA per `PrefillInstruction`
//     (pair index on x, the fastest-varying, so consecutively dispatched CTAs
//     share one slot's K/V stream in L2 -- the kernel is DRAM-bound at long
//     context).
//   * Q is read directly from the batch-ordered `queries` tensor via
//     `PrefillInstruction::batch_pos` (no packing into a dense buffer).
//   * K is read DENSE from the up-projection outputs `k_nope_g`
//     `[total, heads, 128]` (per-head nope part) plus `k_pe_g`
//     `[total, 64]` (the MQA rope part, broadcast to every head): K tile
//     columns [0,128) = k_nope, [128,192) = k_pe -- exactly the interleave
//     `dense_interleave_mla_k` would have produced, read in place.
//   * V is read DENSE from `v_g` `[total, heads, 128]`.
//   * Each slot's full attended history occupies one contiguous row range of
//     the packed GEMM outputs (`[base, base + history)` where base sums the
//     histories of slots whose FIRST instruction in `params` precedes this
//     CTA's; the representative instruction carries the slot's full
//     cache_len -- the same packing rule the gather/pack kernels use).
//   * O is written directly to `o_head` via a length-indexed
//     `PretiledTmaMap` (no unpacking).
//   * Buffer row `r` (0-indexed within this instruction's 64-row tile) holds
//     sequence position `cache_len - 1 - r` -- the reversed-per-block
//     convention the host already arranges `queries` in for the existing
//     paged kernels -- so the causal upper bound is `cache_len - r`.
//   * TWO consumer warpgroups per CTA (the dense kernel's warpgroup-level
//     ILP), cooperating on a PAIR of consecutive instructions (cooperative-M):
//     warpgroup `w` owns instruction `i_w`'s 64 rows and both stream the SAME
//     shared K/V ring, halving K/V traffic per query page. Pairing is gated on
//     a RUNTIME cache-slot check with an idempotent-duplication fallback, so
//     multi-slot batches are handled correctly -- see the kernel body for the
//     exact scheme.
// Reuses the same overlap-optimized SS/RS WGMMA mainloop (fused softmax,
// two-stage TMA pipeline).
// ---------------------------------------------------------------------------

// Plain (Swizzle::None) K-major output tile: no swizzle needed since it is
// only ever staged for a TMA store, never consumed by a subsequent WGMMA.
using Fa3ExactPagedOutput =
    SharedMemoryTile<bf16, 128, 64, Swizzle::None, Majority::K>;

// Keep each warpgroup's output within its OWN query tile. A union of
// query[2] and output[2] is not equivalent: Q occupies 64*192 bf16 per
// warpgroup, while O occupies only 64*128. With array-wide aliasing, writing
// output[1] would overwrite the end of query[0] while its QK WGMMAs might
// still be reading it.
struct Fa3ExactPagedQueryOutput {
  union {
    Fa3ExactQ query;
    Fa3ExactPagedOutput output;
  };
};
static_assert(sizeof(Fa3ExactPagedQueryOutput) == sizeof(Fa3ExactQ));

struct Fa3ExactPagedShared {
  Fa3ExactPagedQueryOutput query_output[2];
  // Combined 128-row K/V ring shared by BOTH consumer warpgroups
  // (cooperative-M):
  // every stage is consumed and released by both, hence <2, 2>.
  Fa3ExactK key[2];
  Fa3ExactV value[2];
  Fa3KvPipeline<2, 2> kv_pipeline;
  Barrier query_ready;
};

// Mask + online softmax over one 64x128 score tile for the paged/instruction
// kernel. Buffer row `r` holds sequence position `cache_len - 1 - r` (the
// reversed-per-block convention shared with `do_attention`), so the causal
// upper bound is `cache_len - r`, not `position + r + 1`; and there is no
// separate q_len/k_len bound since `cache_len` already is the whole
// instruction's valid key count (any out-of-range key from a page-pair's
// unmapped second half, see below, is `>= cache_len` and so already masked by
// `key < upper` regardless of row).
template <bool MASKED>
__device__ __forceinline__ void fa3_exact_score_softmax_paged(
    Fa3CFragmentF32<128> &score, Fa3AFragmentBf16<128> &probability,
    usize key_start, usize cache_len, f32 scale_log2, f32 &row_max0,
    f32 &row_max1, f32 &row_sum0, f32 &row_sum1, f32 &correction0,
    f32 &correction1) {
  usize tid = threadIdx.x % 128;
  usize warp = tid / 32;
  usize lane = tid % 32;
  usize row0 = 16 * warp + lane / 4;
  usize row1 = row0 + 8;
  usize key_lane = 2 * (lane % 4);
  auto &scores = *reinterpret_cast<f32(*)[16][4]>(score.data);
  f32 tile_max0 = (-1.0f / 0.0f);
  f32 tile_max1 = (-1.0f / 0.0f);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    if constexpr (MASKED) {
      usize key = key_start + 8 * fragment + key_lane;
      usize upper0 = cache_len - row0;
      usize upper1 = cache_len - row1;
      f32 s00 = key < upper0 ? scores[fragment][0] : (-1.0f / 0.0f);
      f32 s01 = key + 1 < upper0 ? scores[fragment][1] : (-1.0f / 0.0f);
      f32 s10 = key < upper1 ? scores[fragment][2] : (-1.0f / 0.0f);
      f32 s11 = key + 1 < upper1 ? scores[fragment][3] : (-1.0f / 0.0f);
      scores[fragment][0] = s00;
      scores[fragment][1] = s01;
      scores[fragment][2] = s10;
      scores[fragment][3] = s11;
      tile_max0 = fmaxf(tile_max0, fmaxf(s00, s01));
      tile_max1 = fmaxf(tile_max1, fmaxf(s10, s11));
    } else {
      tile_max0 =
          fmaxf(tile_max0, fmaxf(scores[fragment][0], scores[fragment][1]));
      tile_max1 =
          fmaxf(tile_max1, fmaxf(scores[fragment][2], scores[fragment][3]));
    }
  }
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 1));
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 2));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 1));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 2));
  f32 new_max0 = fmaxf(row_max0, tile_max0);
  f32 new_max1 = fmaxf(row_max1, tile_max1);
  correction0 = row_max0 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max0 - new_max0) * scale_log2);
  correction1 = row_max1 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max1 - new_max1) * scale_log2);
  row_max0 = new_max0;
  row_max1 = new_max1;
  f32 tile_sum0 = 0.0f;
  f32 tile_sum1 = 0.0f;
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    f32 p00, p01, p10, p11;
    if constexpr (MASKED) {
      p00 = scores[fragment][0] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][0] - row_max0) * scale_log2);
      p01 = scores[fragment][1] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][1] - row_max0) * scale_log2);
      p10 = scores[fragment][2] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][2] - row_max1) * scale_log2);
      p11 = scores[fragment][3] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][3] - row_max1) * scale_log2);
    } else {
      p00 = exp2_approx((scores[fragment][0] - row_max0) * scale_log2);
      p01 = exp2_approx((scores[fragment][1] - row_max0) * scale_log2);
      p10 = exp2_approx((scores[fragment][2] - row_max1) * scale_log2);
      p11 = exp2_approx((scores[fragment][3] - row_max1) * scale_log2);
    }
    tile_sum0 += p00 + p01;
    tile_sum1 += p10 + p11;
    probability.data[4 * fragment] = (bf16)p00;
    probability.data[4 * fragment + 1] = (bf16)p01;
    probability.data[4 * fragment + 2] = (bf16)p10;
    probability.data[4 * fragment + 3] = (bf16)p11;
  }
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 1);
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 2);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 1);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 2);
  row_sum0 = row_sum0 * correction0 + tile_sum0;
  row_sum1 = row_sum1 * correction1 + tile_sum1;
}

template <usize MN> struct Fa3ExactFp8Sw64Layout {
  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    const usize offset = (mn % 8) * 64 + (k % 64) + (mn / 8) * 512 +
                         (k / 64) * MN * 64;
    return offset ^ ((offset & 0x180) >> 3);
  }
  __device__ static u64 descriptor(u8 *data, usize k_offset = 0) {
    data += physical_offset(0, k_offset);
    const u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(16) << 16;
    descriptor |= matrix_descriptor_encode(512) << 32;
    descriptor |= 2llu << 62;
    return descriptor;
  }
  __device__ static constexpr u64 descriptor_step(usize k_offset) {
    return matrix_descriptor_encode(physical_offset(0, k_offset));
  }
};

using Fa3ExactFp8QChunk =
    SharedMemoryTile<u8, 64, 64, Swizzle::Swizzle64B, Majority::K>;
using Fa3ExactFp8KChunk =
    SharedMemoryTile<u8, 64, 128, Swizzle::Swizzle64B, Majority::K>;
using Fa3ExactFp8VChunk =
    SharedMemoryTile<u8, 64, 128, Swizzle::Swizzle64B, Majority::K>;

struct Fa3ExactFp8Q {
  alignas(1024) u8 data[64 * 192];
  using Layout = Fa3ExactFp8Sw64Layout<64>;
  __device__ u64 descriptor(usize k) { return Layout::descriptor(data, k); }
};

struct Fa3ExactFp8K {
  alignas(1024) u8 data[128 * 192];
  using Layout = Fa3ExactFp8Sw64Layout<128>;
  __device__ u64 descriptor(usize k) { return Layout::descriptor(data, k); }
};

struct Fa3ExactFp8V {
  alignas(1024) u8 source[128 * 128];
  alignas(1024) u8 transposed[128 * 128];
  using Layout = Fa3ExactFp8Sw64Layout<128>;
  __device__ u64 descriptor(usize k) {
    return Layout::descriptor(transposed, k);
  }
};

template <usize MN> struct Fa3ExactFp8Sw128Layout {
  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    const usize offset = (mn % 8) * 128 + (k % 128) + (mn / 8) * 1024 +
                         (k / 128) * MN * 128;
    return offset ^ ((offset & 0x380) >> 3);
  }
  __device__ static u64 descriptor(u8 *data, usize k_offset = 0) {
    data += physical_offset(0, k_offset);
    const u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(16) << 16;
    descriptor |= matrix_descriptor_encode(1024) << 32;
    descriptor |= 1llu << 62;
    return descriptor;
  }
  __device__ static constexpr u64 descriptor_step(usize k_offset) {
    return matrix_descriptor_encode(physical_offset(0, k_offset));
  }
};

template <usize MN> struct Fa3ExactFp8Sw32Layout {
  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    const usize offset = (mn % 8) * 32 + (k % 32) + (mn / 8) * 256 +
                         (k / 32) * MN * 32;
    return offset ^ ((offset & 0x80) >> 3);
  }
  __device__ static u64 descriptor(u8 *data, usize k_offset = 0) {
    data += physical_offset(0, k_offset);
    const u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(16) << 16;
    descriptor |= matrix_descriptor_encode(256) << 32;
    descriptor |= 3llu << 62;
    return descriptor;
  }
  __device__ static constexpr u64 descriptor_step(usize k_offset) {
    return matrix_descriptor_encode(physical_offset(0, k_offset));
  }
};

using Fa3ExactFp8DenseQChunk = Fa3ExactFp8QChunk;
using Fa3ExactFp8DenseKChunk =
    SharedMemoryTile<u8, 64, 160, Swizzle::Swizzle64B, Majority::K>;
using Fa3ExactFp8DenseVChunk =
    SharedMemoryTile<u8, 128, 160, Swizzle::Swizzle128B, Majority::K>;
using Fa3ExactFp8DenseQ = Fa3ExactFp8Q;

struct Fa3ExactFp8DenseK {
  alignas(1024) u8 data[160 * 192];
  using Layout = Fa3ExactFp8Sw64Layout<160>;
  __device__ u64 descriptor(usize k) { return Layout::descriptor(data, k); }
};

struct Fa3ExactFp8DenseV {
  alignas(1024) u8 source[160 * 128];
  alignas(1024) u8 transposed[128 * 160];
  using SourceLayout = Fa3ExactFp8Sw128Layout<160>;
  using Layout = Fa3ExactFp8Sw32Layout<128>;
  __device__ u64 descriptor(usize k) {
    return Layout::descriptor(transposed, k);
  }
};

// The blocked global V box already has the PV operand's shared orientation.
// Retain the row-major source/transposed pair above as an independent reference.
struct Fa3ExactFp8BlockedDenseV {
  alignas(1024) u8 transposed[128 * 160];
  using Layout = Fa3ExactFp8Sw32Layout<128>;
  __device__ u64 descriptor(usize k) {
    return Layout::descriptor(transposed, k);
  }
};

template <bool BLOCKED> struct Fa3ExactFp8DenseValue {
  using Tile = Fa3ExactFp8DenseV;
  using Chunk = Fa3ExactFp8DenseVChunk;
};
template <> struct Fa3ExactFp8DenseValue<true> {
  using Tile = Fa3ExactFp8BlockedDenseV;
  // Five adjacent [channel128, token32] panels form one160-key TMA box.
  using Chunk = SharedMemoryTile<u8, 32, 640, Swizzle::Swizzle32B, Majority::K>;
};

template <usize N> struct Fa3ExactProbabilityFp8 {
  u8 data[N / 2];
  __device__ void permute_for_a() {
    u16 *pairs = reinterpret_cast<u16 *>(data);
#pragma unroll
    for (usize i = 0; i < N / 16; i++) {
      const u16 exchange = pairs[4 * i + 1];
      pairs[4 * i + 1] = pairs[4 * i + 2];
      pairs[4 * i + 2] = exchange;
    }
  }
  __device__ void fence_operand() {
    u32 *packed = reinterpret_cast<u32 *>(data);
#pragma unroll
    for (usize i = 0; i < N / 8; i++)
      asm volatile("" : "+r"(packed[i]) : : "memory");
  }
};

template <bool FP8> struct Fa3ExactProbability {
  using type = Fa3AFragmentBf16<128>;
};
template <> struct Fa3ExactProbability<true> {
  using type = Fa3ExactProbabilityFp8<128>;
};

// Mask + online softmax over one 64x128 score tile for the paged/instruction
// kernel. Buffer row `r` holds sequence position `cache_len - 1 - r` (the
// reversed-per-block convention shared with `do_attention`), so the causal
// upper bound is `cache_len - r`, not `position + r + 1`; and there is no
// separate q_len/k_len bound since `cache_len` already is the whole
// instruction's valid key count (any out-of-range key from a page-pair's
// unmapped second half, see below, is `>= cache_len` and so already masked by
// `key < upper` regardless of row).
template <bool FP8, bool MASKED, bool REVERSED = true>
__device__ __forceinline__ void fa3_exact_score_softmax_paged_fp8(
    Fa3CFragmentF32<128> &score,
    typename Fa3ExactProbability<FP8>::type &probability,
    usize key_start, usize cache_len, f32 scale_log2, f32 &row_max0,
    f32 &row_max1, f32 &row_sum0, f32 &row_sum1, f32 &correction0,
    f32 &correction1, usize query_start = 0) {
  usize tid = threadIdx.x % 128;
  usize warp = tid / 32;
  usize lane = tid % 32;
  usize row0 = 16 * warp + lane / 4;
  usize row1 = row0 + 8;
  usize key_lane = 2 * (lane % 4);
  auto &scores = *reinterpret_cast<f32(*)[16][4]>(score.data);
  f32 tile_max0 = (-1.0f / 0.0f);
  f32 tile_max1 = (-1.0f / 0.0f);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    if constexpr (MASKED) {
      usize key = key_start + 8 * fragment + key_lane;
      usize upper0 =
          REVERSED ? cache_len - row0 : query_start + row0 + 1;
      usize upper1 =
          REVERSED ? cache_len - row1 : query_start + row1 + 1;
      f32 s00 = key < upper0 ? scores[fragment][0] : (-1.0f / 0.0f);
      f32 s01 = key + 1 < upper0 ? scores[fragment][1] : (-1.0f / 0.0f);
      f32 s10 = key < upper1 ? scores[fragment][2] : (-1.0f / 0.0f);
      f32 s11 = key + 1 < upper1 ? scores[fragment][3] : (-1.0f / 0.0f);
      scores[fragment][0] = s00;
      scores[fragment][1] = s01;
      scores[fragment][2] = s10;
      scores[fragment][3] = s11;
      tile_max0 = fmaxf(tile_max0, fmaxf(s00, s01));
      tile_max1 = fmaxf(tile_max1, fmaxf(s10, s11));
    } else {
      tile_max0 =
          fmaxf(tile_max0, fmaxf(scores[fragment][0], scores[fragment][1]));
      tile_max1 =
          fmaxf(tile_max1, fmaxf(scores[fragment][2], scores[fragment][3]));
    }
  }
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 1));
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 2));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 1));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 2));
  f32 new_max0 = fmaxf(row_max0, tile_max0);
  f32 new_max1 = fmaxf(row_max1, tile_max1);
  correction0 = row_max0 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max0 - new_max0) * scale_log2);
  correction1 = row_max1 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max1 - new_max1) * scale_log2);
  row_max0 = new_max0;
  row_max1 = new_max1;
  f32 tile_sum0 = 0.0f;
  f32 tile_sum1 = 0.0f;
  constexpr f32 probability_log2_scale = FP8 ? 8.0f : 0.0f;
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    f32 p00, p01, p10, p11;
    if constexpr (MASKED) {
      p00 = scores[fragment][0] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][0] - row_max0) * scale_log2 +
                              probability_log2_scale);
      p01 = scores[fragment][1] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][1] - row_max0) * scale_log2 +
                              probability_log2_scale);
      p10 = scores[fragment][2] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][2] - row_max1) * scale_log2 +
                              probability_log2_scale);
      p11 = scores[fragment][3] == (-1.0f / 0.0f)
                ? 0.0f
                : exp2_approx((scores[fragment][3] - row_max1) * scale_log2 +
                              probability_log2_scale);
    } else {
      p00 = exp2_approx((scores[fragment][0] - row_max0) * scale_log2 +
                        probability_log2_scale);
      p01 = exp2_approx((scores[fragment][1] - row_max0) * scale_log2 +
                        probability_log2_scale);
      p10 = exp2_approx((scores[fragment][2] - row_max1) * scale_log2 +
                        probability_log2_scale);
      p11 = exp2_approx((scores[fragment][3] - row_max1) * scale_log2 +
                        probability_log2_scale);
    }
    tile_sum0 += p00 + p01;
    tile_sum1 += p10 + p11;
    if constexpr (FP8) {
      reinterpret_cast<u16 *>(probability.data)[2 * fragment] =
          fp8_e4m3x2_from_f32x2(p00, p01);
      reinterpret_cast<u16 *>(probability.data)[2 * fragment + 1] =
          fp8_e4m3x2_from_f32x2(p10, p11);
    } else {
      probability.data[4 * fragment] = (bf16)p00;
      probability.data[4 * fragment + 1] = (bf16)p01;
      probability.data[4 * fragment + 2] = (bf16)p10;
      probability.data[4 * fragment + 3] = (bf16)p11;
    }
  }
  if constexpr (FP8)
    probability.permute_for_a();
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 1);
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 2);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 1);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 2);
  row_sum0 = row_sum0 * correction0 + tile_sum0;
  row_sum1 = row_sum1 * correction1 + tile_sum1;
}

template <bool MASKED, bool REVERSED>
__device__ __forceinline__ void fa3_exact_score_softmax_fp8_160(
    Fa3CFragmentF32<160> &score, Fa3ExactProbabilityFp8<160> &probability,
    usize key_start, usize query_start, f32 scale_log2, f32 &row_max0,
    f32 &row_max1, f32 &row_sum0, f32 &row_sum1, f32 &correction0,
    f32 &correction1) {
  const usize tid = threadIdx.x % 128;
  const usize warp = tid / 32;
  const usize lane = tid % 32;
  const usize row0 = 16 * warp + lane / 4;
  const usize row1 = row0 + 8;
  const usize key_lane = 2 * (lane % 4);
  auto &scores = *reinterpret_cast<f32(*)[20][4]>(score.data);
  f32 tile_max0 = (-1.0f / 0.0f);
  f32 tile_max1 = (-1.0f / 0.0f);
#pragma unroll
  for (usize fragment = 0; fragment < 20; fragment++) {
    if constexpr (MASKED) {
      const usize key = key_start + 8 * fragment + key_lane;
      // In batch order query_start is the first row's exclusive key limit.
      // Clamp padded tail rows instead of wrapping unsigned subtraction.
      const usize upper0 = REVERSED
                               ? (query_start > row0 ? query_start - row0 : 0)
                               : query_start + row0 + 1;
      const usize upper1 = REVERSED
                               ? (query_start > row1 ? query_start - row1 : 0)
                               : query_start + row1 + 1;
      const f32 s00 = key < upper0 ? scores[fragment][0] : (-1.0f / 0.0f);
      const f32 s01 = key + 1 < upper0 ? scores[fragment][1] : (-1.0f / 0.0f);
      const f32 s10 = key < upper1 ? scores[fragment][2] : (-1.0f / 0.0f);
      const f32 s11 = key + 1 < upper1 ? scores[fragment][3] : (-1.0f / 0.0f);
      scores[fragment][0] = s00;
      scores[fragment][1] = s01;
      scores[fragment][2] = s10;
      scores[fragment][3] = s11;
      tile_max0 = fmaxf(tile_max0, fmaxf(s00, s01));
      tile_max1 = fmaxf(tile_max1, fmaxf(s10, s11));
    } else {
      tile_max0 =
          fmaxf(tile_max0, fmaxf(scores[fragment][0], scores[fragment][1]));
      tile_max1 =
          fmaxf(tile_max1, fmaxf(scores[fragment][2], scores[fragment][3]));
    }
  }
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 1));
  tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 2));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 1));
  tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 2));
  const f32 new_max0 = fmaxf(row_max0, tile_max0);
  const f32 new_max1 = fmaxf(row_max1, tile_max1);
  correction0 = row_max0 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max0 - new_max0) * scale_log2);
  correction1 = row_max1 == (-1.0f / 0.0f)
                    ? 0.0f
                    : exp2_approx((row_max1 - new_max1) * scale_log2);
  row_max0 = new_max0;
  row_max1 = new_max1;
  f32 tile_sum0 = 0.0f;
  f32 tile_sum1 = 0.0f;
  const f32 max_scaled0 =
      MASKED && row_max0 == (-1.0f / 0.0f)
          ? 0.0f
          : row_max0 * scale_log2 - 8.0f;
  const f32 max_scaled1 =
      MASKED && row_max1 == (-1.0f / 0.0f)
          ? 0.0f
          : row_max1 * scale_log2 - 8.0f;
#pragma unroll
  for (usize fragment = 0; fragment < 20; fragment++) {
    const f32 p00 =
        exp2_approx(scores[fragment][0] * scale_log2 - max_scaled0);
    const f32 p01 =
        exp2_approx(scores[fragment][1] * scale_log2 - max_scaled0);
    const f32 p10 =
        exp2_approx(scores[fragment][2] * scale_log2 - max_scaled1);
    const f32 p11 =
        exp2_approx(scores[fragment][3] * scale_log2 - max_scaled1);
    tile_sum0 += p00 + p01;
    tile_sum1 += p10 + p11;
    reinterpret_cast<u16 *>(probability.data)[2 * fragment] =
        fp8_e4m3x2_from_f32x2(p00, p01);
    reinterpret_cast<u16 *>(probability.data)[2 * fragment + 1] =
        fp8_e4m3x2_from_f32x2(p10, p11);
  }
  probability.permute_for_a();
  row_sum0 = row_sum0 * correction0 + tile_sum0;
  row_sum1 = row_sum1 * correction1 + tile_sum1;
}

// Write a [64,128] f32 accumulator fragment into a PLAIN (Swizzle::None,
// K-major) output smem tile -- no stmatrix swizzle needed since the
// destination is only ever staged for a TMA store.
__device__ __forceinline__ void fa3_store_fragment_bf16_plain(
    const Fa3CFragmentF32<128> &fragment, Fa3ExactPagedOutput &output) {
  usize tid = threadIdx.x % 128;
#pragma unroll
  for (usize reg = 0; reg < 64; reg++) {
    usize row = Fa3CFragmentF32<128>::row(tid, reg);
    usize col = Fa3CFragmentF32<128>::col(tid, reg);
    output.set(row, col, (bf16)fragment.data[reg]);
  }
}

template <class SourceLayout = Fa3ExactFp8V::Layout>
__device__ __forceinline__ void fa3_exact_transpose_fp8_64x64(
    const u8 *source, usize token_tile, usize value_tile, u8 *destination) {
  const usize tid = threadIdx.x % 128;
  const usize src0 = (tid % 32) * 64 + (tid / 32) * 16;
  const usize dst0 = (tid / 32) * 1024 + (tid % 8) * 128 +
                     ((tid / 8) % 2) * 64 + ((tid / 16) % 2) * 16;
  u32 registers[8];
  usize physical = SourceLayout::physical_offset(
      token_tile * 64 + src0 / 64, value_tile * 64 + src0 % 64);
  u32 address = static_cast<u32>(__cvta_generic_to_shared(source + physical));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(registers[0]), "=r"(registers[1]), "=r"(registers[2]),
        "=r"(registers[3])
      : "r"(address));
  physical = SourceLayout::physical_offset(
      token_tile * 64 + (src0 + 2048) / 64,
      value_tile * 64 + (src0 + 2048) % 64);
  address = static_cast<u32>(__cvta_generic_to_shared(source + physical));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(registers[4]), "=r"(registers[5]), "=r"(registers[6]),
        "=r"(registers[7])
      : "r"(address));
#pragma unroll
  for (usize i = 0; i < 8; i += 2) {
    const u32 upper = registers[i];
    const u32 lower = registers[i + 1];
    registers[i] = __byte_perm(upper, lower, 0x6420);
    registers[i + 1] = __byte_perm(upper, lower, 0x7531);
  }
  physical = dst0 ^ ((dst0 & 0x180) >> 3);
  address = static_cast<u32>(__cvta_generic_to_shared(destination + physical));
  asm volatile(
      "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" :
      : "r"(address), "r"(registers[0]), "r"(registers[1]),
        "r"(registers[2]), "r"(registers[3]));
  physical = (dst0 + 32) ^ (((dst0 + 32) & 0x180) >> 3);
  address = static_cast<u32>(__cvta_generic_to_shared(destination + physical));
  asm volatile(
      "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" :
      : "r"(address), "r"(registers[4]), "r"(registers[5]),
        "r"(registers[6]), "r"(registers[7]));
}

__device__ __forceinline__ void fa3_exact_transpose_fp8_64x32(
    const u8 *source, usize token_tile, usize value_tile, u8 *destination) {
  const usize tid = threadIdx.x % 128;
  const usize source_row = token_tile * 32 + tid % 32;
  const usize source_col = value_tile * 64 + (tid / 32) * 16;
  const usize source_offset =
      Fa3ExactFp8DenseV::SourceLayout::physical_offset(source_row, source_col);
  u32 registers[4];
  u32 address = static_cast<u32>(
      __cvta_generic_to_shared(source + source_offset));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(registers[0]), "=r"(registers[1]), "=r"(registers[2]),
        "=r"(registers[3])
      : "r"(address));
#pragma unroll
  for (usize i = 0; i < 4; i += 2) {
    const u32 upper = registers[i];
    const u32 lower = registers[i + 1];
    registers[i] = __byte_perm(upper, lower, 0x6420);
    registers[i + 1] = __byte_perm(upper, lower, 0x7531);
  }
  const usize output_row = value_tile * 64 + (tid / 32) * 16 +
                           2 * (tid % 8) + (tid / 8) % 2;
  const usize output_col = token_tile * 32 + (tid / 16) % 2 * 16;
  const usize output_offset =
      Fa3ExactFp8DenseV::Layout::physical_offset(output_row, output_col);
  address = static_cast<u32>(
      __cvta_generic_to_shared(destination + output_offset));
  asm volatile(
      "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" :
      : "r"(address), "r"(registers[0]), "r"(registers[1]),
        "r"(registers[2]), "r"(registers[3]));
}

#define WGMMA_BIND(i) , "+f"(d[i])

template <bool INIT>
__device__ __forceinline__ void fa3_exact_wgmma128_fp8_ss(
    Fa3CFragmentF32<128> &accumulator, u64 desc_a, u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{" WGMMA_RS_64 "}, %64, %65, p, %67, %68;\n"
      "}\n"
      : WGMMA_OUT_64
      : "l"(desc_a), "l"(desc_b), "r"((int)(INIT ? 0 : 1)), "n"(1),
        "n"(1));
}

template <bool INIT>
__device__ __forceinline__ void fa3_exact_wgmma160_fp8_ss(
    Fa3CFragmentF32<160> &accumulator, u64 desc_a, u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
      "{" WGMMA_RS_80 "}, %80, %81, p, %83, %84;\n"
      "}\n"
      : WGMMA_OUT_80
      : "l"(desc_a), "l"(desc_b), "r"((int)(INIT ? 0 : 1)), "n"(1),
        "n"(1));
}

template <bool INIT>
__device__ __forceinline__ void fa3_exact_wgmma128_fp8_rs(
    Fa3CFragmentF32<128> &accumulator, const u32 (&a)[4], u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{" WGMMA_RS_64 "}, {%64, %65, %66, %67}, %68, p, %70, %71;\n"
      "}\n"
      : WGMMA_OUT_64
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b),
        "r"((int)(INIT ? 0 : 1)), "n"(1), "n"(1));
}

template <bool INIT, class Q = Fa3ExactFp8Q, class K = Fa3ExactFp8K>
__device__ __forceinline__ void fa3_exact_qk_wgmma_fp8(
    Fa3CFragmentF32<128> &score, Q &q, K &k) {
  score.fence_operand();
  wgmma_fence();
  const u64 desc_a0 = q.descriptor(0);
  const u64 desc_b0 = k.descriptor(0);
  fa3_exact_wgmma128_fp8_ss<INIT>(score, desc_a0, desc_b0);
#pragma unroll
  for (usize slice = 1; slice < 192 / 32; slice++) {
    const u64 desc_a = desc_a0 + Q::Layout::descriptor_step(slice * 32);
    const u64 desc_b = desc_b0 + K::Layout::descriptor_step(slice * 32);
    fa3_exact_wgmma128_fp8_ss<false>(score, desc_a, desc_b);
  }
  wgmma_commit();
  score.fence_operand();
}

template <bool INIT, class Value = Fa3ExactFp8V>
__device__ __forceinline__ void fa3_exact_pv_wgmma_fp8(
    Fa3CFragmentF32<128> &output, Fa3ExactProbabilityFp8<128> &probability,
    Value &value) {
  probability.fence_operand();
  output.fence_operand();
  wgmma_fence();
  const auto &packed = *reinterpret_cast<const u32(*)[4][4]>(probability.data);
  const u64 desc_b0 = value.descriptor(0);
  fa3_exact_wgmma128_fp8_rs<INIT>(output, packed[0], desc_b0);
#pragma unroll
  for (usize slice = 1; slice < 4; slice++) {
    const u64 desc_b =
        desc_b0 + Value::Layout::descriptor_step(slice * 32);
    fa3_exact_wgmma128_fp8_rs<false>(output, packed[slice], desc_b);
  }
  wgmma_commit();
  output.fence_operand();
  probability.fence_operand();
}

__device__ __forceinline__ void fa3_exact_qk_wgmma_fp8_160(
    Fa3CFragmentF32<160> &score, Fa3ExactFp8DenseQ &query,
    Fa3ExactFp8DenseK &key) {
  score.fence_operand();
  wgmma_fence();
  const u64 desc_a0 = query.descriptor(0);
  const u64 desc_b0 = key.descriptor(0);
  fa3_exact_wgmma160_fp8_ss<true>(score, desc_a0, desc_b0);
#pragma unroll
  for (usize slice = 1; slice < 6; slice++) {
    const u64 desc_a =
        desc_a0 + Fa3ExactFp8DenseQ::Layout::descriptor_step(slice * 32);
    const u64 desc_b =
        desc_b0 + Fa3ExactFp8DenseK::Layout::descriptor_step(slice * 32);
    fa3_exact_wgmma160_fp8_ss<false>(score, desc_a, desc_b);
  }
  wgmma_commit();
  score.fence_operand();
}

template <typename Value>
__device__ __forceinline__ void fa3_exact_pv_wgmma_fp8_160(
    Fa3CFragmentF32<128> &output, Fa3ExactProbabilityFp8<160> &probability,
    Value &value) {
  probability.fence_operand();
  output.fence_operand();
  wgmma_fence();
  const auto &packed = *reinterpret_cast<const u32(*)[5][4]>(probability.data);
  const u64 desc_b0 = value.descriptor(0);
#pragma unroll
  for (usize slice = 0; slice < 5; slice++) {
    const u64 desc_b =
        desc_b0 + Value::Layout::descriptor_step(slice * 32);
    fa3_exact_wgmma128_fp8_rs<false>(output, packed[slice], desc_b);
  }
  wgmma_commit();
  output.fence_operand();
  probability.fence_operand();
}

#undef WGMMA_BIND

struct Fa3ExactFp8QueryOutput {
  union {
    Fa3ExactFp8Q query;
    Fa3ExactPagedOutput output;
  };
};

struct Fa3ExactFp8Shared {
  Fa3ExactFp8QueryOutput query_output[2];
  Fa3ExactFp8K key[2];
  Fa3ExactFp8V value[2];
  Fa3KvPipeline<2, 2> kv_pipeline;
  Barrier query_ready;
  Barrier value_loaded[2];
};
static_assert(sizeof(Fa3ExactFp8Shared) <= 149504);

struct Fa3ExactFp8DenseQueryOutput {
  union {
    Fa3ExactFp8DenseQ query;
    Fa3ExactPagedOutput output;
  };
};

template <bool BLOCKED = false> struct Fa3ExactFp8DenseShared {
  Fa3ExactFp8DenseQueryOutput query_output[2];
  Fa3ExactFp8DenseK key[2];
  typename Fa3ExactFp8DenseValue<BLOCKED>::Tile value[2];
  Fa3KvPipeline<2, 2> kv_pipeline;
  Barrier query_ready;
  Barrier value_loaded[2];
};
static_assert(sizeof(Fa3ExactFp8DenseShared<>) <= 194560);
static_assert(sizeof(Fa3ExactFp8DenseShared<true>) <= 137216);

__global__ __launch_bounds__(3 * 128, 1) void fa3_native_exact_direct_192_128(
    const __grid_constant__ PretiledTmaMap<Fa3ExactPagedOutput, 64> attn_map,
    const __grid_constant__ TmaMap<Fa3ExactQChunk> query_map,
    const __grid_constant__ TmaMap<Fa3ExactKChunk> key_nope_map,
    const __grid_constant__ TmaMap<Fa3ExactKChunk> key_pe_map,
    const __grid_constant__ TmaMap<Fa3ExactVChunk> value_map,
    f32 head_scale, const PrefillInstruction *__restrict__ params,
    usize num_instructions, usize seqlen_q, usize seqlen_k) {
  // NOTE: pair index on x (fastest-varying) so consecutively dispatched CTAs
  // share one head's K/V stream in L2 (the kernel is DRAM-bound at long
  // context).
  usize kv_head = blockIdx.y;
  usize prefill_pos = blockIdx.x;
  bool dense = params == nullptr;
  if (!dense && prefill_pos % 2 == 1 &&
      params[prefill_pos].cache_slot == params[prefill_pos - 1].cache_slot)
    return;
  usize i0 = prefill_pos;
  usize i1 = dense
                 ? prefill_pos
                 : (prefill_pos % 2 == 0 &&
                            prefill_pos + 1 < num_instructions &&
                            params[prefill_pos + 1].cache_slot ==
                                params[prefill_pos].cache_slot
                        ? prefill_pos + 1
                        : prefill_pos);

  usize query_base0 = prefill_pos * 128;
  usize query_base1 = query_base0 + 64;
  usize len0 = dense ? min((usize)64, seqlen_q - query_base0)
                     : prefill_len(params[i0]);
  usize len1 = dense ? min((usize)64, seqlen_q - min(query_base1, seqlen_q))
                     : prefill_len(params[i1]);
  usize cache_len0 = dense ? seqlen_k - query_base0
                           : (usize)params[i0].position + len0;
  usize cache_len1 = dense ? seqlen_k - min(query_base1, seqlen_q)
                           : (usize)params[i1].position + len1;
  usize batch_pos0 = dense ? query_base0 : (usize)params[i0].batch_pos;
  usize batch_pos1 = dense ? query_base1 : (usize)params[i1].batch_pos;
  usize cache_len_max = max(cache_len0, cache_len1);
  usize n_blocks = div_ceil(cache_len_max, (usize)128);

  usize kv_base = 0;
  if (!dense) {
    usize my_slot = params[i0].cache_slot;
    usize rep = 0;
    while ((usize)params[rep].cache_slot != my_slot)
      rep++;
    for (usize j = 0; j < rep; j++) {
      bool first = true;
      for (usize k = 0; k < j; k++)
        first &= params[k].cache_slot != params[j].cache_slot;
      if (first)
        kv_base += (usize)params[j].position + prefill_len(params[j]);
    }
  }

  extern __shared__ __align__(1024) u8 dynamic_shared[];
  Fa3ExactPagedShared &shared =
      *reinterpret_cast<Fa3ExactPagedShared *>(dynamic_shared);
  if (threadIdx.x == 0) {
    shared.query_ready.init(1);
    barrier_init_fence();
  }
  shared.kv_pipeline.init();

  // Must be constructed before the producer/consumer split: its constructor
  // performs an implicit full-CTA sync.
  cg::thread_block_tile<128> group =
      cg::tiled_partition<128>(cg::this_thread_block());

  usize warpgroup = threadIdx.x / 128;
  usize tid = threadIdx.x % 128;

  if (warpgroup == 2) {
    // Producer: streams Q once (two 64-row tiles, one per consumer
    // warpgroup) plus the dense K/V ring through the two-stage TMA
    // pipelines. K and V ride entirely independent pipelines/barriers
    // (`producer_acquire_key`/`_value` touch disjoint mbarriers), so they
    // issue from two different producer threads; `key_write`/`value_write`
    // are pure per-thread state (a deterministic function of `iteration`),
    // needing no cross-thread synchronization beyond the pipelines' own
    // barriers.
    warpgroup_reg_dealloc<40>();
    if (tid >= 32)
      return;
    if (tid == 0) {
      async_proxy_fence_shared();
      shared.query_ready.arrive_expect_tx_relaxed(2 * 3 *
                                                  Fa3ExactQChunk::tx_bytes);
      auto *q0_chunks =
          reinterpret_cast<Fa3ExactQChunk *>(&shared.query_output[0].query);
      auto *q1_chunks =
          reinterpret_cast<Fa3ExactQChunk *>(&shared.query_output[1].query);
      for (usize dim = 0; dim < 3; dim++) {
        query_map.load_async(q0_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, batch_pos0);
        query_map.load_async(q1_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, batch_pos1);
      }

      auto key_write = TmaPipelineState<2>::producer_start();
      for (usize iteration = 0; iteration < n_blocks; iteration++) {
        usize block = n_blocks - 1 - iteration;
        usize row = kv_base + block * 128;
        Barrier &key_ready = shared.kv_pipeline.producer_acquire_key(
            key_write, 3 * Fa3ExactKChunk::tx_bytes);
        auto *key_chunks =
            reinterpret_cast<Fa3ExactKChunk *>(&shared.key[key_write.stage()]);
        // K tile row = [k_nope (cols 0-127, per head) | k_pe (cols 128-191,
        // shared MQA rope part)] -- read in place from the two GEMM/gather
        // outputs; rows beyond the packed region are TMA-zero-filled and
        // discarded by the causal mask (every such key index is
        // `>= cache_len`, and `key < cache_len - row` is false for all rows).
        for (usize dim = 0; dim < 2; dim++)
          key_nope_map.load_async(key_chunks[dim].raw_data(), key_ready,
                                  dim * 64, kv_head, row);
        key_pe_map.load_async(key_chunks[2].raw_data(), key_ready, 0, row);
        key_write.advance();
      }
    } else if (tid == 1) {
      auto value_write = TmaPipelineState<2>::producer_start();
      for (usize iteration = 0; iteration < n_blocks; iteration++) {
        usize block = n_blocks - 1 - iteration;
        usize row = kv_base + block * 128;
        Barrier &value_ready = shared.kv_pipeline.producer_acquire_value(
            value_write, 2 * Fa3ExactVChunk::tx_bytes);
        auto *value_chunks = reinterpret_cast<Fa3ExactVChunk *>(
            &shared.value[value_write.stage()]);
        for (usize dim = 0; dim < 2; dim++)
          value_map.load_async(value_chunks[dim].raw_data(), value_ready,
                               dim * 64, kv_head, row);
        value_write.advance();
      }
    }
    return;
  }

  // Consumers: warpgroup `w` owns instruction `i_w`'s 64 rows and streams
  // EVERY block of the shared K/V ring (the ring covers the pair's max
  // cache length), free-running against the other warpgroup with
  // QK(i)/PV(i-1) intra-warpgroup overlap -- the dense kernel's
  // cooperative-M structure, one instruction per warpgroup instead of one
  // 64-row half of a dense 128-row tile.
  warpgroup_reg_alloc<232>();
  usize len = warpgroup == 0 ? len0 : len1;
  usize cache_len = warpgroup == 0 ? cache_len0 : cache_len1;
  usize batch_pos = warpgroup == 0 ? batch_pos0 : batch_pos1;
  f32 scale_log2 = head_scale * 1.4426950408889634f;
  Fa3CFragmentF32<128> output_acc{};
  Fa3CFragmentF32<128> score;
  Fa3AFragmentBf16<128> probability;
  f32 row_max0 = (-1.0f / 0.0f), row_max1 = (-1.0f / 0.0f);
  f32 row_sum0 = 0.0f, row_sum1 = 0.0f;
  f32 correction0 = 0.0f, correction1 = 0.0f;
  auto key_read = TmaPipelineState<2>::consumer_start();
  auto value_read = TmaPipelineState<2>::consumer_start();
  // Blocks fully below the diagonal band (every row's causal limit) need
  // no per-key predication: their largest key (`block*128+127`) is below
  // every row's causal limit (smallest at row 63: `cache_len-63`).
  usize mask_threshold = cache_len > 190 ? (cache_len - 191) / 128 + 1 : 0;

  // Leading fills beyond this warpgroup's range need no compute, but their
  // full barriers must complete before release. Otherwise this warpgroup can
  // wrap the two-stage ring while an earlier load is pending, mistake its
  // initial phase for a future completed phase, and release that empty stage
  // twice before its mate consumes it. The producer could then rearm a full
  // barrier whose arrivals are exhausted but transactions remain pending.
  usize n_own = div_ceil(cache_len, (usize)128);
  usize skip = n_blocks - n_own;
  for (usize iteration = 0; iteration < skip; iteration++) {
    shared.kv_pipeline.consumer_wait_key(key_read);
    shared.kv_pipeline.consumer_wait_value(value_read);
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    key_read.advance();
    value_read.advance();
  }
  if (len == 0)
    return;

  shared.query_ready.wait_parity(0);

  // Prologue: QK over this warpgroup's top (diagonal) block, then masked
  // softmax. The top block always needs predication (`n_own-1 >=
  // mask_threshold` for every cache_len: with cache_len = 128k+r,
  // 0 < r <= 128, the top block index is k and the threshold is k for
  // r >= 63, k-1 for r < 63, and 0 for cache_len <= 190) -- the <false> arm
  // is dead code. It is kept anyway, deliberately: with an unconditional
  // masked-softmax prologue ptxas emits C7511 and inserts a full
  // WARPGROUP.DEPBAR between EVERY wgmma slice of the whole kernel
  // (measured ~8% regression at ctx=16k); the branch restores the dense
  // kernel's clean WGMMA pipelining. Do not "simplify" this away.
  shared.kv_pipeline.consumer_wait_key(key_read);
  fa3_ss_wgmma<true>(score, shared.query_output[warpgroup].query,
                     shared.key[key_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_key(key_read, tid);
  if (n_own - 1 >= mask_threshold) {
    fa3_exact_score_softmax_paged<true>(
        score, probability, (n_own - 1) * 128, cache_len, scale_log2,
        row_max0, row_max1, row_sum0, row_sum1, correction0, correction1);
  } else {
    fa3_exact_score_softmax_paged<false>(
        score, probability, (n_own - 1) * 128, cache_len, scale_log2,
        row_max0, row_max1, row_sum0, row_sum1, correction0, correction1);
  }
  key_read.advance();

  // No inter-warpgroup scheduler barriers: the two consumer warpgroups
  // free-run, synchronized only by the shared K/V pipeline mbarriers and
  // the wgmma group waits (matches upstream FA3's UseSchedulerBarrier=false
  // configuration for this head dimension).
#pragma unroll 1
  for (usize iteration = skip + 1; iteration < n_blocks; iteration++) {
    usize block = n_blocks - 1 - iteration;
    shared.kv_pipeline.consumer_wait_key(key_read);
    fa3_ss_wgmma<true>(score, shared.query_output[warpgroup].query,
                       shared.key[key_read.stage()]);
    // Skip the output rescale when the running max did not change this block
    // (correction == exp2(0) == 1.0 exactly => rescale is a multiply-by-1
    // no-op). Warp-uniform vote so each warp takes a single path (avoids
    // divergence). For long-context prefill the max stabilizes after the
    // first blocks, so most blocks skip the 128-FMUL rescale.
    bool no_rescale = correction0 == 1.0f && correction1 == 1.0f;
    if (!__all_sync(0xffffffff, no_rescale))
      fa3_exact_rescale(output_acc, correction0, correction1);
    shared.kv_pipeline.consumer_wait_value(value_read);
    fa3_rs_wgmma<false>(output_acc, probability,
                        shared.value[value_read.stage()]);
    // PV reads the register-A probability fragment asynchronously. Retire
    // that WGMMA group before the next softmax overwrites the fragment.
    wgmma_wait<0>();
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    if (block >= mask_threshold) {
      fa3_exact_score_softmax_paged<true>(
          score, probability, block * 128, cache_len, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    } else {
      fa3_exact_score_softmax_paged<false>(
          score, probability, block * 128, cache_len, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    }
    output_acc.fence_operand();
    probability.fence_operand();
    key_read.advance();
    value_read.advance();
  }

  // Epilogue: final rescale, last PV, normalize, store this warpgroup's
  // instruction (its own output tile, aliasing its own query tile).
  fa3_exact_rescale(output_acc, correction0, correction1);
  shared.kv_pipeline.consumer_wait_value(value_read);
  fa3_rs_wgmma<false>(output_acc, probability,
                      shared.value[value_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_value(value_read, tid);

  auto &rows = *reinterpret_cast<f32(*)[16][4]>(output_acc.data);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    rows[fragment][0] /= row_sum0;
    rows[fragment][1] /= row_sum0;
    rows[fragment][2] /= row_sum1;
    rows[fragment][3] /= row_sum1;
  }
  fa3_store_fragment_bf16_plain(output_acc,
                                shared.query_output[warpgroup].output);
  async_proxy_fence_shared();
  group.sync();
  if (tid == 0 && len > 0 && (dense || i1 != i0 || warpgroup == 0)) {
    attn_map.tiles[len - 1].store_async(
        shared.query_output[warpgroup].output.raw_data(), 0, kv_head,
        batch_pos);
    tma_store_commit();
    tma_store_wait_read<0>();
  }
}

__global__ __launch_bounds__(3 * 128, 1) void
fa3_native_fp8_direct_192_128(
    const __grid_constant__ PretiledTmaMap<Fa3ExactPagedOutput, 64> attn_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8QChunk> query_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8KChunk> key_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8VChunk> value_map,
    f32 *__restrict__ output_spill, f32 head_scale, const PrefillInstruction *__restrict__ params,
    usize num_instructions) {
  const usize kv_head = blockIdx.y;
  const usize prefill_pos = blockIdx.x;
  if (prefill_pos % 2 == 1 &&
      params[prefill_pos].cache_slot == params[prefill_pos - 1].cache_slot)
    return;
  const usize i0 = prefill_pos;
  const usize i1 = prefill_pos % 2 == 0 &&
                           prefill_pos + 1 < num_instructions &&
                           params[prefill_pos + 1].cache_slot ==
                               params[prefill_pos].cache_slot
                       ? prefill_pos + 1
                       : prefill_pos;
  const usize len0 = prefill_len(params[i0]);
  const usize len1 = prefill_len(params[i1]);
  const usize cache_len0 = params[i0].position + len0;
  const usize cache_len1 = params[i1].position + len1;
  const usize batch_pos0 = params[i0].batch_pos;
  const usize batch_pos1 = params[i1].batch_pos;
  const usize n_blocks = div_ceil(max(cache_len0, cache_len1), (usize)128);

  extern __shared__ __align__(1024) u8 dynamic_shared[];
  Fa3ExactFp8Shared &shared =
      *reinterpret_cast<Fa3ExactFp8Shared *>(dynamic_shared);
  if (threadIdx.x == 0) {
    shared.query_ready.init(1);
#pragma unroll
    for (usize stage = 0; stage < 2; stage++)
      shared.value_loaded[stage].init(1);
    barrier_init_fence();
  }
  shared.kv_pipeline.init();
  cg::thread_block_tile<128> group =
      cg::tiled_partition<128>(cg::this_thread_block());
  const usize warpgroup = threadIdx.x / 128;
  const usize tid = threadIdx.x % 128;

  if (warpgroup == 2) {
    warpgroup_reg_dealloc<24>();
    if (tid == 0) {
      async_proxy_fence_shared();
      shared.query_ready.arrive_expect_tx_relaxed(6 *
                                                  Fa3ExactFp8QChunk::tx_bytes);
      auto *q0_chunks = reinterpret_cast<Fa3ExactFp8QChunk *>(
          &shared.query_output[0].query);
      auto *q1_chunks = reinterpret_cast<Fa3ExactFp8QChunk *>(
          &shared.query_output[1].query);
#pragma unroll
      for (usize dim = 0; dim < 3; dim++) {
        query_map.load_async(q0_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, batch_pos0);
        query_map.load_async(q1_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, batch_pos1);
      }
    }
    auto key_write = TmaPipelineState<2>::producer_start();
    auto value_write = TmaPipelineState<2>::producer_start();
    for (usize iteration = 0; iteration < n_blocks; iteration++) {
      const usize block = n_blocks - 1 - iteration;
      const usize row = block * 128;
      if (tid == 0) {
        Barrier &key_ready = shared.kv_pipeline.producer_acquire_key(
            key_write, 3 * Fa3ExactFp8KChunk::tx_bytes);
        auto *key_chunks = reinterpret_cast<Fa3ExactFp8KChunk *>(
            &shared.key[key_write.stage()]);
#pragma unroll
        for (usize dim = 0; dim < 3; dim++)
          key_map.load_async(key_chunks[dim].raw_data(), key_ready, dim * 64,
                             kv_head, row);
      }
      if (tid == 1) {
        shared.kv_pipeline.value.producer_wait_manual(value_write);
        Barrier &loaded = shared.value_loaded[value_write.stage()];
        loaded.arrive_expect_tx_relaxed(2 * Fa3ExactFp8VChunk::tx_bytes);
        auto *value_chunks = reinterpret_cast<Fa3ExactFp8VChunk *>(
            shared.value[value_write.stage()].source);
#pragma unroll
        for (usize dim = 0; dim < 2; dim++)
          value_map.load_async(value_chunks[dim].raw_data(), loaded, dim * 64,
                               kv_head, row);
      }
      shared.value_loaded[value_write.stage()].wait_parity(value_write.phase() ^
                                                           1);
#pragma unroll
      for (usize token_tile = 0; token_tile < 2; token_tile++) {
#pragma unroll
        for (usize value_tile = 0; value_tile < 2; value_tile++) {
          u8 *destination = shared.value[value_write.stage()].transposed +
                            Fa3ExactFp8V::Layout::physical_offset(
                                value_tile * 64, token_tile * 64);
          fa3_exact_transpose_fp8_64x64(
              shared.value[value_write.stage()].source, token_tile, value_tile,
              destination);
        }
      }
      async_proxy_fence_shared();
      named_barrier_sync(6, 128);
      if (tid == 0)
        shared.kv_pipeline.value.producer_commit_manual(value_write);
      key_write.advance();
      value_write.advance();
    }
    return;
  }

  warpgroup_reg_alloc<240>();
  const usize len = warpgroup == 0 ? len0 : len1;
  const usize cache_len = warpgroup == 0 ? cache_len0 : cache_len1;
  const usize batch_pos = warpgroup == 0 ? batch_pos0 : batch_pos1;
  const f32 scale_log2 = head_scale * 1.4426950408889634f;
  Fa3CFragmentF32<128> output_acc{};
  Fa3CFragmentF32<128> score;
  Fa3ExactProbabilityFp8<128> probability;
  f32 row_max0 = (-1.0f / 0.0f), row_max1 = (-1.0f / 0.0f);
  f32 row_sum0 = 0.0f, row_sum1 = 0.0f;
  f32 correction0 = 0.0f, correction1 = 0.0f;
  f32 *spill = output_spill +
               (((usize)blockIdx.x * gridDim.y + kv_head) * 2 + warpgroup) *
                   64 * 128;
  f32 spill_correction0 = 1.0f, spill_correction1 = 1.0f;
  bool spilled = false;
  auto key_read = TmaPipelineState<2>::consumer_start();
  auto value_read = TmaPipelineState<2>::consumer_start();
  const usize mask_threshold =
      cache_len > 190 ? (cache_len - 191) / 128 + 1 : 0;
  const usize n_own = div_ceil(cache_len, (usize)128);
  const usize skip = n_blocks - n_own;
  // Masked tiles still require full-stage completion before parity advances.
  for (usize iteration = 0; iteration < skip; iteration++) {
    shared.kv_pipeline.consumer_wait_key(key_read);
    shared.kv_pipeline.consumer_wait_value(value_read);
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    key_read.advance();
    value_read.advance();
  }
  if (len == 0)
    return;

  shared.query_ready.wait_parity(0);
  shared.kv_pipeline.consumer_wait_key(key_read);
  fa3_exact_qk_wgmma_fp8<true>(score,
                                shared.query_output[warpgroup].query,
                                shared.key[key_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_key(key_read, tid);
  if (n_own - 1 >= mask_threshold)
    fa3_exact_score_softmax_paged_fp8<true, true>(
        score, probability, (n_own - 1) * 128, cache_len, scale_log2,
        row_max0, row_max1, row_sum0, row_sum1, correction0, correction1);
  else
    fa3_exact_score_softmax_paged_fp8<true, false>(
        score, probability, (n_own - 1) * 128, cache_len, scale_log2,
        row_max0, row_max1, row_sum0, row_sum1, correction0, correction1);
  key_read.advance();

#pragma unroll 1
  for (usize iteration = skip + 1; iteration < n_blocks; iteration++) {
    const usize block = n_blocks - 1 - iteration;
    shared.kv_pipeline.consumer_wait_key(key_read);
    fa3_exact_qk_wgmma_fp8<true>(score,
                                  shared.query_output[warpgroup].query,
                                  shared.key[key_read.stage()]);
    const bool no_rescale = correction0 == 1.0f && correction1 == 1.0f;
    if (!__all_sync(0xffffffff, no_rescale)) {
      fa3_exact_rescale(output_acc, correction0, correction1);
      if (spilled) {
        spill_correction0 *= correction0;
        spill_correction1 *= correction1;
      }
    }
    shared.kv_pipeline.consumer_wait_value(value_read);
    fa3_exact_pv_wgmma_fp8<false>(output_acc, probability,
                                  shared.value[value_read.stage()]);
    wgmma_wait<1>();
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    if (block >= mask_threshold)
      fa3_exact_score_softmax_paged_fp8<true, true>(
          score, probability, block * 128, cache_len, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    else
      fa3_exact_score_softmax_paged_fp8<true, false>(
          score, probability, block * 128, cache_len, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    wgmma_wait<0>();
    output_acc.fence_operand();
    if (iteration % 64 == 0) {
      const bool row_needs_spill =
          row_sum0 >= 1048576.0f || row_sum1 >= 1048576.0f;
      const bool flush_spill =
          spilled || __any_sync(0xffffffff, row_needs_spill);
      if (flush_spill) {
        if (spilled) {
          fa3_exact_rescale_spill(spill, tid, spill_correction0,
                                  spill_correction1);
          fa3_exact_flush_fp8_output(output_acc, spill, tid);
        } else {
          fa3_exact_store_fp8_output(output_acc, spill, tid);
          spilled = true;
        }
        spill_correction0 = 1.0f;
        spill_correction1 = 1.0f;
      }
    }
    probability.fence_operand();
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    key_read.advance();
    value_read.advance();
  }

  fa3_exact_rescale(output_acc, correction0, correction1);
  if (spilled) {
    spill_correction0 *= correction0;
    spill_correction1 *= correction1;
    fa3_exact_rescale_spill(spill, tid, spill_correction0,
                            spill_correction1);
  }
  shared.kv_pipeline.consumer_wait_value(value_read);
  fa3_exact_pv_wgmma_fp8<false>(output_acc, probability,
                                shared.value[value_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_value(value_read, tid);
  output_acc.fence_operand();
  if (spilled)
    fa3_exact_merge_fp8_output(output_acc, spill, tid);
  auto &rows = *reinterpret_cast<f32(*)[16][4]>(output_acc.data);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    rows[fragment][0] /= row_sum0;
    rows[fragment][1] /= row_sum0;
    rows[fragment][2] /= row_sum1;
    rows[fragment][3] /= row_sum1;
  }
  fa3_store_fragment_bf16_plain(output_acc,
                                shared.query_output[warpgroup].output);
  async_proxy_fence_shared();
  group.sync();
  if (tid == 0 && (i1 != i0 || warpgroup == 0)) {
    attn_map.tiles[len - 1].store_async(
        shared.query_output[warpgroup].output.raw_data(), 0, kv_head,
        batch_pos);
    tma_store_commit();
    tma_store_wait_read<0>();
  }
}

// Production uses descending batch-order Q/O. Forward order is retained as an
// independent layout reference; both specialize the same 160-key mainloop.
template <bool REVERSED, bool BLOCKED = false>
__global__ __launch_bounds__(3 * 128, 1) void fa3_native_fp8_dense_192_128(
    const __grid_constant__ PretiledTmaMap<Fa3ExactPagedOutput, 64> attn_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8DenseQChunk> query_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8DenseKChunk> key_map,
    const __grid_constant__ TmaMap<Fa3ExactFp8DenseKChunk> key_pe_map,
    const __grid_constant__
        TmaMap<typename Fa3ExactFp8DenseValue<BLOCKED>::Chunk> value_map,
    f32 *__restrict__ output_spill, f32 head_scale, usize seqlen_q,
    usize seqlen_k) {
  const usize kv_head = blockIdx.y;
  const usize query_tile_base = blockIdx.x * 128;
  // Reverse the reference's trailing query padding as well as its live rows.
  // This preserves each row's key-tile range and warp-wide spill/rescale peers.
  // Signed TMA coordinates zero-fill leading Q padding. The first output tile
  // is shifted in shared memory so its TMA store stays inside the live O view.
  const usize query_padding = REVERSED ? (128 - seqlen_q % 128) % 128 : 0;
  const int query_base0 = (int)query_tile_base - (int)query_padding;
  const int query_base1 = query_base0 + 64;
  const usize len0 = query_base0 < 0
                         ? (query_base0 > -64 ? 64 : 0)
                         : min((usize)64, seqlen_q - (usize)query_base0);
  const usize len1 = query_base1 < 0
                         ? 64
                         : min((usize)64, seqlen_q - min((usize)query_base1, seqlen_q));
  const usize prefix = seqlen_k - seqlen_q;
  const usize cache_len = REVERSED
                              ? seqlen_k - (usize)max(query_base0, 0)
                              : min(prefix + (usize)query_base0 + 128, seqlen_k);
  const usize n_blocks = div_ceil(cache_len, (usize)160);
  extern __shared__ __align__(1024) u8 dynamic_shared[];
  Fa3ExactFp8DenseShared<BLOCKED> &shared =
      *reinterpret_cast<Fa3ExactFp8DenseShared<BLOCKED> *>(dynamic_shared);
  if (threadIdx.x == 0) {
    shared.query_ready.init(1);
#pragma unroll
    for (usize stage = 0; stage < 2; stage++)
      shared.value_loaded[stage].init(1);
    barrier_init_fence();
  }
  shared.kv_pipeline.init();
  cg::thread_block_tile<128> group =
      cg::tiled_partition<128>(cg::this_thread_block());
  const usize warpgroup = threadIdx.x / 128;
  const usize tid = threadIdx.x % 128;
  if (warpgroup == 2) {
    warpgroup_reg_dealloc<40>();
    if (tid == 0) {
      async_proxy_fence_shared();
      shared.query_ready.arrive_expect_tx_relaxed(
          6 * Fa3ExactFp8DenseQChunk::tx_bytes);
      auto *q0_chunks = reinterpret_cast<Fa3ExactFp8DenseQChunk *>(
          &shared.query_output[0].query);
      auto *q1_chunks = reinterpret_cast<Fa3ExactFp8DenseQChunk *>(
          &shared.query_output[1].query);
#pragma unroll
      for (usize dim = 0; dim < 3; dim++) {
        query_map.load_async(q0_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, query_base0);
        query_map.load_async(q1_chunks[dim].raw_data(), shared.query_ready,
                             dim * 64, kv_head, query_base1);
      }
    }
    auto key_write = TmaPipelineState<2>::producer_start();
    auto value_write = TmaPipelineState<2>::producer_start();
    for (usize iteration = 0; iteration < n_blocks; iteration++) {
      const usize block = n_blocks - 1 - iteration;
      const usize row = block * 160;
      if (tid == 0) {
        Barrier &ready = shared.kv_pipeline.producer_acquire_key(
            key_write, 3 * Fa3ExactFp8DenseKChunk::tx_bytes);
        auto *chunks = reinterpret_cast<Fa3ExactFp8DenseKChunk *>(
            &shared.key[key_write.stage()]);
#pragma unroll
        for (usize dim = 0; dim < 2; dim++)
          key_map.load_async(chunks[dim].raw_data(), ready, dim * 64,
                             kv_head, row);
        key_pe_map.load_async(chunks[2].raw_data(), ready, 0, row);
      }
      if constexpr (BLOCKED) {
        if (tid == 1) {
          Barrier &ready = shared.kv_pipeline.producer_acquire_value(
              value_write, Fa3ExactFp8DenseVChunk::tx_bytes);
          // Descriptor axes are token32, channel128, head, token-block32.
          // A single four-dimensional box loads all five PV panels directly.
          value_map.load_async(shared.value[value_write.stage()].transposed,
                               ready, 0, 0, kv_head, row / 32);
        }
      } else {
        if (tid == 1) {
          shared.kv_pipeline.value.producer_wait_manual(value_write);
          Barrier &loaded = shared.value_loaded[value_write.stage()];
          loaded.arrive_expect_tx_relaxed(Fa3ExactFp8DenseVChunk::tx_bytes);
          value_map.load_async(shared.value[value_write.stage()].source, loaded,
                               0, kv_head, row);
        }
        shared.value_loaded[value_write.stage()].wait_parity(value_write.phase() ^
                                                             1);
#pragma unroll
        for (usize token_tile = 0; token_tile < 5; token_tile++) {
#pragma unroll
          for (usize value_tile = 0; value_tile < 2; value_tile++)
            fa3_exact_transpose_fp8_64x32(
                shared.value[value_write.stage()].source, token_tile, value_tile,
                shared.value[value_write.stage()].transposed);
        }
        async_proxy_fence_shared();
        named_barrier_sync(6, 128);
        if (tid == 0)
          shared.kv_pipeline.value.producer_commit_manual(value_write);
      }
      key_write.advance();
      value_write.advance();
    }
    return;
  }
  warpgroup_reg_alloc<232>();
  const usize len = warpgroup == 0 ? len0 : len1;
  const int query_row = warpgroup == 0 ? query_base0 : query_base1;
  const usize query_start = REVERSED
                                ? seqlen_k + query_padding - query_tile_base -
                                      (warpgroup == 0 ? 0 : 64)
                                : prefix + (usize)query_row;
  const int batch_pos = query_row;
  const f32 scale_log2 = head_scale * 1.4426950408889634f;
  Fa3CFragmentF32<128> output_acc{};
  Fa3CFragmentF32<160> score_first;
  Fa3ExactProbabilityFp8<160> probability;
  f32 row_max0 = (-1.0f / 0.0f), row_max1 = (-1.0f / 0.0f);
  f32 row_sum0 = 0.0f, row_sum1 = 0.0f;
  f32 correction0 = 0.0f, correction1 = 0.0f;
  f32 *spill = output_spill +
               (((usize)blockIdx.x * gridDim.y + kv_head) * 2 + warpgroup) *
                   64 * 128;
  f32 spill_correction0 = 1.0f, spill_correction1 = 1.0f;
  bool spilled = false;
  auto key_read = TmaPipelineState<2>::consumer_start();
  auto value_read = TmaPipelineState<2>::consumer_start();
  const usize mask_threshold = REVERSED
                                   ? (query_start > 63 ? (query_start - 63) / 160 : 0)
                                   : query_start / 160;
  shared.query_ready.wait_parity(0);
  shared.kv_pipeline.consumer_wait_key(key_read);
  fa3_exact_qk_wgmma_fp8_160(score_first,
                              shared.query_output[warpgroup].query,
                              shared.key[key_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_key(key_read, tid);
  fa3_exact_score_softmax_fp8_160<true, REVERSED>(
      score_first, probability, (n_blocks - 1) * 160, query_start, scale_log2,
      row_max0, row_max1, row_sum0, row_sum1, correction0, correction1);
  key_read.advance();
#pragma unroll 1
  for (usize iteration = 1; iteration < n_blocks; iteration++) {
    const usize block = n_blocks - 1 - iteration;
    Fa3CFragmentF32<160> score;
    shared.kv_pipeline.consumer_wait_key(key_read);
    fa3_exact_qk_wgmma_fp8_160(score,
                                shared.query_output[warpgroup].query,
                                shared.key[key_read.stage()]);
    shared.kv_pipeline.consumer_wait_value(value_read);
    fa3_exact_pv_wgmma_fp8_160(output_acc, probability,
                                shared.value[value_read.stage()]);
    wgmma_wait<1>();
    shared.kv_pipeline.consumer_release_key(key_read, tid);
    if (block >= mask_threshold)
      fa3_exact_score_softmax_fp8_160<true, REVERSED>(
          score, probability, block * 160, query_start, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    else
      fa3_exact_score_softmax_fp8_160<false, REVERSED>(
          score, probability, block * 160, query_start, scale_log2, row_max0,
          row_max1, row_sum0, row_sum1, correction0, correction1);
    wgmma_wait<0>();
    output_acc.fence_operand();
    const bool no_rescale = correction0 == 1.0f && correction1 == 1.0f;
    if (!__all_sync(0xffffffff, no_rescale)) {
      fa3_exact_rescale(output_acc, correction0, correction1);
      if (spilled) {
        spill_correction0 *= correction0;
        spill_correction1 *= correction1;
      }
    }
    if (iteration % 48 == 0) {
      f32 effective_sum0 = row_sum0;
      f32 effective_sum1 = row_sum1;
      effective_sum0 +=
          __shfl_xor_sync(0xffffffff, effective_sum0, 1);
      effective_sum0 +=
          __shfl_xor_sync(0xffffffff, effective_sum0, 2);
      effective_sum1 +=
          __shfl_xor_sync(0xffffffff, effective_sum1, 1);
      effective_sum1 +=
          __shfl_xor_sync(0xffffffff, effective_sum1, 2);
      const bool row_needs_spill =
          effective_sum0 >= 1048576.0f || effective_sum1 >= 1048576.0f;
      const bool flush_spill =
          spilled || __any_sync(0xffffffff, row_needs_spill);
      if (flush_spill) {
        if (spilled) {
          fa3_exact_rescale_spill(spill, tid, spill_correction0,
                                  spill_correction1);
          fa3_exact_flush_fp8_output(output_acc, spill, tid);
        } else {
          fa3_exact_store_fp8_output(output_acc, spill, tid);
          spilled = true;
        }
        spill_correction0 = 1.0f;
        spill_correction1 = 1.0f;
      }
    }
    probability.fence_operand();
    shared.kv_pipeline.consumer_release_value(value_read, tid);
    key_read.advance();
    value_read.advance();
  }
  if (spilled)
    fa3_exact_rescale_spill(spill, tid, spill_correction0,
                            spill_correction1);
  shared.kv_pipeline.consumer_wait_value(value_read);
  fa3_exact_pv_wgmma_fp8_160(output_acc, probability,
                              shared.value[value_read.stage()]);
  wgmma_wait<0>();
  shared.kv_pipeline.consumer_release_value(value_read, tid);
  output_acc.fence_operand();
  if (spilled)
    fa3_exact_merge_fp8_output(output_acc, spill, tid);
  // FP8 WGMMA has the same accumulator channel layout as BF16. The V
  // transpose already produces that layout; a second permutation swaps
  // channel-index bits 0 and 3 and corrupts the attention output.
  row_sum0 += __shfl_xor_sync(0xffffffff, row_sum0, 1);
  row_sum0 += __shfl_xor_sync(0xffffffff, row_sum0, 2);
  row_sum1 += __shfl_xor_sync(0xffffffff, row_sum1, 1);
  row_sum1 += __shfl_xor_sync(0xffffffff, row_sum1, 2);
  auto &rows = *reinterpret_cast<f32(*)[16][4]>(output_acc.data);
#pragma unroll
  for (usize fragment = 0; fragment < 16; fragment++) {
    rows[fragment][0] /= row_sum0;
    rows[fragment][1] /= row_sum0;
    rows[fragment][2] /= row_sum1;
    rows[fragment][3] /= row_sum1;
  }
  const usize leading = REVERSED && batch_pos < 0 ? (usize)-batch_pos : 0;
  if constexpr (REVERSED) {
    if (leading > 0) {
      // TMA stores require a nonnegative tile origin. Remap only the live
      // leading rows from registers, without an extra global output buffer.
#pragma unroll
      for (usize reg = 0; reg < 64; reg++) {
        const usize row = Fa3CFragmentF32<128>::row(tid, reg);
        if (row >= leading) {
          const usize col = Fa3CFragmentF32<128>::col(tid, reg);
          shared.query_output[warpgroup].output.set(
              row - leading, col, (bf16)output_acc.data[reg]);
        }
      }
    } else {
      fa3_store_fragment_bf16_plain(output_acc,
                                  shared.query_output[warpgroup].output);
    }
  } else {
    fa3_store_fragment_bf16_plain(output_acc,
                                shared.query_output[warpgroup].output);
  }
  async_proxy_fence_shared();
  group.sync();
  if (tid == 0 && len > leading) {
    attn_map.tiles[len - leading - 1].store_async(
        shared.query_output[warpgroup].output.raw_data(), 0, kv_head,
        max(batch_pos, 0));
    tma_store_commit();
    tma_store_wait_read<0>();
  }
}
