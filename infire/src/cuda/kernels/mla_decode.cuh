#pragma once

// ---------------------------------------------------------------------------
// flash_attention_mla_wgmma2 -- WGMMA absorbed MLA decode attention. Reads
// the shared MQA latent cache directly on tensor cores, replacing the former
// warp-per-head decode kernels.
//
// Per decode row r, head h, key token t:
//   score = q_absorbed[r,h] . [kv_c[t] | k_pe[t]]   (576-dim dot)
//   o_latent[r,h] = softmax(score) . kv_c[t]        (512-dim output)
//
// Rectangular grid = (physical partial splits, n decode rows), scheduling
// 32-key split-K blocks and writing the fixed-stride layout consumed by
// `flash_attention_mla_reduce`. One producer warpgroup drives a four-stage TMA
// ring. Consumer warpgroup 0 owns QK, softmax, and the first 256 value columns;
// warpgroup 1 consumes the shared probability tile for the second 256 value
// columns. The latent key row doubles as the value row.
// ---------------------------------------------------------------------------

constexpr usize MLA_DECODE_KV_LORA = 512;
constexpr usize MLA_DECODE_QK = 576; // kv_c (512) + k_pe (64)
constexpr usize MLA_DECODE_BN = 32;  // keys per block
constexpr usize MLA_DECODE_BOXES = MLA_DECODE_QK / 64;
constexpr usize MLA_DECODE_STAGE_TX = MLA_DECODE_BN * MLA_DECODE_QK * 2;

using MlaDecodeQkTile = Fa3SharedBf16Tile<Majority::K, 64, MLA_DECODE_QK>;

// One 32-key stage of the latent ring: 9 contiguous 32x64 Swizzle128B TMA
// boxes; addressed as a K-major [32, 576] tile for the QK WGMMA (B operand)
// and, for columns [0,512), as MN-major [256, 32] halves for the PV WGMMA.
struct MlaDecodeKStage {
  alignas(1024) bf16 data[MLA_DECODE_BN * MLA_DECODE_QK];
  using Layout = Fa3Bf16Sw128Layout<Majority::K, MLA_DECODE_BN, MLA_DECODE_QK>;

  __device__ u64 descriptor(usize k_offset) {
    return Layout::descriptor(data, k_offset);
  }
};

using MlaDecodeVTile = Fa3SharedBf16Tile<Majority::MN, 256, MLA_DECODE_BN>;
using MlaDecodeTmaChunk =
    SharedMemoryTile<bf16, 32, 64, Swizzle::Swizzle128B, Majority::K>;

constexpr usize MLA_DECODE_FP8_QK = MLA_DECODE_QK;
constexpr usize MLA_DECODE_FP8_BN = 64;

template <Majority MAJ, usize MN, usize K> struct MlaDecodeFp8Layout {
  static_assert(MAJ == Majority::K ? MN % 8 == 0 : MN % 128 == 0);
  static_assert(K % 8 == 0);

  __device__ static constexpr usize logical_offset(usize mn, usize k) {
    if constexpr (MAJ == Majority::K)
      return (mn % 8) * 128 + (k % 128) + (mn / 8) * 1024 +
             (k / 128) * MN * 128;
    else
      return (mn % 128) + (k % 8) * 128 + (mn / 128) * K * 128 +
             (k / 8) * 1024;
  }

  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    const usize offset = logical_offset(mn, k);
    return offset ^ ((offset & 0x380) >> 3);
  }

  __device__ static constexpr usize leading_bytes() {
    if constexpr (MAJ == Majority::K)
      return 16;
    else if constexpr (MN == 128)
      return 0;
    else
      return K * 128;
  }

  __device__ static u64 descriptor(u8 *data, usize k_offset) {
    data += physical_offset(0, k_offset);
    const u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(leading_bytes()) << 16;
    descriptor |= matrix_descriptor_encode(1024) << 32;
    descriptor |= 1llu << 62;
    return descriptor;
  }

  __device__ static constexpr u64 descriptor_step(usize k_offset) {
    return matrix_descriptor_encode(physical_offset(0, k_offset) * sizeof(u8));
  }
};

template <usize MN> struct MlaDecodeFp8KSw64Layout {
  static_assert(MN % 8 == 0);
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

template <usize MN> struct MlaDecodeFp8KSw32Layout {
  static_assert(MN % 8 == 0);
  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    const usize offset = (mn % 8) * 32 + k + (mn / 8) * 256;
    return offset ^ ((offset & 0x80) >> 3);
  }
  __device__ static u64 descriptor(u8 *data) {
    const u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(16) << 16;
    descriptor |= matrix_descriptor_encode(256) << 32;
    descriptor |= 3llu << 62;
    return descriptor;
  }
};

struct MlaDecodeQTileFp8 {
  alignas(1024) u8 data[64 * MLA_DECODE_FP8_QK];
  using Layout = MlaDecodeFp8KSw64Layout<64>;
  __device__ u64 descriptor(usize k_offset) {
    return Layout::descriptor(data, k_offset);
  }
};

struct MlaDecodeKStageFp8 {
  alignas(1024) u8 data[MLA_DECODE_FP8_BN * MLA_DECODE_FP8_QK];
  using Layout = MlaDecodeFp8KSw64Layout<MLA_DECODE_FP8_BN>;
  __device__ u64 descriptor(usize k_offset) {
    return Layout::descriptor(data, k_offset);
  }
};

struct MlaDecodeVTileFp8 {
  u8 data[256 * 64];
  using Layout = MlaDecodeFp8KSw64Layout<256>;
  __device__ u64 descriptor(usize k_offset = 0) {
    return Layout::descriptor(data, k_offset);
  }
};

struct MlaDecodePTileFp8 {
  alignas(16) u8 data[128][MLA_DECODE_FP8_BN / 2];
};

template <usize N> struct MlaDecodeProbabilityFp8 {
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

__device__ __forceinline__ void mla_decode_transpose_fp8_64x64(
    const u8 *source, usize tile, u8 *destination) {
  const usize tid = threadIdx.x % 128;
  const usize src0 = (tid % 32) * 64 + (tid / 32) * 16;
  const usize dst0 = (tid / 32) * 1024 + (tid % 8) * 128 +
                     ((tid / 8) % 2) * 64 + ((tid / 16) % 2) * 16;
  u32 registers[8];
  usize physical = MlaDecodeKStageFp8::Layout::physical_offset(
      src0 / 64, tile * 64 + src0 % 64);
  u32 address = static_cast<u32>(__cvta_generic_to_shared(source + physical));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(registers[0]), "=r"(registers[1]), "=r"(registers[2]),
        "=r"(registers[3])
      : "r"(address));
  physical = MlaDecodeKStageFp8::Layout::physical_offset(
      (src0 + 2048) / 64, tile * 64 + (src0 + 2048) % 64);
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

template <bool FP8_CACHE, usize N> struct MlaDecodeProbability {
  using type = Fa3AFragmentBf16<N>;
};
template <usize N> struct MlaDecodeProbability<true, N> {
  using type = MlaDecodeProbabilityFp8<N>;
};

// (fa3_primitives.cuh #undefs WGMMA_BIND, so re-define it for the expansions.)
#define WGMMA_BIND(i) , "+f"(d[i])

// m64n256k16 RS WGMMA (f32 accumulator, bf16 register-A): the PV GEMM over one
// consumer warpgroup's 256-wide value half. ptx.cuh provides the 128-register
// operand macros; this is the fa3_wgmma128_rs pattern extended to BN=256.
template <bool INIT, bool TransB>
__device__ __forceinline__ void
mla_decode_wgmma256_rs(Fa3CFragmentF32<256> &accumulator, const u32 (&a)[4],
                       u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{" WGMMA_RS_128 "}, {%128, %129, %130, %131}, %132, p, %134, %135, "
      "%136;\n"
      "}\n"
      : WGMMA_OUT_128
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b),
        "r"((int)(INIT ? 0 : 1)), "n"(1), "n"(1), "n"((int)TransB));
}

// m64n32k16 SS WGMMA: one QK slice (the score tile is [64 query rows, 32
// keys]). Same operand order as fa3_wgmma64_ss.
template <bool INIT>
__device__ __forceinline__ void
mla_decode_wgmma32_ss(Fa3CFragmentF32<32> &accumulator, u64 desc_a, u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{" WGMMA_RS_16 "}, %16, %17, p, %19, %20, %21, %22;\n"
      "}\n"
      : WGMMA_OUT_16
      : "l"(desc_a), "l"(desc_b), "r"((int)(INIT ? 0 : 1)), "n"(1), "n"(1),
        "n"(0), "n"(0));
}

#undef WGMMA_BIND

// QK WGMMA: score[64, 32] = Q[64, 576] @ K[32, 576]^T over 36 k16 slices.
// Mirrors fa3_ss_wgmma (descriptor stepping off the slice-0 base, post-commit
// accumulator fence).
template <bool INIT>
__device__ __forceinline__ void
mla_decode_qk_wgmma(Fa3CFragmentF32<MLA_DECODE_BN> &score, MlaDecodeQkTile &q,
                    MlaDecodeKStage &k) {
  using ALayout = Fa3Bf16Sw128Layout<Majority::K, 64, MLA_DECODE_QK>;
  using BLayout = MlaDecodeKStage::Layout;
  score.fence_operand();
  wgmma_fence();
  const u64 desc_a0 = q.descriptor(0);
  const u64 desc_b0 = k.descriptor(0);
  mla_decode_wgmma32_ss<INIT>(score, desc_a0, desc_b0);
#pragma unroll
  for (usize slice = 1; slice < MLA_DECODE_QK / 16; slice++) {
    u64 desc_a = desc_a0 + ALayout::descriptor_step(16 * slice);
    u64 desc_b = desc_b0 + BLayout::descriptor_step(16 * slice);
    mla_decode_wgmma32_ss<false>(score, desc_a, desc_b);
  }
  wgmma_commit();
  score.fence_operand();
}

#define WGMMA_BIND(i) , "+f"(d[i])

template <bool INIT>
__device__ __forceinline__ void mla_decode_wgmma64_fp8_ss(
    Fa3CFragmentF32<MLA_DECODE_FP8_BN> &accumulator, u64 desc_a,
    u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{" WGMMA_RS_32 "}, %32, %33, p, %35, %36;\n"
      "}\n"
      : WGMMA_OUT_32
      : "l"(desc_a), "l"(desc_b), "r"((int)(INIT ? 0 : 1)), "n"(1),
        "n"(1));
}

template <bool INIT>
__device__ __forceinline__ void mla_decode_qk_wgmma_fp8(
    Fa3CFragmentF32<MLA_DECODE_FP8_BN> &score, MlaDecodeQTileFp8 &q,
    MlaDecodeKStageFp8 &k) {
  score.fence_operand();
  wgmma_fence();
  const u64 desc_a0 = q.descriptor(0);
  const u64 desc_b0 = k.descriptor(0);
  mla_decode_wgmma64_fp8_ss<INIT>(score, desc_a0, desc_b0);
#pragma unroll
  for (usize slice = 1; slice < MLA_DECODE_QK / 32; slice++) {
    const u64 desc_a = desc_a0 +
                       MlaDecodeQTileFp8::Layout::descriptor_step(32 * slice);
    const u64 desc_b = desc_b0 +
                       MlaDecodeKStageFp8::Layout::descriptor_step(32 * slice);
    mla_decode_wgmma64_fp8_ss<false>(score, desc_a, desc_b);
  }
  wgmma_commit();
  score.fence_operand();
}

// PV WGMMA: output[64, 256] += P[64, 32] @ V[32, 256], V held as an MN-major
// [256, 32] tile (four contiguous 32x64 Swizzle128B boxes of the K stage).
// One commit group per call so the mainloop's wgmma_wait<1> leaves exactly the
// PV in flight (matching the prefill kernel's QK(i)/PV(i-1) overlap).
template <bool INIT>
__device__ __forceinline__ void
mla_decode_pv_wgmma(Fa3CFragmentF32<256> &accumulator,
                    Fa3AFragmentBf16<MLA_DECODE_BN> &a, MlaDecodeVTile &b) {
  using BLayout = Fa3Bf16Sw128Layout<Majority::MN, 256, MLA_DECODE_BN>;
  a.fence_operand();
  accumulator.fence_operand();
  wgmma_fence();
  const auto &packed =
      *reinterpret_cast<const u32(*)[MLA_DECODE_BN / 16][4]>(a.data);
  const u64 desc_b0 = b.descriptor(0);
  mla_decode_wgmma256_rs<INIT, true>(accumulator, packed[0], desc_b0);
#pragma unroll
  for (usize slice = 1; slice < MLA_DECODE_BN / 16; slice++) {
    u64 desc_b = desc_b0 + BLayout::descriptor_step(16 * slice);
    mla_decode_wgmma256_rs<false, true>(accumulator, packed[slice], desc_b);
  }
  wgmma_commit();
  // Post-commit operand fences (C then A), mirroring fa3_rs_wgmma.
  accumulator.fence_operand();
  a.fence_operand();
}

template <bool INIT>
__device__ __forceinline__ void mla_decode_wgmma256_fp8_rs(
    Fa3CFragmentF32<256> &accumulator, const u32 (&a)[4], u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{" WGMMA_RS_128 "}, {%128, %129, %130, %131}, %132, p, %134, "
      "%135;\n"
      "}\n"
      : WGMMA_OUT_128
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b),
        "r"((int)(INIT ? 0 : 1)), "n"(1), "n"(1));
}

template <bool INIT>
__device__ __forceinline__ void mla_decode_pv_wgmma_fp8(
    Fa3CFragmentF32<256> &accumulator,
    MlaDecodeProbabilityFp8<MLA_DECODE_FP8_BN> &a,
    MlaDecodeVTileFp8 &b) {
  a.fence_operand();
  accumulator.fence_operand();
  wgmma_fence();
  const auto &packed = *reinterpret_cast<const u32(*)[2][4]>(a.data);
  mla_decode_wgmma256_fp8_rs<INIT>(accumulator, packed[0], b.descriptor());
  mla_decode_wgmma256_fp8_rs<false>(accumulator, packed[1],
                                    b.descriptor(32));
  wgmma_commit();
  accumulator.fence_operand();
  a.fence_operand();
}

#undef WGMMA_BIND

// Mask + online softmax over one 64x32 score tile, producing the register-A
// P fragment for the PV WGMMA. Decode rows are independent single-token
// sequences that all attend [0, k_len) of the SAME cache slot here (one CTA =
// one decode row), so the mask is a per-column bound only -- no diagonal.
// The P writes stay scalar to avoid ptxas C7513 pipeline serialization.
template <bool FP8_CACHE, bool MASKED, usize N>
__device__ __forceinline__ void mla_decode_score_softmax(
    Fa3CFragmentF32<N> &score,
    typename MlaDecodeProbability<FP8_CACHE, N>::type &probability,
    usize key_start, usize k_len, f32 scale_log2, f32 &row_max0,
    f32 &row_max1, f32 &row_sum0, f32 &row_sum1, f32 &correction0,
    f32 &correction1) {
  constexpr usize FRAGMENTS = N / 8;
  usize tid = threadIdx.x % 128;
  usize lane = tid % 32;
  usize key_lane = 2 * (lane % 4);
  auto &scores = *reinterpret_cast<f32(*)[FRAGMENTS][4]>(score.data);
  f32 tile_max0 = (-1.0f / 0.0f);
  f32 tile_max1 = (-1.0f / 0.0f);
#pragma unroll
  for (usize fragment = 0; fragment < FRAGMENTS; fragment++) {
    if constexpr (MASKED) {
      usize key = key_start + 8 * fragment + key_lane;
      f32 s00 = key < k_len ? scores[fragment][0] : (-1.0f / 0.0f);
      f32 s01 = key + 1 < k_len ? scores[fragment][1] : (-1.0f / 0.0f);
      f32 s10 = key < k_len ? scores[fragment][2] : (-1.0f / 0.0f);
      f32 s11 = key + 1 < k_len ? scores[fragment][3] : (-1.0f / 0.0f);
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
  for (usize fragment = 0; fragment < FRAGMENTS; fragment++) {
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
    if constexpr (FP8_CACHE) {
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
  if constexpr (FP8_CACHE)
    probability.permute_for_a();
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 1);
  tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 2);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 1);
  tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 2);
  row_sum0 = row_sum0 * correction0 + tile_sum0;
  row_sum1 = row_sum1 * correction1 + tile_sum1;
}

__device__ __forceinline__ void
mla_decode_rescale(Fa3CFragmentF32<256> &output, f32 correction0,
                   f32 correction1) {
  auto &rows = *reinterpret_cast<f32(*)[32][4]>(output.data);
#pragma unroll
  for (usize fragment = 0; fragment < 32; fragment++) {
    rows[fragment][0] *= correction0;
    rows[fragment][1] *= correction0;
    rows[fragment][2] *= correction1;
    rows[fragment][3] *= correction1;
  }
}

// ===========================================================================
// flash_attention_mla_wgmma2 -- v2: cross-warpgroup role split.
//
// v1 computes the QK scores and softmax redundantly in BOTH consumer
// warpgroups (each needs its own register P fragment for its RS PV). That
// duplication costs ~1/3 of the tensor-pipe time per block, and the softmax's
// SFU/f32 chain is only half-covered by the in-flight PV (the one legal
// overlap window -- any WGMMA issue interleaved with the softmax reproduces
// the ptxas C7511 DEPBAR-per-slice serialization, measured). v2 instead:
//
//   * wg0 owns the whole QK+softmax chain (single online-softmax state, no
//     cross-warpgroup max/sum exchange) AND the PV for value columns
//     [0,256) -- its PV reuses its own register P (RS WGMMA, as v1).
//   * wg1 owns the PV for value columns [256,512) via register-A WGMMA, reading
//     P from a double-buffered plain smem tile that wg0 publishes with scalar
//     stores (named-barrier turnstile). wg1 never touches Q or the scores.
//
// Per-block tensor-pipe work drops from (2*QK + 2*PV) to (QK + 2*PV), and
// wg0's softmax runs while wg1's PV occupies the tensor pipe. Everything else
// (ring, TMA boxes, masking, split-K partials, stores) is identical to v1.
// ===========================================================================

constexpr u32 MLA2_BAR_SP_FULL0 = 2; // sP[0] published (wg0 arrive, wg1 sync)
constexpr u32 MLA2_BAR_SP_FULL1 = 3;
constexpr u32 MLA2_BAR_SP_EMPTY0 = 4; // sP[0] consumed (wg1 arrive, wg0 sync)
constexpr u32 MLA2_BAR_SP_EMPTY1 = 5;
constexpr u32 MLA2_BAR_EPILOGUE = 7;  // row_sum exchange (single-pass store)

// The P exchange buffer: P[64, 32] in PLAIN row-major smem (no swizzle, no
// descriptors): wg0 publishes with scalar stores, wg1 reads back into its
// register-A fragment with scalar loads. The volumes are tiny (16 bf16 per
// thread per block) and the conventions are trivially consistent -- unlike
// the stmatrix + SS-descriptor path, whose A-operand layout for a [64,32]
// K-major tile does not match the C-fragment store conventions (measured:
// rows off by the fragment v1 bit).

constexpr usize MLA2_STAGES = 4;
constexpr u32 MLA2_BAR_FP8_CONVERT = 6;
using MlaDecodeFp8TmaChunk64 = SharedMemoryTile<
    u8, MLA_DECODE_FP8_BN, 64, Swizzle::Swizzle64B, Majority::K>;

template <bool FP8_CACHE> struct MlaDecode2Shared;

template <> struct MlaDecode2Shared<false> {
  static constexpr usize STAGES = MLA2_STAGES;
  MlaDecodeQkTile query;
  MlaDecodeKStage kv[STAGES];
  bf16 sp[2][64 * MLA_DECODE_BN];
  f32 sp_corr[2][64];
  f32 row_sum[64];
  TmaPipelineNoCluster<STAGES, 2> kv_pipeline;
  Barrier query_ready;
};

template <> struct MlaDecode2Shared<true> {
  static constexpr usize STAGES = 2;
  static constexpr usize KEY_STAGES = 3;
  MlaDecodeQTileFp8 query;
  MlaDecodeKStageFp8 kv[KEY_STAGES];
  alignas(1024) u8 values[STAGES][2][256 * 64];
  MlaDecodePTileFp8 sp[2];
  f32 sp_corr[2][64];
  f32 row_sum[64];
  // Only QK owns raw keys; both PV consumers own the transposed value ring.
  TmaPipelineNoCluster<KEY_STAGES, 1> key_pipeline;
  TmaPipelineNoCluster<STAGES, 2> kv_pipeline;
  Barrier query_ready;
};

using MlaDecodeFp8KeyState =
    TmaPipelineState<MlaDecode2Shared<true>::KEY_STAGES>;

// FP8 raw keys and transposed values have independent ring lifetimes.
template <bool FP8_CACHE, bool FP8_WGMMA> struct MlaDecodeKeyTile {
  using type = MlaDecodeTmaChunk;
};
template <> struct MlaDecodeKeyTile<true, true> {
  using type = MlaDecodeFp8TmaChunk64;
};

static_assert(sizeof(MlaDecode2Shared<false>) <= 231168);
static_assert(sizeof(MlaDecode2Shared<true>) <= 231168);

// Runtime proportional split allocation for the rectangular scheduler.
// Positions are token indices, so each row has at least one 32-key block. Keep
// the multiplication and aggregate in u64 even though CUDA `usize` is u32 in
// this translation unit.
__device__ __forceinline__ usize mla_decode_active_splits(
    const PromptParams *__restrict__ params, usize row, u32 adaptive_budget,
    usize num_rows, usize splits, usize block_tokens) {
  if (adaptive_budget == 0)
    return splits;

  u64 all_blocks = 0;
  for (usize r = 0; r < num_rows; r++) {
    const u64 row_tokens = (u64)params[r].position + 1;
    all_blocks += (row_tokens + block_tokens - 1) / block_tokens;
  }
  const u64 row_tokens = (u64)params[row].position + 1;
  const u64 row_blocks =
      (row_tokens + block_tokens - 1) / block_tokens;
  u64 proportional = (u64)adaptive_budget * row_blocks / all_blocks;
  if (proportional < 1)
    proportional = 1;
  if (proportional > (u64)splits)
    proportional = splits;
  return (usize)proportional;
}

// Raw keys can be reused as soon as QK completes, independently of the two
// value consumers. Three key stages fit alongside two transposed-value stages
// and let TMA run ahead without waiting for the current value transpose.
__device__ __forceinline__ void mla_decode_fp8_prefetch(
    MlaDecode2Shared<true> &shared,
    const TmaMap<MlaDecodeFp8TmaChunk64> &key_map,
    const u32 *__restrict__ slot_map, usize cache_layer, usize block,
    const MlaDecodeFp8KeyState &state, usize tid) {
  if (tid == 0) {
    constexpr usize BN = MLA_DECODE_FP8_BN;
    const usize key_start = block * BN;
    const u32 page = slot_map[key_start / PAGE_TOKENS];
    const usize pip = key_start % PAGE_TOKENS;
    Barrier &loaded = shared.key_pipeline.producer_acquire(
        state, BN * MLA_DECODE_FP8_QK);
#pragma unroll
    for (usize chunk = 0; chunk < MLA_DECODE_FP8_QK / 64; chunk++)
      key_map.load_async(shared.kv[state.stage()].data + chunk * BN * 64,
                         loaded, chunk * 64, pip, cache_layer, page);
  }
}

__device__ __forceinline__ void mla_decode_fp8_produce(
    MlaDecode2Shared<true> &shared, MlaDecodeFp8KeyState &key_read,
    TmaPipelineState<2> &state, usize tid) {
  const usize stage = state.stage();
  // Every transposing thread must observe both ownership and TMA completion.
  shared.kv_pipeline.producer_wait_manual(state);
  shared.key_pipeline.consumer_wait(key_read);
#pragma unroll
  for (usize tile = 0; tile < MLA_DECODE_KV_LORA / 64; tile++) {
    const usize half = tile / 4;
    const usize value_tile = tile % 4;
    mla_decode_transpose_fp8_64x64(
        shared.kv[key_read.stage()].data, tile,
        shared.values[stage][half] + value_tile * 4096);
  }
  async_proxy_fence_shared();
  named_barrier_sync(MLA2_BAR_FP8_CONVERT, 128);
  if (tid == 0)
    shared.kv_pipeline.producer_commit_manual(state);
  key_read.advance();
  state.advance();
}

template <bool FP8_CACHE, bool FP8_WGMMA, bool EARLY_QK = true>
__global__ __launch_bounds__(384, 1) void flash_attention_mla_wgmma2(
    const __grid_constant__
        TmaMap<typename MlaDecodeKeyTile<FP8_WGMMA, FP8_WGMMA>::type> query_map,
    const __grid_constant__
        TmaMap<typename MlaDecodeKeyTile<FP8_CACHE, FP8_WGMMA>::type> key_map,
    bf16 *__restrict__ attn_out,
    const __grid_constant__ usize attn_out_stride,
    f32 *__restrict__ partial_o, f32 *__restrict__ partial_m,
    f32 *__restrict__ partial_l,
    const __grid_constant__ usize total_cache_layers,
    const __grid_constant__ usize cache_layer,
    const __grid_constant__ f32 head_dim_rsqrt,
    const PromptParams *__restrict__ params,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ usize num_heads,
    const __grid_constant__ usize alloc_map_pages,
    const __grid_constant__ usize q_box_rows,
    const __grid_constant__ u32 adaptive_budget,
    const __grid_constant__ usize num_rows) {
  static_assert(FP8_CACHE == FP8_WGMMA);
  constexpr usize BN = FP8_WGMMA ? MLA_DECODE_FP8_BN : MLA_DECODE_BN;
  using Shared = MlaDecode2Shared<FP8_WGMMA>;
  constexpr usize STAGES = Shared::STAGES;

  // The host keeps decode rows sorted longest-first. For adaptive batches,
  // reverse only the grid-to-row mapping so CUDA schedules short rows first;
  // this prevents a single long row from monopolizing the earliest CTA waves.
  const usize row = adaptive_budget > 0 ? gridDim.y - 1 - blockIdx.y : blockIdx.y;
  const usize split = blockIdx.x;
  const usize splits = gridDim.x;
  const usize active_splits =
      mla_decode_active_splits(params, row, adaptive_budget, num_rows, splits, BN);

  const usize total = (usize)params[row].position + 1;
  const usize total_blocks = div_ceil(total, (usize)BN);
  const bool active_split = split < active_splits;
  const usize blocks_per_split = div_ceil(total_blocks, active_splits);
  const usize block_lo =
      active_split ? min(split * blocks_per_split, total_blocks) : total_blocks;
  const usize block_hi = min(block_lo + blocks_per_split, total_blocks);
  const usize lo = block_lo * BN;
  const usize hi = min(block_hi * BN, total);
  const usize n_blocks = block_hi - block_lo;

  extern __shared__ __align__(1024) u8 dynamic_shared[];
  Shared &shared = *reinterpret_cast<Shared *>(dynamic_shared);

  const usize warpgroup = threadIdx.x / 128;
  const usize tid = threadIdx.x % 128;

  if (n_blocks == 0) {
    // Empty split fast path (before any barrier/smem init): neutral m/l
    // partials only (the physical reduce skips their l == 0 partial_o reads).
    if (warpgroup == 0) {
      const usize warp = tid / 32;
      const usize lane = tid % 32;
      const usize r0 = 16 * warp + lane / 4;
      const usize r1 = r0 + 8;
      if (lane % 4 == 0) {
        if (r0 < num_heads) {
          const usize idx = (row * num_heads + r0) * splits + split;
          partial_m[idx] = -1e30f;
          partial_l[idx] = 0.0f;
        }
        if (r1 < num_heads) {
          const usize idx = (row * num_heads + r1) * splits + split;
          partial_m[idx] = -1e30f;
          partial_l[idx] = 0.0f;
        }
      }
    }
    return;
  }

  if (threadIdx.x == 0) {
    shared.query_ready.init(1);
    barrier_init_fence();
  }
  shared.kv_pipeline.init();
  if constexpr (FP8_WGMMA)
    shared.key_pipeline.init();
  const u32 *__restrict__ slot_map =
      &page_alloc_map[(usize)params[row].cache_slot * alloc_map_pages];

  if (warpgroup == 2) {
    warpgroup_reg_dealloc<24>();
    if constexpr (!FP8_WGMMA) {
      if (tid == 0) {
        async_proxy_fence_shared();
        // The Q tile only ever uses its first `num_heads` rows; the TMA box
        // height (q_box_rows, >= num_heads) is trimmed at launch so the
        // descriptor loads 4x fewer smem rows. Stale smem rows are contained
        // by the r < num_heads store-out guard (WGMMA rows are independent).
        shared.query_ready
            .arrive_expect_tx_relaxed(MLA_DECODE_QK * q_box_rows * 2);
        const usize q_row = row * num_heads;
        for (usize c = 0; c < MLA_DECODE_BOXES; c++)
          query_map.load_async(shared.query.data + c * 4096,
                               shared.query_ready, c * 64, q_row);
      }
    } else if (tid == 0) {
      async_proxy_fence_shared();
      shared.query_ready.arrive_expect_tx_relaxed(MLA_DECODE_QK * q_box_rows);
      const usize q_row = row * num_heads;
#pragma unroll
      for (usize chunk = 0; chunk < MLA_DECODE_QK / 64; chunk++)
        query_map.load_async(shared.query.data + chunk * 64 * 64,
                             shared.query_ready, chunk * 64, q_row);
    }
    auto state = TmaPipelineState<STAGES>::producer_start();
    if constexpr (!FP8_CACHE) {
      if (tid == 0) {
        for (usize b = block_lo; b < block_hi; b++) {
          const usize key_start = b * BN;
          const u32 page = slot_map[key_start / PAGE_TOKENS];
          const usize pip = key_start % PAGE_TOKENS;
          Barrier &ready =
              shared.kv_pipeline.producer_acquire(state, MLA_DECODE_STAGE_TX);
          bf16 *dst = shared.kv[state.stage()].data;
          for (usize c = 0; c < MLA_DECODE_BOXES; c++)
            key_map.load_async(dst + c * 2048, ready, c * 64, pip,
                               cache_layer, page);
          state.advance();
        }
      }
    } else {
      auto key_write = MlaDecodeFp8KeyState::producer_start();
      auto key_read = MlaDecodeFp8KeyState::consumer_start();
      for (usize b = block_lo; b < min(block_hi, block_lo + Shared::KEY_STAGES);
           b++) {
        mla_decode_fp8_prefetch(shared, key_map, slot_map, cache_layer, b,
                                key_write, tid);
        key_write.advance();
      }
      for (usize b = block_lo; b < block_hi; b++) {
        mla_decode_fp8_produce(shared, key_read, state, tid);
        if (b + Shared::KEY_STAGES < block_hi) {
          mla_decode_fp8_prefetch(shared, key_map, slot_map, cache_layer,
                                  b + Shared::KEY_STAGES, key_write, tid);
          key_write.advance();
        }
      }
    }
    return;
  }

  warpgroup_reg_alloc<240>();
  const usize wg = warpgroup; // 0 = QK/softmax/PV-half-0; 1 = PV-half-1

  const f32 scale_log2 = head_dim_rsqrt * 1.4426950408889634f;

  if (wg == 0) {
    // ---------------------------------------------------------------
    // wg0: QK + online softmax + P publish + PV over value cols [0,256).
    // ---------------------------------------------------------------
    shared.query_ready.wait_parity(0);

    Fa3CFragmentF32<BN> score;
    typename MlaDecodeProbability<FP8_WGMMA, BN>::type probability;
    Fa3CFragmentF32<256> output_acc{};
    f32 row_max0 = (-1.0f / 0.0f), row_max1 = (-1.0f / 0.0f);
    f32 row_sum0 = 0.0f, row_sum1 = 0.0f;
    f32 correction0 = 0.0f, correction1 = 0.0f;

    auto kv_read = TmaPipelineState<STAGES>::consumer_start();
    auto kv_release = TmaPipelineState<STAGES>::consumer_start();
    auto key_read = MlaDecodeFp8KeyState::consumer_start();

#pragma unroll 1
    for (usize i = 0; i < n_blocks; i++) {
      // Raw FP8 keys are ready independently of the producer's value transpose.
      // Start QK while that transpose runs; BF16 still shares one key/value ring.
      if constexpr (!FP8_WGMMA || !EARLY_QK)
        shared.kv_pipeline.consumer_wait(kv_read);
      const usize kv_stage = kv_read.stage();
      if constexpr (FP8_WGMMA) {
        shared.key_pipeline.consumer_wait(key_read);
        mla_decode_qk_wgmma_fp8<true>(score, shared.query,
                                     shared.kv[key_read.stage()]);
      } else {
        mla_decode_qk_wgmma<true>(score, shared.query, shared.kv[kv_stage]);
      }
      // Drains QK_i and (last iteration's) PV_{i-1}-local.
      wgmma_wait<0>();
      if constexpr (FP8_WGMMA) {
        // Keep the raw key alive until BOTH QK and the transpose have finished.
        // This wait also establishes async-proxy visibility before local PV.
        if constexpr (EARLY_QK)
          shared.kv_pipeline.consumer_wait(kv_read);
        shared.key_pipeline.consumer_release(key_read, tid);
        key_read.advance();
      }
      if (i > 0) {
        // wg0's reads of stage i-1 are complete (QK and local PV).
        shared.kv_pipeline.consumer_release(kv_release, tid);
        kv_release.advance();
      }
      score.fence_operand();
      const usize key_start = lo + i * BN;
      if (key_start + BN > hi) {
        mla_decode_score_softmax<FP8_WGMMA, true>(score, probability, key_start, hi,
                                       scale_log2, row_max0, row_max1,
                                       row_sum0, row_sum1, correction0,
                                       correction1);
      } else {
        mla_decode_score_softmax<FP8_WGMMA, false>(score, probability, key_start, hi,
                                        scale_log2, row_max0, row_max1,
                                        row_sum0, row_sum1, correction0,
                                        correction1);
      }
      // Publish P_i to sP[i%2] for wg1 (double-buffered; the first two
      // blocks skip the empty-side sync since nothing has been consumed yet).
      if (i >= 2)
        named_barrier_sync(i % 2 == 0 ? MLA2_BAR_SP_EMPTY0 : MLA2_BAR_SP_EMPTY1,
                           256);
      // Publish P_i as a plain row-major tile (packed bf16x2 stores; the
      // fragment element positions are the C-fragment row/col formulas, and
      // reg pairs (2t, 2t+1) are column-adjacent). bar.arrive has CTA-scope
      // release semantics, so wg1's sync on FULL sees every wg0 thread's
      // stores (no separate wg0-internal barrier needed -- same handoff
      // pattern as Fa3PersistentScheduler's shared_work).
      if constexpr (FP8_WGMMA) {
        *reinterpret_cast<uint4 *>(&shared.sp[i % 2].data[tid][0]) =
            *reinterpret_cast<const uint4 *>(&probability.data[0]);
        *reinterpret_cast<uint4 *>(&shared.sp[i % 2].data[tid][16]) =
            *reinterpret_cast<const uint4 *>(&probability.data[16]);
      } else {
#pragma unroll
        for (usize reg = 0; reg < BN / 4; reg++) {
          const usize r = Fa3CFragmentF32<BN>::row(tid, 2 * reg);
          const usize c = Fa3CFragmentF32<BN>::col(tid, 2 * reg);
          *reinterpret_cast<u32 *>(&shared.sp[i % 2][r * BN + c]) =
              reinterpret_cast<const u32 *>(probability.data)[reg];
        }
      }
      if (tid % 4 == 0) {
        const usize wr0 = 16 * (tid / 32) + (tid % 32) / 4;
        shared.sp_corr[i % 2][wr0] = correction0;
        shared.sp_corr[i % 2][wr0 + 8] = correction1;
      }
      named_barrier_arrive(i % 2 == 0 ? MLA2_BAR_SP_FULL0 : MLA2_BAR_SP_FULL1,
                           256);
      // Rescale with the CURRENT correction, then the local PV.
      bool no_rescale = correction0 == 1.0f && correction1 == 1.0f;
      if (!__all_sync(0xffffffff, no_rescale))
        mla_decode_rescale(output_acc, correction0, correction1);
      if constexpr (FP8_WGMMA) {
        auto &v_local = *reinterpret_cast<MlaDecodeVTileFp8 *>(
            shared.values[kv_stage][0]);
        mla_decode_pv_wgmma_fp8<false>(output_acc, probability, v_local);
      } else {
        auto &v_local =
            *reinterpret_cast<MlaDecodeVTile *>(shared.kv[kv_stage].data);
        mla_decode_pv_wgmma<false>(output_acc, probability, v_local);
      }
      kv_read.advance();
    }
    wgmma_wait<0>();
    output_acc.fence_operand();
    // Release the last stage (its local PV just completed).
    shared.kv_pipeline.consumer_release(kv_release, tid);

    const usize warp = tid / 32;
    const usize lane = tid % 32;
    const usize r0 = 16 * warp + lane / 4;
    const usize r1 = r0 + 8;

    const bool valid_warp = 16 * warp < num_heads;
    if (splits == 1) {
      if (valid_warp && lane % 4 == 0) {
        if (r0 < num_heads)
          shared.row_sum[r0] = row_sum0;
        if (r1 < num_heads)
          shared.row_sum[r1] = row_sum1;
      }
      named_barrier_sync(MLA2_BAR_EPILOGUE, 256);
      if (valid_warp) {
        const f32 inv0 = 1.0f / row_sum0;
        const f32 inv1 = 1.0f / row_sum1;
        auto &rows = *reinterpret_cast<f32(*)[32][4]>(output_acc.data);
#pragma unroll
        for (usize fragment = 0; fragment < 32; fragment++) {
          rows[fragment][0] *= inv0;
          rows[fragment][1] *= inv0;
          rows[fragment][2] *= inv1;
          rows[fragment][3] *= inv1;
        }
#pragma unroll
        for (usize reg = 0; reg < 128; reg += 2) {
          bf16 packed[2] = {(bf16)output_acc.data[reg],
                            (bf16)output_acc.data[reg + 1]};
          const usize r = Fa3CFragmentF32<256>::row(tid, reg);
          const usize c = Fa3CFragmentF32<256>::col(tid, reg);
          if (r < num_heads)
            *reinterpret_cast<u32 *>(attn_out + row * attn_out_stride +
                                     r * MLA_DECODE_KV_LORA + c) =
                *reinterpret_cast<const u32 *>(packed);
        }
      }
    } else if (valid_warp) {
      if (lane % 4 == 0) {
        if (r0 < num_heads) {
          const usize idx = (row * num_heads + r0) * splits + split;
          partial_m[idx] = row_max0;
          partial_l[idx] = row_sum0;
        }
        if (r1 < num_heads) {
          const usize idx = (row * num_heads + r1) * splits + split;
          partial_m[idx] = row_max1;
          partial_l[idx] = row_sum1;
        }
      }
#pragma unroll
      for (usize reg = 0; reg < 128; reg += 2) {
        const usize r = Fa3CFragmentF32<256>::row(tid, reg);
        const usize c = Fa3CFragmentF32<256>::col(tid, reg);
        if (r < num_heads)
          *reinterpret_cast<float2 *>(
              partial_o + ((row * num_heads + r) * splits + split) *
                              MLA_DECODE_KV_LORA +
                          c) = *reinterpret_cast<const float2 *>(
              &output_acc.data[reg]);
      }
    }
    return;
  }

  // -----------------------------------------------------------------
  // wg1: PV over value cols [256,512), P from the smem exchange tile.
  // -----------------------------------------------------------------
  Fa3CFragmentF32<256> output_acc{};
  auto kv_release = TmaPipelineState<STAGES>::consumer_start();

#pragma unroll 1
  for (usize i = 0; i < n_blocks; i++) {
    const usize kv_stage = kv_release.stage();
    // Wait for wg0's P_i, AND wait the ring stage directly: the TMA writes
    // are only guaranteed visible to threads that observe the mbarrier
    // phase flip, and wg1's WGMMA reads the stage in the async proxy --
    // the named barrier alone does NOT establish that visibility (race
    // observed as ~1-ulp corruption in wg1's value half).
    named_barrier_sync(i % 2 == 0 ? MLA2_BAR_SP_FULL0 : MLA2_BAR_SP_FULL1,
                       256);
    shared.kv_pipeline.consumer_wait(kv_release);
    // Apply wg0's block-i online-softmax correction (it rescales its own
    // accumulator the same way before its local PV).
    {
      const usize wr0 = 16 * (tid / 32) + (tid % 32) / 4;
      const f32 corr0 = shared.sp_corr[i % 2][wr0];
      const f32 corr1 = shared.sp_corr[i % 2][wr0 + 8];
      if (!__all_sync(0xffffffff, corr0 == 1.0f && corr1 == 1.0f))
        mla_decode_rescale(output_acc, corr0, corr1);
    }
    // Read P_i from the exchange tile into a register-A fragment (packed
    // bf16x2 loads; the element positions are the C-fragment row/col
    // formulas -- the same convention v1's RS PV consumes).
    if constexpr (FP8_WGMMA) {
      MlaDecodeProbabilityFp8<BN> probability;
      *reinterpret_cast<uint4 *>(&probability.data[0]) =
          *reinterpret_cast<const uint4 *>(&shared.sp[i % 2].data[tid][0]);
      *reinterpret_cast<uint4 *>(&probability.data[16]) =
          *reinterpret_cast<const uint4 *>(&shared.sp[i % 2].data[tid][16]);
      auto &v_remote = *reinterpret_cast<MlaDecodeVTileFp8 *>(
          shared.values[kv_stage][1]);
      mla_decode_pv_wgmma_fp8<false>(output_acc, probability, v_remote);
    } else {
      Fa3AFragmentBf16<BN> probability;
#pragma unroll
      for (usize reg = 0; reg < BN / 4; reg++) {
        const usize r = Fa3CFragmentF32<BN>::row(tid, 2 * reg);
        const usize c = Fa3CFragmentF32<BN>::col(tid, 2 * reg);
        reinterpret_cast<u32 *>(probability.data)[reg] =
            *reinterpret_cast<const u32 *>(&shared.sp[i % 2][r * BN + c]);
      }
      auto &v_remote = *reinterpret_cast<MlaDecodeVTile *>(
          shared.kv[kv_stage].data + 4 * 2048);
      mla_decode_pv_wgmma<false>(output_acc, probability, v_remote);
    }
    wgmma_wait<0>();
    output_acc.fence_operand();
    named_barrier_arrive(i % 2 == 0 ? MLA2_BAR_SP_EMPTY0 : MLA2_BAR_SP_EMPTY1,
                         256);
    // wg1's read of stage i is complete.
    shared.kv_pipeline.consumer_release(kv_release, tid);
    kv_release.advance();
  }

  const bool valid_warp = 16 * (tid / 32) < num_heads;
  if (splits == 1) {
    named_barrier_sync(MLA2_BAR_EPILOGUE, 256);
    if (valid_warp) {
      auto &rows = *reinterpret_cast<f32(*)[32][4]>(output_acc.data);
#pragma unroll
      for (usize fragment = 0; fragment < 32; fragment++) {
        const f32 inv0 =
            1.0f / shared.row_sum[16 * (tid / 32) + (tid % 32) / 4];
        const f32 inv1 =
            1.0f / shared.row_sum[16 * (tid / 32) + (tid % 32) / 4 + 8];
        rows[fragment][0] *= inv0;
        rows[fragment][1] *= inv0;
        rows[fragment][2] *= inv1;
        rows[fragment][3] *= inv1;
      }
#pragma unroll
      for (usize reg = 0; reg < 128; reg += 2) {
        bf16 packed[2] = {(bf16)output_acc.data[reg],
                          (bf16)output_acc.data[reg + 1]};
        const usize r = Fa3CFragmentF32<256>::row(tid, reg);
        const usize c = Fa3CFragmentF32<256>::col(tid, reg);
        if (r < num_heads)
          *reinterpret_cast<u32 *>(attn_out + row * attn_out_stride +
                                   r * MLA_DECODE_KV_LORA + 256 + c) =
              *reinterpret_cast<const u32 *>(packed);
      }
    }
  } else if (valid_warp) {
#pragma unroll
    for (usize reg = 0; reg < 128; reg += 2) {
      const usize r = Fa3CFragmentF32<256>::row(tid, reg);
      const usize c = Fa3CFragmentF32<256>::col(tid, reg);
      if (r < num_heads)
        *reinterpret_cast<float2 *>(
            partial_o + ((row * num_heads + r) * splits + split) *
                            MLA_DECODE_KV_LORA +
                        256 + c) = *reinterpret_cast<const float2 *>(
            &output_acc.data[reg]);
    }
  }
}
