#pragma once

template <usize Stages, usize ConsumerWarpgroups> struct Fa3KvPipeline {
  TmaPipelineNoCluster<Stages, ConsumerWarpgroups> key;
  TmaPipelineNoCluster<Stages, ConsumerWarpgroups> value;

  __device__ void init() {
    key.init();
    value.init();
  }

  __device__ Barrier &producer_acquire_key(
      const TmaPipelineState<Stages> &state, usize tx_bytes) {
    return key.producer_acquire(state, tx_bytes);
  }

  __device__ Barrier &producer_acquire_value(
      const TmaPipelineState<Stages> &state, usize tx_bytes) {
    return value.producer_acquire(state, tx_bytes);
  }

  __device__ void consumer_wait_key(const TmaPipelineState<Stages> &state) {
    key.consumer_wait(state);
  }

  __device__ void consumer_wait_value(const TmaPipelineState<Stages> &state) {
    value.consumer_wait(state);
  }

  __device__ void consumer_release_key(const TmaPipelineState<Stages> &state,
                                       usize lane) {
    key.consumer_release(state, lane);
  }

  __device__ void consumer_release_value(
      const TmaPipelineState<Stages> &state, usize lane) {
    value.consumer_release(state, lane);
  }
};

template <Majority MAJ, usize MN, usize K> struct Fa3Bf16Sw128Layout {
  // MN-major tiles need 64-row core-matrix groups (see leading_bytes);
  // K-major tiles only need the 8-row swizzle atom (e.g. the MLA decode
  // kernel's 32-key K stages).
  static_assert(MAJ == Majority::K ? MN % 8 == 0 : MN % 64 == 0);
  static_assert(K % 8 == 0);

  __device__ static constexpr usize logical_offset(usize mn, usize k) {
    if constexpr (MAJ == Majority::K)
      return (mn % 8) * 64 + (k % 64) + (mn / 8) * 512 +
             (k / 64) * MN * 64;
    else
      return (mn % 64) + (k % 8) * 64 + (mn / 64) * K * 64 +
             (k / 8) * 512;
  }

  __device__ static constexpr usize physical_offset(usize mn, usize k) {
    usize offset = logical_offset(mn, k);
    return offset ^ ((offset & 0x380) >> 3);
  }

  __device__ static constexpr usize leading_bytes() {
    if constexpr (MAJ == Majority::K)
      return 16;
    else if constexpr (MN == 64)
      return 0;
    else
      return K * 128;
  }

  __device__ static constexpr usize stride_bytes() { return 1024; }

  __device__ static u64 descriptor(bf16 *data, usize k_offset) {
    data += physical_offset(0, k_offset);
    u32 address = static_cast<u32>(__cvta_generic_to_shared(data));
    u64 descriptor = matrix_descriptor_encode(address);
    descriptor |= matrix_descriptor_encode(leading_bytes()) << 16;
    descriptor |= matrix_descriptor_encode(stride_bytes()) << 32;
    descriptor |= 1llu << 62;
    return descriptor;
  }

  // Descriptor increment between K slices, expressed relative to the slice-0
  // descriptor: descriptor(k) == descriptor(0) + descriptor_step(k). Valid
  // because the encoded start-address field (14 bits of addr/16) never
  // carries into the leading-byte-offset field for SM90 smem tile sizes.
  // Keeping the per-slice operand a single u64 add off a stage base is what
  // lets ptxas issue back-to-back HGMMAs from uniform registers instead of
  // recomputing the full descriptor between WGMMA issues.
  __device__ static constexpr u64 descriptor_step(usize k_offset) {
    return physical_offset(0, k_offset) >> 3;
  }
};

template <Majority MAJ, usize MN, usize K> struct Fa3SharedBf16Tile {
  static constexpr usize storage_mn = div_ceil(MN, 64) * 64;
  static constexpr usize storage_k =
      MAJ == Majority::K ? div_ceil(K, 64) * 64 : div_ceil(K, 8) * 8;
  alignas(1024) bf16 data[storage_mn * storage_k];
  using Layout = Fa3Bf16Sw128Layout<MAJ, MN, K>;

  __device__ void set(usize mn, usize k, bf16 value) {
    if constexpr (MAJ == Majority::K)
      data[Layout::logical_offset(mn, k)] = value;
    else
      data[Layout::physical_offset(mn, k)] = value;
  }

  __device__ u64 descriptor(usize k_offset) {
    return Layout::descriptor(data, k_offset);
  }
};

template <usize N> struct Fa3CFragmentF32 {
  static_assert(N % 8 == 0);
  f32 data[N / 2];

  __device__ static constexpr usize row(usize tid, usize reg) {
    usize t1 = (tid / 4) % 8;
    usize t2 = tid / 32;
    usize v1 = (reg / 2) % 2;
    return t1 + 16 * t2 + 8 * v1;
  }

  __device__ static constexpr usize col(usize tid, usize reg) {
    usize t0 = tid % 4;
    usize v0 = reg % 2;
    usize v2 = reg / 4;
    return 2 * t0 + v0 + 8 * v2;
  }

  __device__ void fence_operand() {
#pragma unroll
    for (usize i = 0; i < N / 2; i++)
      asm volatile("" : "+f"(data[i]) : : "memory");
  }
};

template <usize K> struct Fa3AFragmentBf16 {
  static_assert(K % 16 == 0);
  bf16 data[K / 2];

  __device__ void fence_operand() {
    u32 *packed = reinterpret_cast<u32 *>(data);
#pragma unroll
    for (usize i = 0; i < K / 4; i++)
      asm volatile("" : "+r"(packed[i]) : : "memory");
  }
};

#define WGMMA_BIND(i) , "+f"(d[i])

template <bool INIT>
__device__ void fa3_wgmma128_ss(Fa3CFragmentF32<128> &accumulator,
                                u64 desc_a, u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{" WGMMA_RS_64 "}, %64, %65, p, %67, %68, %69, %70;\n"
      "}\n"
      : WGMMA_OUT_64
      : "l"(desc_a), "l"(desc_b), "r"((int)(INIT ? 0 : 1)), "n"(1),
        "n"(1), "n"(0), "n"(0));
}

template <bool INIT, bool TransB>
__device__ void fa3_wgmma128_rs(Fa3CFragmentF32<128> &accumulator,
                                const u32 (&a)[4], u64 desc_b) {
  f32 *d = accumulator.data;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{" WGMMA_RS_64 "}, {%64, %65, %66, %67}, %68, p, %70, %71, %72;\n"
      "}\n"
      : WGMMA_OUT_64
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b),
        "r"((int)(INIT ? 0 : 1)), "n"(1), "n"(1), "n"((int)TransB));
}

template <bool INIT, usize N, usize K>
__device__ __forceinline__ void fa3_ss_wgmma(
    Fa3CFragmentF32<N> &accumulator,
    Fa3SharedBf16Tile<Majority::K, 64, K> &a,
    Fa3SharedBf16Tile<Majority::K, N, K> &b) {
  using ALayout = Fa3Bf16Sw128Layout<Majority::K, 64, K>;
  using BLayout = Fa3Bf16Sw128Layout<Majority::K, N, K>;
  accumulator.fence_operand();
  wgmma_fence();
  static_assert(N == 128);
  const u64 desc_a0 = a.descriptor(0);
  const u64 desc_b0 = b.descriptor(0);
  fa3_wgmma128_ss<INIT>(accumulator, desc_a0, desc_b0);
#pragma unroll
  for (usize slice = 1; slice < K / 16; slice++) {
    u64 desc_a = desc_a0 + ALayout::descriptor_step(16 * slice);
    u64 desc_b = desc_b0 + BLayout::descriptor_step(16 * slice);
    fa3_wgmma128_ss<false>(accumulator, desc_a, desc_b);
  }
  wgmma_commit();
  // Post-commit operand fence, mirroring the upstream FA3/CUTLASS
  // flash::gemm<> sequence: keeps the accumulator lifetime crisp for ptxas
  // WGMMA pipelining (avoids C7511/C7514 serialization).
  accumulator.fence_operand();
}

template <bool INIT, Majority BMajor, usize N, usize K>
__device__ __forceinline__ void fa3_rs_wgmma(
    Fa3CFragmentF32<N> &accumulator, Fa3AFragmentBf16<K> &a,
    Fa3SharedBf16Tile<BMajor, N, K> &b) {
  using BLayout = Fa3Bf16Sw128Layout<BMajor, N, K>;
  a.fence_operand();
  accumulator.fence_operand();
  wgmma_fence();
  const auto &packed = *reinterpret_cast<const u32(*)[K / 16][4]>(a.data);
  static_assert(N == 128);
  const u64 desc_b0 = b.descriptor(0);
  constexpr bool TRANS_B = BMajor == Majority::MN;
  fa3_wgmma128_rs<INIT, TRANS_B>(accumulator, packed[0], desc_b0);
#pragma unroll
  for (usize slice = 1; slice < K / 16; slice++) {
    u64 desc_b = desc_b0 + BLayout::descriptor_step(16 * slice);
    fa3_wgmma128_rs<false, TRANS_B>(accumulator, packed[slice], desc_b);
  }
  wgmma_commit();
  // Post-commit operand fences (C then A), mirroring upstream flash::gemm<>.
  accumulator.fence_operand();
  a.fence_operand();
}

#undef WGMMA_BIND
