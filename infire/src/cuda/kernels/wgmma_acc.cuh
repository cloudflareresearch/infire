#pragma once

#include "tensor_tiles_common.cuh"

class Barrier;

// `WgmmaAcc<T, M, N>` -- per-warpgroup register accumulator for one M x N
// WGMMA tile. Supports M = 64 (single WGMMA M-fragment) and any N that is a
// multiple of 8 in [8, 256]. The fragment shape is `[N/8][4]`: each "row" is
// the 4 fp32 (per thread) of one m=64,n=8 sub-tile, which is the natural
// granularity at which the WGMMA f32 accumulator is laid out across the 128
// threads of a warpgroup. BN values that are also multiples of 16 issue
// `stmatrix.m8n8.x4` for every pair of consecutive sub-tiles (16 cols at a
// time); BN values with `N % 16 == 8` (e.g. 24, 40, 56, ...) follow the
// .x4 chain with a single trailing `stmatrix.m8n8.x2` for the last 8 cols.
template <typename T, usize M, usize N> class WgmmaAcc
{
    static constexpr usize warpgroup_threads = 128;
    static constexpr usize frag_n            = N / 8;
    static constexpr usize frag_m            = 4;
    static constexpr usize elems_per_thread  = (M * N) / warpgroup_threads;

    // Number of full 16-col stmatrix.x4 chunks and whether a trailing 8-col
    // stmatrix.x2 chunk is needed to cover the remaining cols.
    static constexpr usize x4_chunk_count = N / 16;
    static constexpr bool  has_x2_tail    = (N % 16) != 0;

    T data[elems_per_thread];

    __device__ static __forceinline__ void pack_bf16x2(u32 &dst, const bf16 *src)
    {
        union Pack
        {
            bf16x2 b;
            u32    u;
        };

        Pack  pack;
        bf16 *vals = reinterpret_cast<bf16 *>(&pack.b);
        vals[0]    = src[0];
        vals[1]    = src[1];
        dst        = pack.u;
    }

public:
    static_assert(M % 8 == 0, "WgmmaAcc requires M to be divisible by 8");
    static_assert(N % 8 == 0 && N >= 8 && N <= 256, "WgmmaAcc requires N to be a multiple of 8 in [8, 256]");
    static_assert((M * N) % warpgroup_threads == 0, "WgmmaAcc requires M*N to be divisible by 128 threads");
    static_assert(elems_per_thread == frag_n * frag_m, "WgmmaAcc fragment shape mismatch");

    __device__ __forceinline__ void clear()
    {
#pragma unroll
        for (usize i = 0; i < elems_per_thread; i++)
            data[i] = 0;
    }

    __device__ __forceinline__ void fence_operand()
    {
        if constexpr (SameType<T, f32>::value) {
#pragma unroll
            for (usize i = 0; i < elems_per_thread; i++)
                asm volatile("" : "+f"(data[i])::"memory");
        }
        else {
            auto &packed = *reinterpret_cast<u32(*)[elems_per_thread / 2]>(data);
#pragma unroll
            for (usize i = 0; i < elems_per_thread / 2; i++)
                asm volatile("" : "+r"(packed[i])::"memory");
        }
    }

    __device__ __forceinline__ T (&rows()) [frag_n][frag_m] { return *reinterpret_cast<T(*)[frag_n][frag_m]>(data); }

    __device__ __forceinline__ const T (&rows() const)[frag_n][frag_m]
    {
        return *reinterpret_cast<const T(*)[frag_n][frag_m]>(data);
    }

    // Raw access to the per-thread fragment array. Used by kernels
    // (e.g. split-K) that need to checkpoint/restore the accumulator
    // through SMEM without going through the bf16-converting copy_to.
    __device__ __forceinline__ T       *data_ptr() { return data; }
    __device__ __forceinline__ const T *data_ptr() const { return data; }

    template <Swizzle S> __device__ static constexpr __forceinline__ usize swizzle_offset(usize offset)
    {
        if constexpr (S == Swizzle::None) {
            return offset;
        }
        else {
            constexpr usize BBits   = S == Swizzle::Swizzle128B ? 3 : (S == Swizzle::Swizzle64B ? 2 : 1);
            constexpr usize MBase   = 4;
            constexpr usize SShift  = 3;
            constexpr usize bit_msk = (1 << BBits) - 1;
            constexpr usize yyy_msk = bit_msk << (MBase + SShift);

            return offset ^ ((offset & yyy_msk) >> SShift);
        }
    }

    template <Swizzle S> __device__ static constexpr __forceinline__ usize phys_idx(usize logical_idx)
    {
        return swizzle_offset<S>(logical_idx * sizeof(bf16)) / sizeof(bf16);
    }

    template <Swizzle S> __device__ static constexpr u64 wgmma_swizzle_code()
    {
        static_assert(S != Swizzle::None, "WgmmaAcc::wgmma currently requires swizzled shared-memory tiles");
        return S == Swizzle::Swizzle128B ? 1 : (S == Swizzle::Swizzle64B ? 2 : 3);
    }

    template <Swizzle S> __device__ static constexpr u64 wgmma_desc_bytes()
    {
        constexpr u64 swizzle_code = wgmma_swizzle_code<S>();
        return 1024 / (1llu << (swizzle_code - 1));
    }

    template <Majority TILE_MAJ, usize TILE_K_DIM, usize TILE_NM_DIM>
    __device__ static constexpr __forceinline__ usize encode_logical_idx(usize mn, usize k)
    {
        if constexpr (TILE_MAJ == Majority::K)
            return mn * TILE_K_DIM + k;
        else
            return k * TILE_NM_DIM + mn;
    }

    template <bool     INIT = true,
              usize    A_X,
              usize    A_Y,
              Swizzle  A_SW,
              Majority A_MAJ,
              usize    B_X,
              usize    B_Y,
              Swizzle  B_SW,
              Majority B_MAJ>
    __device__ __forceinline__ void wgmma(const SharedMemoryTile<bf16, A_X, A_Y, A_SW, A_MAJ> &a,
                                          const SharedMemoryTile<bf16, B_X, B_Y, B_SW, B_MAJ> &b)
    {
        wgmma_at_row<0, INIT>(a, b);
    }

    // SMEM-A wgmma into a specific M-stripe of an A tile larger than M. Used
    // by callers that share a single TMA-loaded A tile across several WGMMA
    // M-stripes (e.g. a BM=128 A tile fed into two stacked M=64 fragments).
    // `A_ROW_OFFSET` is the starting MN-row of the M-stripe in `a`, in
    // elements; it must be a multiple of 8 (WGMMA M-fragment alignment).
    template <usize    A_ROW_OFFSET,
              bool     INIT = true,
              usize    A_X,
              usize    A_Y,
              Swizzle  A_SW,
              Majority A_MAJ,
              usize    B_X,
              usize    B_Y,
              Swizzle  B_SW,
              Majority B_MAJ>
    __device__ __forceinline__ void wgmma_at_row(const SharedMemoryTile<bf16, A_X, A_Y, A_SW, A_MAJ> &a,
                                                 const SharedMemoryTile<bf16, B_X, B_Y, B_SW, B_MAJ> &b)
    {
        using ATile = SharedMemoryTile<bf16, A_X, A_Y, A_SW, A_MAJ>;
        using BTile = SharedMemoryTile<bf16, B_X, B_Y, B_SW, B_MAJ>;

        static_assert(SameType<T, f32>::value, "WgmmaAcc::wgmma currently supports f32 accumulators only");
        static_assert(M == 64, "WgmmaAcc::wgmma currently supports M tile size 64");
        // A tile MN dimension must contain the requested M-stripe. The
        // typical case is `nm_dim == M` with `A_ROW_OFFSET == 0`; larger A
        // tiles let one shared TMA load feed several stacked WGMMA M-stripes
        // (e.g. BM=128 split into two M=64 wgmma calls).
        static_assert(ATile::nm_dim >= A_ROW_OFFSET + M,
                      "WgmmaAcc::wgmma_at_row requires the A tile MN dimension to contain the requested M-stripe");
        static_assert(A_ROW_OFFSET % 8 == 0,
                      "WgmmaAcc::wgmma_at_row A_ROW_OFFSET must be a multiple of 8 (WGMMA M-fragment alignment)");
        static_assert(BTile::nm_dim == N, "WgmmaAcc::wgmma requires the B tile MN dimension to match N");
        static_assert(ATile::k_dim == BTile::k_dim,
                      "WgmmaAcc::wgmma requires A and B tiles to share the same K dimension");
        static_assert(A_SW != Swizzle::None, "WgmmaAcc::wgmma currently requires a swizzled A tile");
        static_assert(B_SW != Swizzle::None, "WgmmaAcc::wgmma currently requires a swizzled B tile");

        constexpr usize k_step = 16;
        static_assert(ATile::k_dim % k_step == 0, "WgmmaAcc::wgmma requires the K dimension to be divisible by 16");

        constexpr u64 a_swizzle   = wgmma_swizzle_code<A_SW>();
        constexpr u64 b_swizzle   = wgmma_swizzle_code<B_SW>();
        constexpr int trans_a     = A_MAJ == Majority::MN;
        constexpr int trans_b     = B_MAJ == Majority::MN;
        constexpr u64 a_sbo_bytes = wgmma_desc_bytes<A_SW>();
        constexpr u64 b_sbo_bytes = wgmma_desc_bytes<B_SW>();

        if constexpr (trans_a) {
            static_assert(ATile::k_dim == 64 && A_SW == Swizzle::Swizzle128B,
                          "WgmmaAcc::wgmma currently supports MN-major A tiles only for tile_k=64 with 128B swizzle");
            static_assert(A_ROW_OFFSET == 0,
                          "WgmmaAcc::wgmma_at_row MN-major A path does not yet support a non-zero A_ROW_OFFSET");
        }

        bf16 *a_ptr = const_cast<bf16 *>(a.raw_data());
        bf16 *b_ptr = const_cast<bf16 *>(b.raw_data());

        // Force unrolling: the k-iteration count is a compile-time constant
        // (`ATile::k_dim / k_step`) and each iteration picks a different
        // `wgmma_tiled` instantiation via the `if (k_iter == 0)` ScaleD
        // branch. Without unrolling nvcc keeps a runtime loop branch between
        // wgmma issues, which ptxas reports as C7514 ("non wgmma instructions
        // reading accumulator registers ... wgmma serialized") and causes the
        // BM=128 stripes to fail to pipeline against each other.
#pragma unroll
        for (usize k_iter = 0; k_iter < ATile::k_dim / k_step; k_iter++) {
            const usize a_base =
                phys_idx<A_SW>(encode_logical_idx<A_MAJ, ATile::k_dim, ATile::nm_dim>(A_ROW_OFFSET, k_iter * k_step));
            const usize b_base =
                phys_idx<B_SW>(encode_logical_idx<B_MAJ, BTile::k_dim, BTile::nm_dim>(0, k_iter * k_step));

            if (k_iter == 0) {
                wgmma_tiled<N, INIT ? 0 : 1, trans_a, trans_b, a_swizzle, b_swizzle, a_sbo_bytes, b_sbo_bytes>(
                    rows(), a_ptr + a_base, b_ptr + b_base);
            }
            else {
                wgmma_tiled<N, 1, trans_a, trans_b, a_swizzle, b_swizzle, a_sbo_bytes, b_sbo_bytes>(
                    rows(), a_ptr + a_base, b_ptr + b_base);
            }
        }
    }

    template <bool INIT = true, usize A_N, usize B_X, usize B_Y, Swizzle B_SW, Majority B_MAJ>
    __device__ __forceinline__ void wgmma(const WgmmaAcc<bf16, M, A_N>                        &a,
                                          const SharedMemoryTile<bf16, B_X, B_Y, B_SW, B_MAJ> &b)
    {
        using BTile = SharedMemoryTile<bf16, B_X, B_Y, B_SW, B_MAJ>;

        static_assert(SameType<T, f32>::value, "WgmmaAcc::wgmma currently supports f32 accumulators only");
        static_assert(M == 64, "WgmmaAcc::wgmma currently supports M tile size 64");
        static_assert(A_N >= 64 && A_N <= 128 && A_N % 16 == 0,
                      "WgmmaAcc register-A path requires K in [64, 128] aligned to 16");
        static_assert(BTile::nm_dim == N, "WgmmaAcc::wgmma requires the B tile MN dimension to match N");
        static_assert(BTile::k_dim == A_N, "WgmmaAcc::wgmma requires the B tile K dimension to match the A fragment");
        static_assert(B_SW != Swizzle::None, "WgmmaAcc register-A path currently requires a swizzled B tile");

        constexpr int trans_b     = B_MAJ == Majority::MN;
        constexpr u64 b_swizzle = wgmma_swizzle_code<B_SW>();
        constexpr u64 b_lbo_bytes = B_MAJ == Majority::MN
                                                ? (BTile::nm_dim > 64
                                                       ? BTile::k_dim * 128
                                                       : 0)
                                                : 16;
        constexpr u64 b_sbo_bytes = wgmma_desc_bytes<B_SW>();

        bf16 *b_ptr = const_cast<bf16 *>(b.raw_data());

        // The bf16 register-A fragment for an m=64,k=64 tile is laid out
        // as 4 sub-tiles of width k=16 along the K axis. Each sub-tile
        // contributes 4 bf16 (= 2 bf16x2) per thread; pairs of sub-tiles
        // (the natural fp32 fragment row width) are packed into the 4
        // u32 regs `{a0, a1, a2, a3}` that wgmma.bf16 expects.
        //
        // `WgmmaAcc<bf16, 64, 64>` stores its 32 bf16/thread as 8 rows of
        // 4 bf16 (the unified `[A_N/8][4]` shape used by the f32
        // accumulator). For wgmma we need pairs of 4-bf16 rows packed
        // together: rows {2*k, 2*k+1} -> 4 u32.
        u32 a_regs[A_N / 16][4];
#pragma unroll
        for (usize k_iter = 0; k_iter < A_N / 16; k_iter++) {
            pack_bf16x2(a_regs[k_iter][0], &a.rows()[2 * k_iter][0]);
            pack_bf16x2(a_regs[k_iter][1], &a.rows()[2 * k_iter][2]);
            pack_bf16x2(a_regs[k_iter][2], &a.rows()[2 * k_iter + 1][0]);
            pack_bf16x2(a_regs[k_iter][3], &a.rows()[2 * k_iter + 1][2]);
        }
#pragma unroll
        for (usize k_iter = 0; k_iter < A_N / 16; k_iter++) {
            const usize b_base = phys_idx<B_SW>(encode_logical_idx<B_MAJ, BTile::k_dim, BTile::nm_dim>(0, k_iter * 16));
            if (k_iter == 0) {
                wgmma_reg_a_tiled<N, INIT ? 0 : 1, trans_b, b_swizzle, b_lbo_bytes, b_sbo_bytes>(
                    rows(), a_regs[k_iter][0], a_regs[k_iter][1], a_regs[k_iter][2], a_regs[k_iter][3], b_ptr + b_base);
            }
            else {
                wgmma_reg_a_tiled<N, 1, trans_b, b_swizzle, b_lbo_bytes, b_sbo_bytes>(
                    rows(), a_regs[k_iter][0], a_regs[k_iter][1], a_regs[k_iter][2], a_regs[k_iter][3], b_ptr + b_base);
            }
        }
    }

    template <usize DST_X, usize DST_Y, Swizzle DST_SW, Majority DST_MAJ>
    __device__ __forceinline__ void copy_to(SharedMemoryTile<bf16, DST_X, DST_Y, DST_SW, DST_MAJ> &dst) const
    {
        copy_to_slice<DST_X, DST_Y, DST_SW, DST_MAJ, 0, 0>(dst);
    }

    template <usize DST_X, usize DST_Y, Swizzle DST_SW, Majority DST_MAJ, usize ROW_OFFSET>
    __device__ __forceinline__ void
    copy_to_rows(SharedMemoryTile<bf16, DST_X, DST_Y, DST_SW, DST_MAJ> &dst) const
    {
        copy_to_slice<DST_X, DST_Y, DST_SW, DST_MAJ, ROW_OFFSET, 0>(dst);
    }

    template <usize DST_X, usize DST_Y, Swizzle DST_SW, Majority DST_MAJ, usize ROW_OFFSET, usize COL_OFFSET>
    __device__ __forceinline__ void
    copy_to_slice(SharedMemoryTile<bf16, DST_X, DST_Y, DST_SW, DST_MAJ> &dst) const
    {
        using DstTile = SharedMemoryTile<bf16, DST_X, DST_Y, DST_SW, DST_MAJ>;

        static_assert(SameType<T, f32>::value || SameType<T, bf16>::value,
                      "WgmmaAcc::copy_to currently supports f32 accumulators or bf16 fragments");
        static_assert(DST_MAJ == Majority::MN || DST_MAJ == Majority::K,
                      "WgmmaAcc::copy_to currently supports MN-major or K-major output tiles");
        static_assert(M == 64, "WgmmaAcc::copy_to currently supports M tile size 64");
        static_assert(DstTile::k_dim >= COL_OFFSET + N,
                      "WgmmaAcc::copy_to_slice requires the destination K dimension to contain the requested slice");
        static_assert(DstTile::nm_dim >= ROW_OFFSET + M,
                      "WgmmaAcc::copy_to_slice requires the destination MN dimension to contain the requested slice");

        usize tid = threadIdx.x % warpgroup_threads;

        auto local_rows = reinterpret_cast<const T(*)[frag_m]>(data);

        // ---- Full 16-col chunks via stmatrix.m8n8.x4 ----
        // Wrapped in `if constexpr` so the loop body and the unsigned
        // `t < 0` comparison vanish entirely when N=8 (x4_chunk_count == 0).
        if constexpr (x4_chunk_count > 0)
#pragma unroll
            for (usize t = 0; t < x4_chunk_count; t++) {
                u32 d_conv[4];
                if constexpr (SameType<T, f32>::value) {
                    ((bf16x2 *)&d_conv)[0] = __float22bfloat162_rn(((f32x2 *)local_rows[2 * t])[0]);
                    ((bf16x2 *)&d_conv)[1] = __float22bfloat162_rn(((f32x2 *)local_rows[2 * t])[1]);
                    ((bf16x2 *)&d_conv)[2] = __float22bfloat162_rn(((f32x2 *)local_rows[2 * t + 1])[0]);
                    ((bf16x2 *)&d_conv)[3] = __float22bfloat162_rn(((f32x2 *)local_rows[2 * t + 1])[1]);
                }
                else {
                    pack_bf16x2(d_conv[0], &local_rows[2 * t][0]);
                    pack_bf16x2(d_conv[1], &local_rows[2 * t][2]);
                    pack_bf16x2(d_conv[2], &local_rows[2 * t + 1][0]);
                    pack_bf16x2(d_conv[3], &local_rows[2 * t + 1][2]);
                }

                if constexpr (DST_MAJ == Majority::K) {
                    usize warp   = tid / 32;
                    usize row    = tid % 16;
                    usize col_x8 = ((tid % 32) / 16);

                    u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                    addr += ROW_OFFSET * DstTile::k_dim * sizeof(bf16);
                    addr += COL_OFFSET * sizeof(bf16);
                    addr += t * 16 * sizeof(bf16);
                    addr += warp * DstTile::k_dim * 16 * sizeof(bf16);
                    addr += row * DstTile::k_dim * sizeof(bf16);
                    addr += col_x8 * 8 * sizeof(bf16);
                    if constexpr (DST_SW != Swizzle::None) {
                        u32 base = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                        addr = base + swizzle_offset<DST_SW>(addr - base);
                    }

                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, "
                                 "%4};"
                                 :
                                 : "r"(addr), "r"(d_conv[0]), "r"(d_conv[1]), "r"(d_conv[2]), "r"(d_conv[3]));
                }
                else {
                    usize sublane = (tid % 32) / 8;
                    usize lane    = tid % 8;
                    usize warp    = tid / 32;

                    u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                    addr += COL_OFFSET * DstTile::nm_dim * sizeof(bf16);
                    addr += ROW_OFFSET * sizeof(bf16);
                    addr += ((lane * DstTile::nm_dim) + (warp * 16) + (t * DstTile::nm_dim * 16)) * sizeof(bf16);
                    addr += (sublane & 1) * 16 + (sublane >> 1) * static_cast<u32>(DstTile::nm_dim) * 16;
                    if constexpr (DST_SW != Swizzle::None) {
                        u32 base = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                        addr = base + swizzle_offset<DST_SW>(addr - base);
                    }

                    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 "
                                 "[%0], {%1, %2, %3, %4};"
                                 :
                                 : "r"(addr), "r"(d_conv[0]), "r"(d_conv[1]), "r"(d_conv[2]), "r"(d_conv[3]));
                }
            }

        // ---- Trailing 8-col chunk via stmatrix.m8n8.x2 ----
        if constexpr (has_x2_tail) {
            constexpr usize tail_col_offset = x4_chunk_count * 16;
            constexpr usize tail_row_idx    = frag_n - 1;

            u32 d_conv[2];
            if constexpr (SameType<T, f32>::value) {
                ((bf16x2 *)&d_conv)[0] = __float22bfloat162_rn(((f32x2 *)local_rows[tail_row_idx])[0]);
                ((bf16x2 *)&d_conv)[1] = __float22bfloat162_rn(((f32x2 *)local_rows[tail_row_idx])[1]);
            }
            else {
                pack_bf16x2(d_conv[0], &local_rows[tail_row_idx][0]);
                pack_bf16x2(d_conv[1], &local_rows[tail_row_idx][2]);
            }

            if constexpr (DST_MAJ == Majority::K) {
                usize warp   = tid / 32;
                usize row    = tid % 16;
                usize col_x8 = ((tid % 32) / 16);

                u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                addr += ROW_OFFSET * DstTile::k_dim * sizeof(bf16);
                addr += COL_OFFSET * sizeof(bf16);
                addr += tail_col_offset * sizeof(bf16);
                addr += warp * DstTile::k_dim * 16 * sizeof(bf16);
                addr += row * DstTile::k_dim * sizeof(bf16);
                addr += col_x8 * 8 * sizeof(bf16);

                asm volatile("stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [%0], {%1, %2};"
                             :
                             : "r"(addr), "r"(d_conv[0]), "r"(d_conv[1]));
            }
            else {
                usize sublane = (tid % 32) / 8;
                usize lane    = tid % 8;
                usize warp    = tid / 32;

                u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst.raw_data()));
                addr += (COL_OFFSET + tail_col_offset) * DstTile::nm_dim * sizeof(bf16);
                addr += ROW_OFFSET * sizeof(bf16);
                addr += ((lane * DstTile::nm_dim) + (warp * 16)) * sizeof(bf16);
                addr += (sublane & 1) * 16 + (sublane >> 1) * static_cast<u32>(DstTile::nm_dim) * 16;

                asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};"
                             :
                             : "r"(addr), "r"(d_conv[0]), "r"(d_conv[1]));
            }
        }
    }

};
