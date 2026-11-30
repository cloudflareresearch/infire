use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMap, TensorMapSwizzle, gpu};
use half::bf16;
use infire_model_bundle::DType;

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

/// Maximum number of nonempty 16-row expert chunks for this routed shape.
/// After at most one row per expert, each extra chunk needs 16 additional rows.
/// The bound is exact and does not require reading GPU routing counts on host.
pub(crate) fn marlin_chunk_grid_size(n_experts: usize, routed_rows: usize) -> usize {
    routed_rows.min(n_experts + routed_rows.saturating_sub(n_experts) / 16)
}

#[derive(Clone)]
pub struct ExpertsMatmulKernelLauncher<C> {
    stride_n: usize,
    n_consumers: usize,
    n_experts: usize,
    bm: usize,
    smem: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsMatmulKernelLauncher<C> {
    pub fn new(n_experts: usize) -> Self {
        Self::with_stride_n(n_experts, 128)
    }

    pub fn with_stride_n(n_experts: usize, stride_n: usize) -> Self {
        Self::with_config(n_experts, stride_n, 128)
    }

    pub fn with_config(n_experts: usize, stride_n: usize, bm: usize) -> Self {
        let q_size = 4;
        let n_consumers = 1;

        let kernel_name = format!(
            "matmul_experts_wgmma<{stride_n},{n_consumers},{q_size},{n_experts},{bm},false>"
        );

        let smem = {
            let bk = 64;

            let a_tile = bm * bk * q_size;
            let b_tile = stride_n * bk * q_size * n_consumers;
            let d_out = bm * stride_n * n_consumers;

            (a_tile + b_tile + d_out) * size_of::<bf16>()
        };

        Self {
            stride_n,
            n_consumers,
            n_experts,
            bm,
            smem,
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        r: &TensorView<C>,
        state: &TensorView<C>,
        experts: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
    ) -> Result<()> {
        let m = state.shape()[0];
        let k = experts.shape()[2];
        let n = experts.shape()[1];

        assert_eq!(experts.shape()[0], self.n_experts);
        assert_eq!(state.shape()[1], k);
        assert_eq!(r.shape()[0], m);
        assert_eq!(r.shape()[1], n);

        let bn = self.stride_n;
        let bm = self.bm;

        let out_tiled: [TensorMap<C>; 128] =
            std::array::from_fn(|i| r.tile([i + 1, bn], TensorMapSwizzle::None).unwrap());
        let state_tiled = state.tile([bm, 64], TensorMapSwizzle::Swizzle128B)?;
        let experts_tiled = experts.tile([1, bn, 64], TensorMapSwizzle::Swizzle128B)?;

        // The unified kernel takes the INT4 packed/scale maps too; the bf16
        // (INT4=false) instantiation never reads them, so pass the (valid)
        // bf16 experts map for those slots rather than building dummies.
        gpu!(
            kernels,
            self.name(),
            args:(
                &out_tiled[0],
                &state_tiled,
                &experts_tiled,
                &experts_tiled,
                &experts_tiled,
                counts,
                offsets,
                &k
            )
        )
        .grid_x(self.grid_x(n))
        .grid_y(self.grid_y(m))
        .block_x(self.block_x())
        .smem(self.smem)
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.n_consumers * 128 + 1
    }

    fn grid_x(&self, n: usize) -> usize {
        n.div_ceil(self.stride_n * self.n_consumers)
    }

    // Upper bound on the total number of m-chunks summed over all experts: each
    // expert contributes `ceil(count / BM)` chunks, and `sum(count) <= m`, so the
    // sum is at most `ceil(m / BM) + n_experts` (one partial chunk per expert).
    // The kernel maps `blockIdx.y` to `(expert, local m-chunk)` and early-exits
    // for indices past the actual per-batch total, so over-provisioning is safe.
    fn grid_y(&self, m: usize) -> usize {
        m.div_ceil(self.bm) + self.n_experts
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsMatmulKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem)
    }
}

/// INT4-quantized expert grouped GEMM (Kimi-K2): the `INT4=true` instantiation
/// of `matmul_experts_wgmma`. Streams packed 4-bit weights + per-group bf16
/// scales; a dequant warpgroup unpacks them into bf16 B tiles before WGMMA.
#[derive(Clone)]
pub struct ExpertsInt4MatmulWgmmaLauncher<C> {
    stride_n: usize,
    n_consumers: usize,
    n_experts: usize,
    bm: usize,
    smem: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsInt4MatmulWgmmaLauncher<C> {
    pub fn with_consumers(
        n_experts: usize,
        bm: usize,
        stride_n: usize,
        q_size: usize,
        n_consumers: usize,
    ) -> Self {
        assert!(
            matches!(bm, 8 | 16 | 32 | 64 | 128),
            "INT4 WGMMA BM must be one of {{8,16,32,64,128}}"
        );
        assert!(q_size >= 2, "INT4 WGMMA ring depth must be >= 2");
        assert!(n_consumers >= 1, "INT4 WGMMA needs >= 1 consumer warpgroup");

        let bm_mma = bm.max(64);

        let kernel_name = format!(
            "matmul_experts_wgmma<{stride_n},{n_consumers},{q_size},{n_experts},{bm},true>"
        );

        let smem = {
            let bk = 64;

            let a_tile = bm_mma * bk * q_size * size_of::<bf16>();
            let b_packed_tile = stride_n * (bk / 8) * q_size * n_consumers * size_of::<i32>();
            let b_tile = stride_n * bk * q_size * n_consumers * size_of::<bf16>();
            let b_scale_tile = stride_n * 4 * q_size * n_consumers * size_of::<u32>();
            let d_out = bm_mma * stride_n * n_consumers * size_of::<bf16>();

            a_tile + b_packed_tile + b_tile + b_scale_tile + d_out
        };

        Self {
            stride_n,
            n_consumers,
            n_experts,
            bm,
            smem,
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        r: &TensorView<C>,
        state: &TensorView<C>,
        experts_packed: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
    ) -> Result<()> {
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "INT4 experts kernel currently supports bf16 activations only"
        );

        let m = r.shape()[0];
        let k = state.shape()[1];
        let n = experts_packed.shape()[1];
        let k_packed = experts_packed.shape()[2];
        let k_scale = experts_scale.shape()[2];
        let k_scale_pairs = k_scale / 2;

        assert_eq!(experts_packed.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[1], n);
        assert_eq!(k_packed * 8, k);
        assert_eq!(k_scale * 32, k);
        assert_eq!(k_scale % 2, 0);

        assert!(state.shape()[0] >= m);
        assert_eq!(r.shape()[1], n);

        // With CONSUMERS>1 each block owns `n_consumers` adjacent `stride_n`
        // stripes, so N must tile cleanly into `stride_n * n_consumers`.
        assert_eq!(
            n % (self.stride_n * self.n_consumers),
            0,
            "expert N={n} must be divisible by stride_n*n_consumers={}",
            self.stride_n * self.n_consumers
        );

        let bn = self.stride_n;
        let bm = self.bm;

        let out_tiled: [TensorMap<C>; 128] = std::array::from_fn(|i| {
            r.tile([usize::min(i + 1, m), bn], TensorMapSwizzle::None)
                .unwrap()
        });
        let state_tiled = state.tile([bm, 64], TensorMapSwizzle::Swizzle128B)?;
        let packed_tiled = experts_packed.tile([1, bn, 8], TensorMapSwizzle::None)?;
        let scale_tiled = experts_scale
            .view::<u32, _>([self.n_experts, n, k_scale_pairs])
            .tile([1, bn, 4], TensorMapSwizzle::None)?;

        // Slot 3 is the unified kernel's bf16 `experts` map, unused by the
        // INT4=true instantiation; pass the (valid) bf16 state map for it.
        gpu!(
            kernels,
            self.name(),
            args:(
                &out_tiled[0],
                &state_tiled,
                &state_tiled,
                &packed_tiled,
                &scale_tiled,
                counts,
                offsets,
                &k
            )
        )
        .grid_x(self.grid_x(n))
        .grid_y(self.grid_y(m))
        .block_x(self.block_x())
        .smem(self.smem)
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.n_consumers * 128 + 128 + 1
    }

    fn grid_x(&self, n: usize) -> usize {
        n.div_ceil(self.stride_n * self.n_consumers)
    }

    fn grid_y(&self, m: usize) -> usize {
        m.div_ceil(self.bm) + self.n_experts.min(m)
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsInt4MatmulWgmmaLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem)
    }
}

/// Dual-source variant for the fused gate_up tensor: `gate` and `up` are
/// `[n][k/8]` each; `dst` is the `[2n][k/32][4]` marlin tensor (gate rows
/// first -- the runtime gate_up layout).
pub(crate) fn marlin_repack_int4_gate_up_into(
    gate: &[u32],
    up: &[u32],
    dst: &mut [u32],
    n: usize,
    k: usize,
) {
    let k_packed = k / 8;
    assert_eq!(k % 32, 0);
    assert_eq!(gate.len(), n * k_packed);
    assert_eq!(up.len(), n * k_packed);
    assert_eq!(dst.len(), 2 * n * k_packed);
    for col in 0..n {
        marlin_repack_int4_row(&gate[col * k_packed..(col + 1) * k_packed], col, k, dst);
        marlin_repack_int4_row(&up[col * k_packed..(col + 1) * k_packed], n + col, k, dst);
    }
}

/// Repack one `[k/8]`-word row (k-adjacent nibbles) into marlin fragment
/// order at row `col` of `dst` (`[n][k/32][4]` flattened).
pub(crate) fn marlin_repack_int4_row(row: &[u32], col: usize, k: usize, dst: &mut [u32]) {
    for g in 0..k / 32 {
        // The 32 k-values of this group sit in words 4g..4g+4 of the row.
        let w = &row[g * 4..g * 4 + 4];
        for j in 0..4 {
            let mut word = 0u32;
            for (slot, off) in [0usize, 8, 16, 24, 1, 9, 17, 25].into_iter().enumerate() {
                let kk = 2 * j + off;
                word |= ((w[kk >> 3] >> ((kk & 7) * 4)) & 0xF) << (slot * 4);
            }
            dst[(col * (k / 32) + g) * 4 + j] = word;
        }
    }
}

/// Shuffle-eliding fused decode gate_up + SiLU GEMV. Routed row `r` gathers its
/// unshuffled token state and expert directly from the router output.
#[derive(Clone)]
pub struct ExpertsInt4MatmulDecodeDirectSiluLauncher<C> {
    n_experts: usize,
    top_k: usize,
    kernel_name: String,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsInt4MatmulDecodeDirectSiluLauncher<C> {
    pub fn new_c4(n_experts: usize, top_k: usize) -> Self {
        assert!(top_k > 0);
        Self {
            n_experts,
            top_k,
            kernel_name: format!("matmul_experts_int4_decode_direct_silu_c4<{n_experts},{top_k}>"),
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_shapes(
        &self,
        r: &TensorView<C>,
        state: &TensorView<C>,
        experts_packed: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        row_experts: &TensorView<u32>,
        m: usize,
    ) -> (usize, usize, usize, usize) {
        let k = state.shape()[1];
        let n = r.shape()[1];
        let k_packed = experts_packed.shape()[2];
        let k_scale = experts_scale.shape()[2];
        let out_stride = r.stride()[0];
        let state_stride = state.stride()[0];

        assert_eq!(experts_packed.shape()[0], self.n_experts);
        assert_eq!(experts_packed.shape()[1], 2 * n);
        assert_eq!(experts_scale.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[1], 2 * n);
        assert_eq!(k_packed * 8, k);
        assert_eq!(k_scale * 32, k);
        // Marlin group loop: 4-word groups must tile each K quarter.
        assert_eq!(k % 128, 0);
        // Both kernels issue 16-byte state loads, so every row must remain
        // aligned to eight bf16 values.
        assert_eq!(state_stride % 8, 0);
        assert!(r.shape()[0] >= m);
        assert!(state.shape()[0] >= m.div_ceil(self.top_k));
        assert!(row_experts.shape()[0] >= m);

        (k, n, out_stride, state_stride)
    }

    /// Shuffle-eliding launch: `state` is the per-token hidden state (rows =
    /// batch), `m` is the routed-row count (batch * top_k), `row_experts` is
    /// the router's raw expert_selection.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        r: &TensorView<C>,
        state: &TensorView<C>,
        experts_packed: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        row_experts: &TensorView<u32>,
        m: usize,
    ) -> Result<()> {
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "INT4 decode direct SiLU experts kernels currently support bf16 activations only"
        );
        let (k, n, out_stride, state_stride) =
            self.validate_shapes(r, state, experts_packed, experts_scale, row_experts, m);

        // One u32 pad after each 16-u32 (32-bf16) state group.
        let state_smem = (k / 32) * 17 * size_of::<u32>();
        gpu!(
            kernels,
            self.name(),
            args:(
                r,
                state,
                experts_packed,
                experts_scale,
                row_experts,
                &out_stride,
                &state_stride,
                &m,
                &n,
                &k
            )
        )
        .grid_x(n.div_ceil(4))
        .grid_y(m)
        .block_x(256)
        .smem(state_smem)
        .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsInt4MatmulDecodeDirectSiluLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Marlin-class gate_up+SiLU for batched decode MoE
/// (`matmul_experts_int4_decode_marlin_gate_silu`): one block per expert,
/// grouped row, or 16-row chunk and configurable gate/up column pair over the
/// load-time marlin-repacked weight layout (`marlin_repack_int4_row`:
/// `[E][2N][K/8]` u32, fragment-order nibbles) with lop3 dequant and a
/// configurable cp.async pipeline.
#[derive(Clone)]
pub struct ExpertsInt4MarlinGateSiluLauncher<C> {
    n_experts: usize,
    kc: usize,
    stages: usize,
    minb: usize,
    warps: usize,
    cols: usize,
    /// Gather A rows from compact token-major state through routed-row source
    /// indices instead of consuming a copied expert-major state buffer.
    state_gather: bool,
    row_schedule: bool,
    chunk_schedule: bool,
    compact_chunks: bool,
    tma_weights: bool,
    kernel_name: String,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsInt4MarlinGateSiluLauncher<C> {
    /// Compile-time launch configuration. Sixteen warps require `kc >= 256`
    /// because of the A-staging loop granularity. The four-warp specialization
    /// is also restricted to `kc >= 256` and the 16-column tile; existing
    /// launchers default to 64.
    pub fn with_config(
        n_experts: usize,
        kc: usize,
        stages: usize,
        minb: usize,
        warps: usize,
    ) -> Self {
        assert!(matches!(kc, 128 | 256 | 512));
        assert!((2..=4).contains(&stages));
        assert!((1..=8).contains(&minb));
        assert!(matches!(warps, 4 | 8 | 16));
        assert!(warps == 8 || kc >= 256);
        let cols = if warps == 4 { 16 } else { 64 };
        Self {
            n_experts,
            kc,
            stages,
            minb,
            warps,
            cols,
            state_gather: false,
            row_schedule: false,
            chunk_schedule: false,
            compact_chunks: false,
            tma_weights: false,
            kernel_name: format!(
                "matmul_experts_int4_decode_marlin_gate_silu<{n_experts},{kc},{stages},{minb},{warps},false,false,false,{cols}>"
            ),
            _d: PhantomData,
        }
    }

    fn refresh_name(&mut self) {
        self.kernel_name = format!(
            "matmul_experts_int4_decode_marlin_gate_silu<{},{},{},{},{},{},{},{},{},{}>",
            self.n_experts,
            self.kc,
            self.stages,
            self.minb,
            self.warps,
            self.state_gather,
            self.row_schedule,
            self.chunk_schedule,
            self.cols,
            self.compact_chunks
        );
        if self.tma_weights {
            self.kernel_name = self.kernel_name.replacen(
                "matmul_experts_int4_decode_marlin_gate_silu<",
                "matmul_experts_int4_decode_marlin_gate_silu_tma_weights<",
                1,
            );
        }
    }

    /// Stage unchanged INT4 weights and BF16 scales using SM90 TMA.
    ///
    /// # Panics
    /// Requires state-gathered compact chunks and a K tile of 256 or 512.
    #[track_caller]
    pub fn with_tma_weights(mut self) -> Self {
        assert!(self.state_gather && self.compact_chunks);
        assert!(matches!(self.kc, 256 | 512));
        self.tma_weights = true;
        self.refresh_name();
        self
    }

    pub fn with_col_tile(mut self, cols: usize) -> Self {
        assert!(matches!(cols, 16 | 32 | 64));
        assert_eq!(
            self.warps == 4,
            cols == 16,
            "the four-warp launcher requires 16 columns, and 16 columns require four warps"
        );
        assert!(cols.is_multiple_of((self.warps / 2) * 8));
        self.cols = cols;
        self.refresh_name();
        self
    }

    pub fn with_state_gather(mut self) -> Self {
        self.state_gather = true;
        self.refresh_name();
        self
    }

    pub fn with_row_schedule(mut self) -> Self {
        assert!(self.state_gather);
        assert!(!self.chunk_schedule);
        self.row_schedule = true;
        self.refresh_name();
        self
    }

    pub fn with_chunk_schedule(mut self) -> Self {
        assert!(self.state_gather);
        assert!(!self.row_schedule);
        self.chunk_schedule = true;
        self.refresh_name();
        self
    }

    /// `launch_gather_chunks` consumes packed tasks from the compact prefix map.
    pub fn with_compact_chunk_schedule(mut self) -> Self {
        assert!(self.n_experts < 4096);
        self = self.with_chunk_schedule();
        self.compact_chunks = true;
        self.refresh_name();
        self
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_impl(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,              // [routed, n] fused silu(gate)*up
        state: &TensorView<C>,            // [routed, k] shuffled expert inputs
        experts_marlin: &TensorView<u32>, // [E, 2n, k/8] marlin-packed
        experts_scale: &TensorView<C>,    // [E, 2n, k/32]
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        row_sources: &TensorView<u32>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "marlin gate kernel currently supports bf16 activations only"
        );
        let routed_rows = out.shape()[0];
        let k = state.shape()[1];
        let two_n = experts_marlin.shape()[1];
        let n = two_n / 2;
        let k_packed = experts_marlin.shape()[2];
        assert!(routed_rows > 0);
        assert!(state.shape()[0] > 0);
        assert_eq!(experts_marlin.shape()[0], self.n_experts);
        assert_eq!(k_packed * 8, k);
        assert_eq!(experts_scale.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[1], 2 * n);
        assert_eq!(experts_scale.shape()[2], k / 32);
        assert_eq!(n % self.cols, 0);
        assert_eq!(out.shape()[1], n);
        if self.state_gather {
            assert!(row_sources.shape()[0] >= routed_rows);
        } else {
            assert!(state.shape()[0] >= routed_rows);
        }
        if self.row_schedule || self.chunk_schedule {
            assert!(routed_rows <= 65_535);
            assert!(row_experts.shape()[0] >= routed_rows);
        }
        if !self.row_schedule {
            assert!(counts.shape()[0] >= self.n_experts);
            assert!(offsets.shape()[0] >= self.n_experts);
        }
        assert!(!self.chunk_schedule || self.state_gather);
        assert!(!(self.row_schedule && self.chunk_schedule));
        assert_eq!(
            k % self.kc,
            0,
            "k must be a multiple of the configured marlin gate chunk"
        );

        let out_stride = out.stride()[0];
        let state_stride = state.stride()[0];
        assert!(out_stride >= n);
        assert!(state_stride >= k);

        if self.tma_weights {
            let weights_map = experts_marlin
                .view::<u32, _>([self.n_experts * 2 * n, k / 8])
                .tile([self.cols, 32], TensorMapSwizzle::Swizzle128B)?;
            let scales_map = experts_scale
                .view::<C, _>([self.n_experts * 2 * n, k / 32])
                .tile([self.cols, self.kc / 32], TensorMapSwizzle::None)?;
            gpu!(kernels, self.name(), args:(out, state, &weights_map, &scales_map,
                counts, offsets, row_sources, row_experts, &out_stride, &state_stride, &n, &k))
            .grid_x(n / self.cols)
            .grid_y(marlin_chunk_grid_size(self.n_experts, routed_rows))
            .block_x(self.warps * 32)
            .call_in(stream)?;
            return Ok(());
        }

        gpu!(
            kernels,
            self.name(),
            args:(
                out,
                state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                row_sources,
                row_experts,
                &out_stride,
                &state_stride,
                &n,
                &k
            )
        )
        .grid_x(n / self.cols)
        .grid_y(if self.compact_chunks {
            marlin_chunk_grid_size(self.n_experts, routed_rows)
        } else if self.row_schedule || self.chunk_schedule {
            routed_rows
        } else {
            self.n_experts
        })
        .block_x(self.warps * 32)
        .call_in(stream)?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
    ) -> Result<()> {
        assert!(!self.state_gather && !self.row_schedule && !self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                counts,
                counts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        token_state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        row_sources: &TensorView<u32>,
    ) -> Result<()> {
        assert!(self.state_gather && !self.row_schedule && !self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                token_state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                row_sources,
                counts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather_rows(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        token_state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        row_sources: &TensorView<u32>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert!(self.state_gather && self.row_schedule && !self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                token_state,
                experts_marlin,
                experts_scale,
                row_experts,
                row_experts,
                row_sources,
                row_experts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather_chunks(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        token_state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        row_sources: &TensorView<u32>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert!(self.state_gather && !self.row_schedule && self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                token_state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                row_sources,
                row_experts,
            )
        }
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsInt4MarlinGateSiluLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        // stages x (2*cols rows x (gc*4+4) words weights + scales + A); the f32
        // gate/up accumulator tiles alias the pipeline buffers.
        let gc = self.kc / 32;
        let ws = 2 * self.cols * (gc * 4 + 4) * 4;
        let ss = 2 * self.cols * gc.max(8) * 2;
        let asm = 16 * (self.kc + 8) * 2;
        Some(self.stages * (ws + ss + asm))
    }
}

/// Marlin-class decode down-proj (`matmul_experts_int4_decode_marlin_down`):
/// tensor-core m16n8k16 blocks, one per (expert, grouped row, or 16-row chunk;
/// NTILE-col tile), over the marlin-repacked layout (`[E][N][K/8]` u32,
/// fragment-order nibbles).
/// n % NTILE == 0, k % 32 == 0, k <= 512. Writes plain bf16 dots per shuffled
/// row. SPLIT=2 stages the weight tile as two column-half commit groups so
/// the first m-chunk's compute starts after half the tile lands.
#[derive(Clone)]
pub struct ExpertsInt4MarlinDownLauncher<C> {
    n_experts: usize,
    k: usize,
    ntile: usize,
    minb: usize,
    split: usize,
    row_schedule: bool,
    chunk_schedule: bool,
    compact_chunks: bool,
    tma_weights: bool,
    kernel_name: String,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsInt4MarlinDownLauncher<C> {
    /// Compile-time columns-per-block, occupancy, and staging configuration.
    /// `k` (the contraction dim) is baked into the template: strides and the
    /// scale-group loop are compile-time.
    pub fn with_config(
        n_experts: usize,
        k: usize,
        ntile: usize,
        minb: usize,
        split: usize,
    ) -> Self {
        assert!(matches!(ntile, 128 | 256));
        assert!((1..=8).contains(&minb));
        assert!(matches!(split, 1 | 2));
        assert_eq!(k % 32, 0);
        assert!(k <= 512);
        let kg = k / 32;
        Self {
            n_experts,
            k,
            ntile,
            minb,
            split,
            row_schedule: false,
            chunk_schedule: false,
            compact_chunks: false,
            tma_weights: false,
            kernel_name: format!(
                "matmul_experts_int4_decode_marlin_down<{n_experts},{kg},{ntile},{minb},{split},false,false>"
            ),
            _d: PhantomData,
        }
    }

    fn refresh_name(&mut self) {
        self.kernel_name = format!(
            "matmul_experts_int4_decode_marlin_down<{},{},{},{},{},{},{},{}>",
            self.n_experts,
            self.k / 32,
            self.ntile,
            self.minb,
            self.split,
            self.row_schedule,
            self.chunk_schedule,
            self.compact_chunks
        );
        if self.tma_weights {
            self.kernel_name = self.kernel_name.replacen(
                "matmul_experts_int4_decode_marlin_down<",
                "matmul_experts_int4_decode_marlin_down_tma_weights<",
                1,
            );
        }
    }

    pub fn with_row_schedule(mut self) -> Self {
        assert!(!self.chunk_schedule);
        self.row_schedule = true;
        self.refresh_name();
        self
    }

    pub fn with_chunk_schedule(mut self) -> Self {
        assert!(!self.row_schedule);
        self.chunk_schedule = true;
        self.refresh_name();
        self
    }

    /// `launch_chunks` consumes the same packed tasks as the compact gate path.
    pub fn with_compact_chunk_schedule(mut self) -> Self {
        assert!(self.n_experts < 4096);
        self = self.with_chunk_schedule();
        self.compact_chunks = true;
        self.refresh_name();
        self
    }

    /// Bulk-stage unchanged K256 compact-down weights/scales with SM90 TMA.
    ///
    /// # Panics
    /// Requires compact chunk scheduling, K=256, and an unsplit tile.
    #[track_caller]
    pub fn with_tma_weights(mut self) -> Self {
        assert!(self.compact_chunks && self.chunk_schedule && !self.row_schedule);
        assert_eq!(self.k, 256);
        assert_eq!(self.split, 1);
        self.tma_weights = true;
        self.refresh_name();
        self
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_impl(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        state: &TensorView<C>,
        experts_marlin: &TensorView<u32>, // [E, n, k/8] marlin-packed
        experts_scale: &TensorView<C>,    // [E, n, k/32]
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "marlin down kernel currently supports bf16 activations only"
        );

        let routed_rows = out.shape()[0];
        let k = state.shape()[1];
        let n = out.shape()[1];
        let k_packed = experts_marlin.shape()[2];
        let out_stride = out.stride()[0];
        let state_stride = state.stride()[0];

        assert!(routed_rows > 0);
        assert!(state.shape()[0] >= routed_rows);
        assert_eq!(k, self.k, "marlin_down launcher is k-specialized");
        assert_eq!(experts_marlin.shape()[0], self.n_experts);
        assert_eq!(experts_marlin.shape()[1], n);
        assert_eq!(k_packed * 8, k);
        assert_eq!(experts_scale.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[1], n);
        assert_eq!(experts_scale.shape()[2], k / 32);
        assert_eq!(n % self.ntile, 0);
        assert!(out_stride >= n);
        assert!(state_stride >= k);
        if self.row_schedule || self.chunk_schedule {
            assert!(routed_rows <= 65_535);
            assert!(row_experts.shape()[0] >= routed_rows);
        }
        if !self.row_schedule {
            assert!(counts.shape()[0] >= self.n_experts);
            assert!(offsets.shape()[0] >= self.n_experts);
        }
        if self.chunk_schedule {
            assert_eq!(
                k % 256,
                0,
                "chunk-scheduled marlin down requires k to be a multiple of 256"
            );
        }
        assert!(!(self.row_schedule && self.chunk_schedule));

        if self.tma_weights {
            let weights_map = experts_marlin
                .view::<u32, _>([self.n_experts * n, k / 8])
                .tile([self.ntile, k / 8], TensorMapSwizzle::Swizzle128B)?;
            let scales_map = experts_scale
                .view::<C, _>([self.n_experts * n, k / 32])
                .tile([self.ntile, k / 32], TensorMapSwizzle::None)?;
            gpu!(kernels, self.name(), args:(out, state, &weights_map, &scales_map,
                counts, offsets, row_experts, &out_stride, &state_stride, &n, &k))
            .grid_x(n / self.ntile)
            .grid_y(marlin_chunk_grid_size(self.n_experts, routed_rows))
            .block_x(256)
            .smem(self.shared_bytes())
            .call_in(stream)?;
            return Ok(());
        }

        gpu!(
            kernels,
            self.name(),
            args:(
                out,
                state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                row_experts,
                &out_stride,
                &state_stride,
                &n,
                &k
            )
        )
        .grid_x(n / self.ntile)
        .grid_y(if self.compact_chunks {
            marlin_chunk_grid_size(self.n_experts, routed_rows)
        } else if self.row_schedule || self.chunk_schedule {
            routed_rows
        } else {
            self.n_experts
        })
        .block_x(256)
        .smem(self.shared_bytes())
        .call_in(stream)?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
    ) -> Result<()> {
        assert!(!self.row_schedule && !self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                counts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rows(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert!(self.row_schedule && !self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                state,
                experts_marlin,
                experts_scale,
                row_experts,
                row_experts,
                row_experts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_chunks(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        state: &TensorView<C>,
        experts_marlin: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        row_experts: &TensorView<u32>,
    ) -> Result<()> {
        assert!(!self.row_schedule && self.chunk_schedule);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                out,
                state,
                experts_marlin,
                experts_scale,
                counts,
                offsets,
                row_experts,
            )
        }
    }
}

impl<C> ExpertsInt4MarlinDownLauncher<C> {
    fn shared_bytes(&self) -> usize {
        let pad = if self.tma_weights { 0 } else { 4 };
        self.ntile * (self.k / 8 + pad) * 4 + 16 * (self.k + 8) * 2
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsInt4MarlinDownLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        // TMA swizzles the weight tile; ordinary staging uses a four-word pad.
        // Both share the 16-row A tile. Static+dynamic can exceed 48 KB at K256,
        // so opt in with the same exact size used by the launch.
        Some(self.shared_bytes())
    }
}

/// Fused decode down GEMV + weighted top-k unshuffle-add
/// (`matmul_experts_int4_decode_direct_add_topk`). One block per (batch token,
/// col-tile); folds the down projection, routing-weight scaling, and the
/// scatter-add into `hidden_state` into a single launch.
#[derive(Clone)]
pub struct ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C> {
    n_experts: usize,
    top_k: usize,
    kernel_name: String,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C> {
    /// Shuffle-eliding configuration: state rows are in routed order (source =
    /// routed row), and `expert_selection` is the router's raw output.
    pub fn new(n_experts: usize, top_k: usize) -> Self {
        assert_eq!(top_k, 8, "direct add-topk kernel requires eight warps/tops");
        Self {
            n_experts,
            top_k,
            kernel_name: format!("matmul_experts_int4_decode_direct_add_topk<{n_experts},{top_k}>"),
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        hidden_state: &TensorView<C>,
        state: &TensorView<C>,
        experts_packed: &TensorView<u32>,
        experts_scale: &TensorView<C>,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        batch_size: usize,
    ) -> Result<()> {
        assert_eq!(
            C::DTYPE,
            DType::Bfloat16,
            "INT4 decode direct add-topk experts kernel currently supports bf16 activations only"
        );

        let routed = batch_size * self.top_k;
        let k = state.shape()[1];
        let n = experts_packed.shape()[1];
        let k_packed = experts_packed.shape()[2];
        let k_scale = experts_scale.shape()[2];
        let out_stride = hidden_state.stride()[0];
        let state_stride = state.stride()[0];

        assert_eq!(experts_packed.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[0], self.n_experts);
        assert_eq!(experts_scale.shape()[1], n);
        assert_eq!(k_packed * 8, k);
        assert_eq!(k_scale * 32, k);
        // The kernel reads pairs of bf16 state values as u32.
        assert_eq!(state_stride % 2, 0);
        assert!(hidden_state.shape()[0] >= batch_size);
        assert_eq!(hidden_state.shape()[1], n);
        assert!(state.shape()[0] >= routed);
        assert!(expert_selection.shape()[0] >= routed);
        assert!(expert_scale.shape()[0] >= routed);

        gpu!(
            kernels,
            self.name(),
            args:(
                hidden_state,
                state,
                experts_packed,
                experts_scale,
                expert_selection,
                expert_scale,
                &out_stride,
                &state_stride,
                &batch_size,
                &n,
                &k
            )
        )
        .grid_x(n.div_ceil(4))
        .grid_y(batch_size)
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative;
    use half::bf16;
    use rand::Rng;

    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::experts::{
        ExpertsInt4MarlinDownLauncher, ExpertsInt4MarlinGateSiluLauncher,
        ExpertsInt4MatmulDecodeDirectAddTopkLauncher, ExpertsInt4MatmulDecodeDirectSiluLauncher,
        ExpertsInt4MatmulWgmmaLauncher, ExpertsMatmulKernelLauncher,
    };
    use crate::cuda::kernels::test::rand_vec;
    use crate::cuda::kernels::{KernelCompiler, KernelLauncher};
    use crate::cuda::tensor::TensorView;

    fn ref_matmul(a: &[bf16], b: &[bf16], k: usize) -> Vec<bf16> {
        a.chunks(k)
            .flat_map(|a| {
                b.chunks(a.len()).map(|b| {
                    bf16::from_f32(
                        b.iter()
                            .zip(a.iter())
                            .map(|(&b, &a)| b.to_f32() * a.to_f32())
                            .sum(),
                    )
                })
            })
            .collect()
    }

    fn random_counts(n_experts: usize, mut batch_size: usize) -> Vec<u32> {
        let g = || {
            let next = rand::rng().random_range(0..=batch_size);
            batch_size -= next;
            next as u32
        };

        let mut c = Vec::from_iter(std::iter::repeat_with(g).take(n_experts - 1));
        c.push(batch_size as u32);
        c
    }

    #[test]
    fn matmul_experts() {
        let hidden_size = 512;
        let intermediate_size = 1024;
        // Large enough that some experts exceed both 64 and 128 tokens so the
        // BM=64 and BM=128 main loops (multi-tile) are both exercised.
        let batch_sz = 320;
        let n_experts = 16;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        // Validate both M-tile sizes against the same reference.
        let launchers = [
            ExpertsMatmulKernelLauncher::<bf16>::with_config(n_experts, 128, 128),
            ExpertsMatmulKernelLauncher::<bf16>::with_config(n_experts, 128, 64),
        ];

        let kernels = KernelCompiler::new(
            launchers
                .iter()
                .map(|l| l as &dyn KernelLauncher)
                .collect::<Vec<_>>(),
        )
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();

        let state = rand_vec(batch_sz * hidden_size);
        let experts = rand_vec(n_experts * intermediate_size * hidden_size);

        let counts = random_counts(n_experts, batch_sz);
        let offsets = counts
            .iter()
            .scan(0, |s, &v| {
                *s += v;
                Some(*s)
            })
            .collect::<Vec<_>>();

        let state_tens = TensorView::load(s, &state, [batch_sz, hidden_size]).unwrap();
        let experts_tens =
            TensorView::load(s, &experts, [n_experts, intermediate_size, hidden_size]).unwrap();
        let counts_tens = TensorView::load(s, &counts, [n_experts]).unwrap();
        let offsets_tens = TensorView::load(s, &offsets, [n_experts]).unwrap();

        s.sync().unwrap();

        // Perform reference experts matmul
        let mut ref_res = Vec::new();
        for (i, (count, offset)) in counts.iter().copied().zip(offsets).enumerate() {
            let offset = (offset - count) as usize;
            let count = count as usize;

            let st = &state[offset * hidden_size..(offset + count) * hidden_size];
            let e = &experts[i * (intermediate_size * hidden_size)
                ..(i + 1) * (intermediate_size * hidden_size)];

            ref_res.extend_from_slice(&ref_matmul(st, e, hidden_size));
        }

        for ex in &launchers {
            let r_tens = TensorView::<bf16>::calloc(s, [batch_sz, intermediate_size]).unwrap();
            unsafe {
                ex.launch(
                    &kernels,
                    s,
                    &r_tens,
                    &state_tens,
                    &experts_tens,
                    &counts_tens,
                    &offsets_tens,
                )
                .unwrap();
            }

            let r = r_tens.to_page_locked_vec(s).unwrap();
            s.sync().unwrap();

            compare_vecs_relative(&r, &ref_res);
        }
    }

    fn dequant_expert_int4(
        packed: &[u32],
        scales: &[bf16],
        k: usize,
        n: usize,
        k_packed: usize,
        k_scale: usize,
    ) -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; n * k];

        for col in 0..n {
            let packed_row_off = col * k_packed;
            let scale_row_off = col * k_scale;

            for kk in 0..k {
                let p = packed[packed_row_off + (kk >> 3)];
                let q = ((p >> ((kk & 7) * 4)) & 0x0f) as i32 - 8;

                let s = scales[scale_row_off + (kk >> 5)].to_f32();
                out[col * k + kk] = bf16::from_f32(q as f32 * s);
            }
        }

        out
    }

    #[test]
    fn matmul_experts_wgmma_int4() {
        let hidden_size = 512;
        let intermediate_size = 1024;
        let batch_sz = 8;
        let n_experts = 384;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let k = hidden_size;
        let n = intermediate_size;
        let k_packed = k / 8;
        let k_scale = k / 32;

        let launcher =
            ExpertsInt4MatmulWgmmaLauncher::<bf16>::with_consumers(n_experts, 64, 128, 4, 1);

        let kernels = KernelCompiler::new(vec![&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        // Full-range data is fine here: this kernel rounds dequantized
        // weights to bf16 before the MMA, so the bf16-dequant reference
        // matches its semantics.
        let state = rand_vec(batch_sz * hidden_size);

        let mut rng = rand::rng();
        let mut experts_packed = vec![0u32; n_experts * n * k_packed];
        let mut experts_scale = vec![bf16::ZERO; n_experts * n * k_scale];

        for expert in 0..n_experts {
            for col in 0..n {
                let row = expert * n + col;
                for g in 0..k_scale {
                    let scale = rng.random_range(0.1f32..16f32);
                    experts_scale[row * k_scale + g] = bf16::from_f32(scale);
                }
                for p in 0..k_packed {
                    let mut word = 0u32;
                    for nibble in 0..8 {
                        let q = rng.random_range(-8i32..=7i32);
                        let enc = (q + 8) as u32;
                        word |= enc << (nibble * 4);
                    }
                    experts_packed[row * k_packed + p] = word;
                }
            }
        }

        let counts = random_counts(n_experts, batch_sz);
        let offsets = counts
            .iter()
            .scan(0, |s, &v| {
                *s += v;
                Some(*s)
            })
            .collect::<Vec<_>>();

        // The kernel consumes the marlin fragment-order layout (the runtime
        // load path repacks at load); the CPU reference below still dequants
        // the k-adjacent original.
        let mut experts_marlin = vec![0u32; experts_packed.len()];
        for e in 0..n_experts {
            repack_int4_matrix_into(
                &experts_packed[e * n * k_packed..(e + 1) * n * k_packed],
                &mut experts_marlin[e * n * k_packed..(e + 1) * n * k_packed],
                n,
                k,
            );
        }

        let r_tens = TensorView::<bf16>::calloc(s, [batch_sz, intermediate_size]).unwrap();
        let state_tens = TensorView::load(s, &state, [batch_sz, hidden_size]).unwrap();
        let packed_tens = TensorView::load(s, &experts_marlin, [n_experts, n, k_packed]).unwrap();
        let scale_tens = TensorView::load(s, &experts_scale, [n_experts, n, k_scale]).unwrap();
        let counts_tens = TensorView::load(s, &counts, [n_experts]).unwrap();
        let offsets_tens = TensorView::load(s, &offsets, [n_experts]).unwrap();

        s.sync().unwrap();

        let mut ref_res = vec![bf16::ZERO; batch_sz * n];
        for (i, (count, offset)) in counts.iter().copied().zip(offsets.iter()).enumerate() {
            let offset = (offset - count) as usize;
            let count = count as usize;
            if count == 0 {
                continue;
            }

            let s_slice = &state[offset * k..(offset + count) * k];
            let p_slice = &experts_packed[i * (n * k_packed)..(i + 1) * (n * k_packed)];
            let sc_slice = &experts_scale[i * (n * k_scale)..(i + 1) * (n * k_scale)];

            let e_slice = dequant_expert_int4(p_slice, sc_slice, k, n, k_packed, k_scale);
            let ref_chunk = ref_matmul(s_slice, &e_slice, k);
            ref_res[offset * n..(offset + count) * n].copy_from_slice(&ref_chunk);
        }

        unsafe {
            launcher
                .launch(
                    &kernels,
                    s,
                    &r_tens,
                    &state_tens,
                    &packed_tens,
                    &scale_tens,
                    &counts_tens,
                    &offsets_tens,
                )
                .unwrap();
        }

        let r = r_tens.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();

        compare_vecs_relative(&r, &ref_res);
    }

    #[test]
    fn matmul_experts_wgmma_int4_bm128_padded_strided_state() {
        let n_experts = 4;
        let k = 256;
        let n = 128;
        let logical_m = 131;
        let capacity = 256;
        let k_packed = k / 8;
        let k_scale = k / 32;
        let counts = vec![5u32, 70, 56, 0];
        let offsets = counts
            .iter()
            .scan(0, |sum, &count| {
                *sum += count;
                Some(*sum)
            })
            .collect::<Vec<_>>();
        assert_eq!(counts.iter().sum::<u32>(), logical_m as u32);
        assert!(counts.iter().any(|&count| count > 64));
        assert!(
            offsets
                .iter()
                .zip(&counts)
                .any(|(&end, &count)| count != 0 && end > count)
        );
        assert!(counts.iter().any(|&count| count != 0 && count % 128 != 0));

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let launcher =
            ExpertsInt4MatmulWgmmaLauncher::<bf16>::with_consumers(n_experts, 128, 128, 4, 1);
        let kernels = KernelCompiler::new(vec![&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let mut rng = rand::rng();
        let state_backing = (0..capacity * 2 * k)
            .map(|_| {
                let magnitude = rng.random_range(0.125f32..1.0f32);
                bf16::from_f32(if rng.random() { magnitude } else { -magnitude })
            })
            .collect::<Vec<_>>();
        let state = state_backing
            .chunks_exact(2 * k)
            .take(logical_m)
            .flat_map(|row| row[..k].iter().copied())
            .collect::<Vec<_>>();

        let mut experts_packed = vec![0u32; n_experts * n * k_packed];
        let mut experts_scale = vec![bf16::ZERO; n_experts * n * k_scale];
        for row in 0..n_experts * n {
            for group in 0..k_scale {
                experts_scale[row * k_scale + group] =
                    bf16::from_f32(rng.random_range(0.1f32..1.0f32));
            }
            for packed_col in 0..k_packed {
                let mut word = 0u32;
                for nibble in 0..8 {
                    let q = loop {
                        let q = rng.random_range(-8i32..=7i32);
                        if q != 0 {
                            break q;
                        }
                    };
                    word |= ((q + 8) as u32) << (nibble * 4);
                }
                experts_packed[row * k_packed + packed_col] = word;
            }
        }
        let experts_marlin = marlized(&experts_packed, n_experts, n, k);

        let r_tens = TensorView::<bf16>::calloc(s, [logical_m, n]).unwrap();
        let state_backing_tens = TensorView::load(s, &state_backing, [capacity, 2 * k]).unwrap();
        let (state_tens, _) = state_backing_tens.split_at_col(k);
        assert_eq!(state_tens.shape()[0], capacity);
        assert_eq!(state_tens.shape()[1], k);
        assert_eq!(state_tens.stride()[0], 2 * k);
        let packed_tens = TensorView::load(s, &experts_marlin, [n_experts, n, k_packed]).unwrap();
        let scale_tens = TensorView::load(s, &experts_scale, [n_experts, n, k_scale]).unwrap();
        let counts_tens = TensorView::load(s, &counts, [n_experts]).unwrap();
        let offsets_tens = TensorView::load(s, &offsets, [n_experts]).unwrap();
        s.sync().unwrap();

        let mut ref_res = vec![bf16::ZERO; logical_m * n];
        for (expert, (&count, &end)) in counts.iter().zip(offsets.iter()).enumerate() {
            let count = count as usize;
            let start = end as usize - count;
            if count == 0 {
                continue;
            }

            let dequant = dequant_expert_int4(
                &experts_packed[expert * n * k_packed..(expert + 1) * n * k_packed],
                &experts_scale[expert * n * k_scale..(expert + 1) * n * k_scale],
                k,
                n,
                k_packed,
                k_scale,
            );
            let reference = ref_matmul(&state[start * k..(start + count) * k], &dequant, k);
            ref_res[start * n..(start + count) * n].copy_from_slice(&reference);
        }

        for _ in 0..4 {
            unsafe {
                launcher
                    .launch(
                        &kernels,
                        s,
                        &r_tens,
                        &state_tens,
                        &packed_tens,
                        &scale_tens,
                        &counts_tens,
                        &offsets_tens,
                    )
                    .unwrap();
            }
            s.sync().unwrap();
        }

        let r = r_tens.to_page_locked_vec(s).unwrap();
        assert_eq!(r.len(), logical_m * n);
        compare_vecs_relative(&r, &ref_res);
    }

    fn rand_vec_moderate(size: usize) -> Vec<bf16> {
        let mut rng = rand::rng();
        Vec::from_iter(
            std::iter::repeat_with(|| bf16::from_f32(rng.random_range(-1f32..1f32))).take(size),
        )
    }

    fn rand_int4_experts_moderate(
        n_experts: usize,
        n: usize,
        k_packed: usize,
        k_scale: usize,
    ) -> (Vec<u32>, Vec<bf16>) {
        rand_int4_experts_scaled(n_experts, n, k_packed, k_scale, 1.0)
    }

    fn rand_int4_experts_scaled(
        n_experts: usize,
        n: usize,
        k_packed: usize,
        k_scale: usize,
        max_scale: f32,
    ) -> (Vec<u32>, Vec<bf16>) {
        let mut rng = rand::rng();
        let mut packed = vec![0u32; n_experts * n * k_packed];
        let mut scale = vec![bf16::ZERO; n_experts * n * k_scale];
        for row in 0..n_experts * n {
            for g in 0..k_scale {
                scale[row * k_scale + g] = bf16::from_f32(rng.random_range(0.1f32..max_scale));
            }
            for p in 0..k_packed {
                let mut word = 0u32;
                for nibble in 0..8 {
                    let q = rng.random_range(-8i32..=7i32);
                    word |= ((q + 8) as u32) << (nibble * 4);
                }
                packed[row * k_packed + p] = word;
            }
        }
        (packed, scale)
    }

    fn silu_one(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn shuffled_layout(
        m: usize,
        k: usize,
        n_experts: usize,
        state: &[bf16],
        row_experts: &[u32],
    ) -> (Vec<u32>, Vec<bf16>, Vec<u32>, Vec<u32>) {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&r| row_experts[r]);
        let mut counts = vec![0u32; n_experts];
        for &e in row_experts.iter() {
            counts[e as usize] += 1;
        }
        let mut ends = vec![0u32; n_experts];
        let mut acc = 0u32;
        for e in 0..n_experts {
            acc += counts[e];
            ends[e] = acc;
        }
        let shuffled_state: Vec<bf16> = order
            .iter()
            .flat_map(|&r| state[r * k..(r + 1) * k].iter().copied())
            .collect();
        let shuffled_experts: Vec<u32> = order.iter().map(|&r| row_experts[r]).collect();
        (shuffled_experts, shuffled_state, counts, ends)
    }

    fn compact_chunk_tasks(counts: &[u32]) -> Vec<u32> {
        let routed = counts.iter().map(|&count| count as usize).sum();
        let mut tasks = vec![u32::MAX; routed];
        let mut begin = 0u32;
        let mut task = 0;
        for (expert, &count) in counts.iter().enumerate() {
            for row in (0..count).step_by(16) {
                let length = (count - row).min(16);
                tasks[task] = (begin + row) | ((expert as u32) << 16) | ((length - 1) << 28);
                task += 1;
            }
            begin += count;
        }
        tasks
    }

    fn repack_int4_matrix_into(src: &[u32], dst: &mut [u32], n: usize, k: usize) {
        let k_packed = k / 8;
        assert_eq!(k % 32, 0);
        assert_eq!(src.len(), n * k_packed);
        assert_eq!(dst.len(), n * k_packed);
        for col in 0..n {
            super::marlin_repack_int4_row(&src[col * k_packed..(col + 1) * k_packed], col, k, dst);
        }
    }

    /// Repack k-adjacent packed expert weights into the marlin runtime layout
    /// (what the load path produces). References keep using the original.
    fn marlized(packed: &[u32], n_experts: usize, n: usize, k: usize) -> Vec<u32> {
        let k_packed = k / 8;
        let mut out = vec![0u32; packed.len()];
        for e in 0..n_experts {
            repack_int4_matrix_into(
                &packed[e * n * k_packed..(e + 1) * n * k_packed],
                &mut out[e * n * k_packed..(e + 1) * n * k_packed],
                n,
                k,
            );
        }
        out
    }

    /// CPU check of the marlin fragment-order repack permutation: every
    /// (col, k) nibble must survive at its marlin position.
    #[test]
    fn marlin_repack_int4() {
        let n = 24;
        let k = 128;
        let k_packed = k / 8;
        let mut rng = rand::rng();
        let src: Vec<u32> = (0..n * k_packed).map(|_| rng.random()).collect();
        let mut dst = vec![0u32; src.len()];
        repack_int4_matrix_into(&src, &mut dst, n, k);
        for col in 0..n {
            for kk in 0..k {
                let q_orig = (src[col * k_packed + (kk >> 3)] >> ((kk & 7) * 4)) & 0xF;
                // Inverse of the repack: within group g, kk = 2j + off with
                // off = 8*(kk>>3 & 3) + (kk&1), slot = (kk&1)*4 + ((kk>>3)&3).
                let g = kk >> 5;
                let w = kk & 31;
                let j = (w & 7) >> 1;
                let slot = (w & 1) * 4 + (w >> 3);
                let q_marlin = (dst[(col * (k / 32) + g) * 4 + j] >> (slot * 4)) & 0xF;
                assert_eq!(q_orig, q_marlin, "col={col} k={kk}");
            }
        }
    }

    /// Marlin gate_up+silu vs the production WGMMA gate + CPU silu.
    #[test]
    fn matmul_experts_int4_decode_marlin_gate_silu() {
        check_matmul_experts_int4_decode_marlin_gate_silu(64);
    }

    /// Medium and large TP8 routed extents, hot experts spanning many 16-row
    /// tasks, and partial tiles must preserve Gather bits and allocation guards.
    #[test]
    fn large_fp8_decode_marlin_chunk_schedules_preserve_bits_and_guards() {
        for batch in [
            16, 32, 48, 64, 65, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256,
        ] {
            check_matmul_experts_int4_decode_marlin_gate_silu(batch * 8);
            check_matmul_experts_int4_decode_marlin_down(256, batch * 8);
        }
    }

    fn check_matmul_experts_int4_decode_marlin_gate_silu(m: usize) {
        let k = 7168;
        let n = 256;
        let two_n = 2 * n;
        let n_experts = 384usize;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let k_packed = k / 8;
        let k_scale = k / 32;

        let launcher =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 256, 3, 2, 8);
        let gather_launcher = launcher.clone().with_state_gather();
        let chunk_launcher =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 256, 4, 2, 8)
                .with_state_gather()
                .with_chunk_schedule();
        let compact_launcher = chunk_launcher.clone().with_compact_chunk_schedule();
        let compact_launcher_two_stage =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 256, 2, 2, 8)
                .with_state_gather()
                .with_compact_chunk_schedule();
        let compact_tma_weights =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 512, 2, 2, 8)
                .with_state_gather()
                .with_compact_chunk_schedule()
                .with_tma_weights();
        let chunk_launcher_16 =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 256, 4, 1, 4)
                .with_state_gather()
                .with_chunk_schedule()
                .with_col_tile(16);
        let row_launcher = launcher.clone().with_state_gather().with_row_schedule();
        let row_launcher_32 =
            ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(n_experts, 256, 3, 2, 8)
                .with_col_tile(32)
                .with_state_gather()
                .with_row_schedule();
        let wgmma =
            ExpertsInt4MatmulWgmmaLauncher::<bf16>::with_consumers(n_experts, 64, 128, 4, 1);
        let kernels = KernelCompiler::new(vec![
            &launcher as &dyn KernelLauncher,
            &gather_launcher as _,
            &chunk_launcher as _,
            &compact_launcher as _,
            &compact_launcher_two_stage as _,
            &compact_tma_weights as _,
            &chunk_launcher_16 as _,
            &row_launcher as _,
            &row_launcher_32 as _,
            &wgmma as _,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();

        let state_orig = rand_vec_moderate(m * k);
        let (packed, scale) = rand_int4_experts_moderate(n_experts, two_n, k_packed, k_scale);
        let mut row_experts = vec![7u32; m];
        let hot_end = m / 2 + 3;
        let tail_begin = m * 3 / 4 + 4;
        row_experts[hot_end..tail_begin].fill((n_experts - 1) as u32);
        for (i, expert) in row_experts[tail_begin..].iter_mut().enumerate() {
            *expert = ((32 + i * 17) % n_experts) as u32;
        }
        let (shuf_experts, state, counts, ends) =
            shuffled_layout(m, k, n_experts, &state_orig, &row_experts);
        assert!(counts.iter().filter(|&&count| count > 16).count() >= 2);
        assert!(counts.iter().any(|&count| count > 16 && count % 16 != 0));
        let mut row_sources: Vec<u32> = (0..m as u32).collect();
        row_sources.sort_by_key(|&r| row_experts[r as usize]);

        // Load-time marlin repack: per expert, [2n, k/8] k-adjacent -> same
        // shape in fragment order.
        let mut marlin = vec![0u32; n_experts * two_n * k_packed];
        for e in 0..n_experts {
            repack_int4_matrix_into(
                &packed[e * two_n * k_packed..(e + 1) * two_n * k_packed],
                &mut marlin[e * two_n * k_packed..(e + 1) * two_n * k_packed],
                two_n,
                k,
            );
        }

        let marker = bf16::from_f32(-19.0);
        let outputs = (0..8)
            .map(|_| TensorView::load(s, &vec![marker; (m + 2) * n], [m + 2, n]).unwrap())
            .collect::<Vec<_>>();
        let r_tens = outputs[0].slice(1..m + 1);
        let gather_r_tens = outputs[1].slice(1..m + 1);
        let chunk_r_tens = outputs[2].slice(1..m + 1);
        let compact_r_tens = outputs[3].slice(1..m + 1);
        let tasks = compact_chunk_tasks(&counts);
        let tasks_tens = TensorView::load(s, &tasks, [m]).unwrap();
        let chunk16_r_tens = outputs[4].slice(1..m + 1);
        let row_r_tens = outputs[5].slice(1..m + 1);
        let row_r_tens_32 = outputs[6].slice(1..m + 1);
        let compact_two_stage_r_tens = outputs[7].slice(1..m + 1);
        // Direct fragments must honor both source and destination row strides;
        // poison the unused columns and allocation boundaries independently.
        let tma_output =
            TensorView::load(s, &vec![marker; (m + 2) * two_n], [m + 2, two_n]).unwrap();
        let tma_r = tma_output.slice(1..m + 1).split_at_col(n).0;
        let mut strided_state = vec![marker; m * 2 * k];
        for row in 0..m {
            strided_state[row * 2 * k..row * 2 * k + k]
                .copy_from_slice(&state_orig[row * k..(row + 1) * k]);
        }
        let tma_state = TensorView::load(s, &strided_state, [m, 2 * k])
            .unwrap()
            .split_at_col(k)
            .0;
        let state_tens = TensorView::load(s, &state, [m, k]).unwrap();
        let state_orig_tens = TensorView::load(s, &state_orig, [m, k]).unwrap();
        let row_sources_tens = TensorView::load(s, &row_sources, [m]).unwrap();
        let row_experts_tens = TensorView::load(s, &shuf_experts, [m]).unwrap();
        let marlin_tens = TensorView::load(s, &marlin, [n_experts, two_n, k_packed]).unwrap();
        let scale_tens = TensorView::load(s, &scale, [n_experts, two_n, k_scale]).unwrap();
        let counts_tens = TensorView::load(s, &counts, [n_experts]).unwrap();
        let ends_tens = TensorView::load(s, &ends, [n_experts]).unwrap();
        s.sync().unwrap();

        // Reference: the production WGMMA gate_up (same marlin layout, same
        // bf16-dequant path, so the residual is reduction order only) + CPU
        // silu.
        let wgu = TensorView::<bf16>::calloc(s, [m, two_n]).unwrap();
        unsafe {
            wgmma
                .launch(
                    &kernels,
                    s,
                    &wgu,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                )
                .unwrap();
        }
        let wgu_h = wgu.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        let mut ref_res = vec![bf16::ZERO; m * n];
        for row in 0..m {
            for col in 0..n {
                let g = wgu_h[row * two_n + col].to_f32();
                let u = wgu_h[row * two_n + n + col].to_f32();
                ref_res[row * n + col] = bf16::from_f32(silu_one(g) * u);
            }
        }

        unsafe {
            launcher
                .launch(
                    &kernels,
                    s,
                    &r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                )
                .unwrap();
            gather_launcher
                .launch_gather(
                    &kernels,
                    s,
                    &gather_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &row_sources_tens,
                )
                .unwrap();
            chunk_launcher
                .launch_gather_chunks(
                    &kernels,
                    s,
                    &chunk_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &row_sources_tens,
                    &row_experts_tens,
                )
                .unwrap();
            compact_launcher
                .launch_gather_chunks(
                    &kernels,
                    s,
                    &compact_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &row_sources_tens,
                    &tasks_tens,
                )
                .unwrap();
            compact_launcher_two_stage
                .launch_gather_chunks(
                    &kernels,
                    s,
                    &compact_two_stage_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &row_sources_tens,
                    &tasks_tens,
                )
                .unwrap();
            // Four source-bound differential replays with padded row strides.
            for _ in 0..4 {
                compact_tma_weights
                    .launch_gather_chunks(
                        &kernels,
                        s,
                        &tma_r,
                        &tma_state,
                        &marlin_tens,
                        &scale_tens,
                        &counts_tens,
                        &ends_tens,
                        &row_sources_tens,
                        &tasks_tens,
                    )
                    .unwrap();
            }
            chunk_launcher_16
                .launch_gather_chunks(
                    &kernels,
                    s,
                    &chunk16_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &row_sources_tens,
                    &row_experts_tens,
                )
                .unwrap();
            row_launcher
                .launch_gather_rows(
                    &kernels,
                    s,
                    &row_r_tens,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &row_sources_tens,
                    &row_experts_tens,
                )
                .unwrap();
            row_launcher_32
                .launch_gather_rows(
                    &kernels,
                    s,
                    &row_r_tens_32,
                    &state_orig_tens,
                    &marlin_tens,
                    &scale_tens,
                    &row_sources_tens,
                    &row_experts_tens,
                )
                .unwrap();
        }
        let r = r_tens.to_page_locked_vec(s).unwrap();
        let gather_r = gather_r_tens.to_page_locked_vec(s).unwrap();
        let chunk_r = chunk_r_tens.to_page_locked_vec(s).unwrap();
        let compact_r = compact_r_tens.to_page_locked_vec(s).unwrap();
        let compact_two_stage_r = compact_two_stage_r_tens.to_page_locked_vec(s).unwrap();
        let chunk16_r = chunk16_r_tens.to_page_locked_vec(s).unwrap();
        let row_r = row_r_tens.to_page_locked_vec(s).unwrap();
        let row_r_32 = row_r_tens_32.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        let tma_bits = tma_output.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        for row in 0..m + 2 {
            for col in 0..two_n {
                let expected = if (1..m + 1).contains(&row) && col < n {
                    gather_r[(row - 1) * n + col]
                } else {
                    marker
                };
                assert_eq!(
                    tma_bits[row * two_n + col].to_bits(),
                    expected.to_bits(),
                    "TMA-weight exact output/padding guard m={m} row={row} col={col}"
                );
            }
        }
        cuda_jit::test_utils::compare_vecs_relative_tol(&r, &ref_res, 0.06, 0.01);
        cuda_jit::test_utils::compare_vecs_relative_tol(&gather_r, &r, 0.06, 0.01);
        assert_eq!(
            &gather_r[..],
            &chunk_r[..],
            "Gather and Chunks64 gate schedules must be bitwise identical"
        );
        assert_eq!(
            &gather_r[..],
            &compact_r[..],
            "Gather and compact chunk gate schedules must be bitwise identical"
        );
        assert_eq!(
            &gather_r[..],
            &compact_two_stage_r[..],
            "Two-stage compact gate must preserve Gather and four-stage bits"
        );
        assert_eq!(
            &gather_r[..],
            &chunk16_r[..],
            "Gather and Chunks16 gate schedules must be bitwise identical"
        );
        cuda_jit::test_utils::compare_vecs_relative_tol(&row_r, &ref_res, 0.06, 0.01);
        cuda_jit::test_utils::compare_vecs_relative_tol(&row_r_32, &ref_res, 0.06, 0.01);
        for output in outputs {
            let actual = output.to_page_locked_vec(s).unwrap();
            s.sync().unwrap();
            assert!(actual[..n].iter().all(|&value| value == marker));
            assert!(actual[(m + 1) * n..].iter().all(|&value| value == marker));
        }
    }

    fn check_matmul_experts_int4_decode_marlin_down(k: usize, m: usize) {
        let n = 512;
        let n_experts = 384usize;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let k_packed = k / 8;
        let k_scale = k / 32;

        let launcher = ExpertsInt4MarlinDownLauncher::<bf16>::with_config(n_experts, k, 256, 3, 1);
        let chunk_launcher = launcher.clone().with_chunk_schedule();
        let compact_launcher = launcher.clone().with_compact_chunk_schedule();
        let compact_launcher_minb4 =
            ExpertsInt4MarlinDownLauncher::<bf16>::with_config(n_experts, k, 256, 4, 1)
                .with_compact_chunk_schedule();
        let row_launcher = launcher.clone().with_row_schedule();
        let tma_launcher = (k == 256).then(|| compact_launcher_minb4.clone().with_tma_weights());
        let mut required = vec![
            &launcher as &dyn KernelLauncher,
            &chunk_launcher as &dyn KernelLauncher,
            &compact_launcher as &dyn KernelLauncher,
            &compact_launcher_minb4 as &dyn KernelLauncher,
            &row_launcher as &dyn KernelLauncher,
        ];
        if let Some(ref tma) = tma_launcher {
            required.push(tma as &dyn KernelLauncher);
        }
        let kernels = KernelCompiler::new(required)
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let state_orig = rand_vec_moderate(m * k);
        let (packed, scale) = rand_int4_experts_moderate(n_experts, n, k_packed, k_scale);
        let mut row_experts = vec![11u32; m];
        let hot_end = m / 2 + 1;
        let tail_begin = m * 3 / 4 + 3;
        row_experts[hot_end..tail_begin].fill((n_experts - 1) as u32);
        for (i, expert) in row_experts[tail_begin..].iter_mut().enumerate() {
            *expert = ((48 + i * 13) % n_experts) as u32;
        }
        let (shuf_experts, state, counts, ends) =
            shuffled_layout(m, k, n_experts, &state_orig, &row_experts);
        assert!(counts.iter().any(|&count| count > 16 && count % 16 != 0));

        let mut marlin = vec![0u32; n_experts * n * k_packed];
        for e in 0..n_experts {
            repack_int4_matrix_into(
                &packed[e * n * k_packed..(e + 1) * n * k_packed],
                &mut marlin[e * n * k_packed..(e + 1) * n * k_packed],
                n,
                k,
            );
        }

        let marker = bf16::from_f32(-19.0);
        let tma_output =
            TensorView::load(s, &vec![marker; (m + 2) * 2 * n], [m + 2, 2 * n]).unwrap();
        let tma_r = tma_output.slice(1..m + 1).split_at_col(n).0;
        let mut strided_state = vec![marker; m * 2 * k];
        for row in 0..m {
            strided_state[row * 2 * k..row * 2 * k + k]
                .copy_from_slice(&state[row * k..(row + 1) * k]);
        }
        let tma_state = TensorView::load(s, &strided_state, [m, 2 * k])
            .unwrap()
            .split_at_col(k)
            .0;
        let outputs = (0..5)
            .map(|_| TensorView::load(s, &vec![marker; (m + 2) * n], [m + 2, n]).unwrap())
            .collect::<Vec<_>>();
        let r_tens = outputs[0].slice(1..m + 1);
        let chunk_r_tens = outputs[1].slice(1..m + 1);
        let compact_r_tens = outputs[2].slice(1..m + 1);
        let tasks = compact_chunk_tasks(&counts);
        let tasks_tens = TensorView::load(s, &tasks, [m]).unwrap();
        let row_r_tens = outputs[3].slice(1..m + 1);
        let compact_minb4_r_tens = outputs[4].slice(1..m + 1);
        let state_tens = TensorView::load(s, &state, [m, k]).unwrap();
        let marlin_tens = TensorView::load(s, &marlin, [n_experts, n, k_packed]).unwrap();
        let scale_tens = TensorView::load(s, &scale, [n_experts, n, k_scale]).unwrap();
        let counts_tens = TensorView::load(s, &counts, [n_experts]).unwrap();
        let ends_tens = TensorView::load(s, &ends, [n_experts]).unwrap();
        let shuf_experts_tens = TensorView::load(s, &shuf_experts, [m]).unwrap();
        s.sync().unwrap();

        let mut ref_res = vec![bf16::ZERO; m * n];
        for row in 0..m {
            let e = shuf_experts[row] as usize;
            let p = &packed[e * n * k_packed..(e + 1) * n * k_packed];
            let sc = &scale[e * n * k_scale..(e + 1) * n * k_scale];
            let deq = dequant_expert_int4(p, sc, k, n, k_packed, k_scale);
            let dn = ref_matmul(&state[row * k..(row + 1) * k], &deq, k);
            ref_res[row * n..(row + 1) * n].copy_from_slice(&dn);
        }

        unsafe {
            row_launcher
                .launch_rows(
                    &kernels,
                    s,
                    &row_r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &shuf_experts_tens,
                )
                .unwrap();
        }

        unsafe {
            launcher
                .launch(
                    &kernels,
                    s,
                    &r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                )
                .unwrap();
            chunk_launcher
                .launch_chunks(
                    &kernels,
                    s,
                    &chunk_r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &shuf_experts_tens,
                )
                .unwrap();
            compact_launcher
                .launch_chunks(
                    &kernels,
                    s,
                    &compact_r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &tasks_tens,
                )
                .unwrap();
            compact_launcher_minb4
                .launch_chunks(
                    &kernels,
                    s,
                    &compact_minb4_r_tens,
                    &state_tens,
                    &marlin_tens,
                    &scale_tens,
                    &counts_tens,
                    &ends_tens,
                    &tasks_tens,
                )
                .unwrap();
        }

        if let Some(tma) = tma_launcher {
            for _ in 0..4 {
                unsafe {
                    tma.launch_chunks(
                        &kernels,
                        s,
                        &tma_r,
                        &tma_state,
                        &marlin_tens,
                        &scale_tens,
                        &counts_tens,
                        &ends_tens,
                        &tasks_tens,
                    )
                    .unwrap();
                }
            }
        }
        let r = r_tens.to_page_locked_vec(s).unwrap();
        let chunk_r = chunk_r_tens.to_page_locked_vec(s).unwrap();
        let compact_r = compact_r_tens.to_page_locked_vec(s).unwrap();
        let compact_minb4_r = compact_minb4_r_tens.to_page_locked_vec(s).unwrap();
        let row_r = row_r_tens.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        compare_vecs_relative(&r, &ref_res);
        let actual_tma = tma_output.to_page_locked_vec(s).unwrap();
        let state_after = tma_state.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        assert_eq!(
            &state_after[..],
            &state[..],
            "TMA down must not modify its input"
        );
        for row in 0..m + 2 {
            for col in 0..2 * n {
                let expected = if k == 256 && (1..m + 1).contains(&row) && col < n {
                    r[(row - 1) * n + col]
                } else {
                    marker
                };
                assert_eq!(
                    actual_tma[row * 2 * n + col].to_bits(),
                    expected.to_bits(),
                    "TMA down exact output/padding guard m={m} row={row} col={col}"
                );
            }
        }
        // Chunks16 and Chunks64 gate variants share this chunk-scheduled down
        // path; it must agree bit-for-bit with the expert-
        // scheduled down path used by Gather.
        assert_eq!(
            &r[..],
            &chunk_r[..],
            "Gather and chunk-profile down schedules must be bitwise identical"
        );
        assert_eq!(
            &r[..],
            &compact_r[..],
            "Gather and compact chunk down schedules must be bitwise identical"
        );
        assert_eq!(
            &r[..],
            &compact_minb4_r[..],
            "MINB4 compact down must preserve Gather and MINB3 bits"
        );
        compare_vecs_relative(&row_r, &ref_res);
        for output in outputs {
            let actual = output.to_page_locked_vec(s).unwrap();
            s.sync().unwrap();
            assert!(actual[..n].iter().all(|&value| value == marker));
            assert!(actual[(m + 1) * n..].iter().all(|&value| value == marker));
        }
    }

    /// Marlin down vs the CPU bf16-dequant reference at TP4-local K sizes.
    #[test]
    fn matmul_experts_int4_decode_marlin_down() {
        for k in [256, 512] {
            check_matmul_experts_int4_decode_marlin_down(k, 64);
        }
    }

    /// Shuffle-free decode route: the gather gate_up+SiLU GEMV reads the
    /// unshuffled per-token state (`state[row / top_k]`, expert from raw
    /// expert_selection) and the direct-source down GEMV sources state rows in
    /// routed order. End-to-end equivalence for the production bs1 path.
    #[test]
    fn matmul_experts_int4_decode_shuffle_free() {
        let k = 512; // hidden (gate_up contraction)
        let n = 256; // local intermediate (per-projection output)
        let down_n = 512; // hidden (down output)
        let top_k = 8;
        let max_bs = 1;
        let routed = top_k;
        let n_experts = 384;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let k_packed = k / 8;
        let k_scale = k / 32;
        let dk_packed = n / 8;
        let dk_scale = n / 32;

        let silu_launcher =
            ExpertsInt4MatmulDecodeDirectSiluLauncher::<bf16>::new_c4(n_experts, top_k);
        let add_launcher =
            ExpertsInt4MatmulDecodeDirectAddTopkLauncher::<bf16>::new(n_experts, top_k);
        let kernels =
            KernelCompiler::new(vec![&silu_launcher as &dyn KernelLauncher, &add_launcher])
                .compile()
                .unwrap()
                .load_onto_device(&ctx)
                .unwrap();

        let mut rng = rand::rng();
        let temp_hs = rand_vec_moderate(max_bs * k);
        let expert_selection: Vec<u32> = (0..routed)
            .map(|_| rng.random_range(0..n_experts as u32))
            .collect();
        let expert_scale: Vec<f32> = (0..routed).map(|_| rng.random_range(-2f32..2f32)).collect();
        let (gu_packed, gu_scale) = rand_int4_experts_moderate(n_experts, 2 * n, k_packed, k_scale);
        let (dn_packed, dn_scale) =
            rand_int4_experts_moderate(n_experts, down_n, dk_packed, dk_scale);
        let gu_packed_marlin = marlized(&gu_packed, n_experts, 2 * n, k);
        let dn_packed_marlin = marlized(&dn_packed, n_experts, down_n, n);
        let hidden_init = rand_vec_moderate(max_bs * down_n);

        let temp_hs_tens = TensorView::load(s, &temp_hs, [max_bs, k]).unwrap();
        let gate_tens = TensorView::<bf16>::calloc(s, [routed, n]).unwrap();
        let gu_packed_tens =
            TensorView::load(s, &gu_packed_marlin, [n_experts, 2 * n, k_packed]).unwrap();
        let gu_scale_tens = TensorView::load(s, &gu_scale, [n_experts, 2 * n, k_scale]).unwrap();
        let dn_packed_tens =
            TensorView::load(s, &dn_packed_marlin, [n_experts, down_n, dk_packed]).unwrap();
        let dn_scale_tens = TensorView::load(s, &dn_scale, [n_experts, down_n, dk_scale]).unwrap();
        let sel_tens = TensorView::load(s, &expert_selection, [routed]).unwrap();
        let escale_tens = TensorView::load(s, &expert_scale, [routed]).unwrap();
        let hidden_tens = TensorView::load(s, &hidden_init, [max_bs, down_n]).unwrap();
        s.sync().unwrap();

        unsafe {
            silu_launcher
                .launch(
                    &kernels,
                    s,
                    &gate_tens,
                    &temp_hs_tens,
                    &gu_packed_tens,
                    &gu_scale_tens,
                    &sel_tens,
                    routed,
                )
                .unwrap();
            add_launcher
                .launch(
                    &kernels,
                    s,
                    &hidden_tens,
                    &gate_tens,
                    &dn_packed_tens,
                    &dn_scale_tens,
                    &sel_tens,
                    &escale_tens,
                    max_bs,
                )
                .unwrap();
        }

        // Reference: gate_up+SiLU per routed row (gathered state), then the
        // weighted down sum into hidden_state.
        let mut gate_ref = vec![bf16::ZERO; routed * n];
        for r in 0..routed {
            let e = expert_selection[r] as usize;
            let p = &gu_packed[e * 2 * n * k_packed..(e + 1) * 2 * n * k_packed];
            let sc = &gu_scale[e * 2 * n * k_scale..(e + 1) * 2 * n * k_scale];
            let deq = dequant_expert_int4(p, sc, k, 2 * n, k_packed, k_scale);
            let src = (r / top_k) * k;
            let gu = ref_matmul(&temp_hs[src..src + k], &deq, k);
            for col in 0..n {
                let gate = gu[col].to_f32();
                let up = gu[n + col].to_f32();
                let act = bf16::from_f32(silu_one(gate)).to_f32();
                gate_ref[r * n + col] = bf16::from_f32(act * up);
            }
        }

        let mut ref_res = hidden_init.clone();
        for batch in 0..max_bs {
            for col in 0..down_n {
                let mut total = 0f32;
                for top in 0..top_k {
                    let r = batch * top_k + top;
                    let e = expert_selection[r] as usize;
                    let p = &dn_packed[e * down_n * dk_packed..(e + 1) * down_n * dk_packed];
                    let sc = &dn_scale[e * down_n * dk_scale..(e + 1) * down_n * dk_scale];
                    let deq = dequant_expert_int4(p, sc, n, down_n, dk_packed, dk_scale);
                    let dn = ref_matmul(&gate_ref[r * n..(r + 1) * n], &deq, n);
                    let v = dn[col].to_f32();
                    let scl = bf16::from_f32(expert_scale[r]).to_f32();
                    total += bf16::from_f32(v * scl).to_f32();
                }
                let off = batch * down_n + col;
                ref_res[off] = bf16::from_f32(hidden_init[off].to_f32() + total);
            }
        }

        let gate_got = gate_tens.to_page_locked_vec(s).unwrap();
        let hidden_got = hidden_tens.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();

        compare_vecs_relative(&gate_got, &gate_ref);
        compare_vecs_relative(&hidden_got, &ref_res);
    }

    /// Screen launch geometry with production dimensions and exact output checks.
    /// Eight disjoint weight replicas rotate through the graph to avoid keeping
    /// repeated-routing weights resident in L2 as a single-layer replay would.
    #[test]
    #[ignore = "Explicit single-GPU compact gate configuration timing"]
    fn marlin_compact_gate_configuration_timing() {
        let (experts, k, n, copies) = (384, 7168, 256, 8);
        let configs = [(256, 64, 2, 2, 8, false), (512, 64, 2, 2, 8, true)];
        let launchers = configs
            .iter()
            .map(|&(kc, cols, stages, minb, warps, tma_weights)| {
                let gate = ExpertsInt4MarlinGateSiluLauncher::<bf16>::with_config(
                    experts, kc, stages, minb, warps,
                )
                .with_col_tile(cols)
                .with_state_gather()
                .with_compact_chunk_schedule();
                if tma_weights {
                    gate.with_tma_weights()
                } else {
                    gate
                }
            })
            .collect::<Vec<_>>();
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let kernels =
            KernelCompiler::new(launchers.iter().map(|value| value as &dyn KernelLauncher))
                .compile()
                .unwrap()
                .load_onto_device(&ctx)
                .unwrap();
        let weights = TensorView::<u32>::calloc(s, [copies * experts, 2 * n, k / 8]).unwrap();
        let scales = TensorView::<bf16>::calloc(s, [copies * experts, 2 * n, k / 32]).unwrap();
        let mut seed = 0x6d2b79f5u32;
        let packed = (0..experts * 2 * n * (k / 8))
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            })
            .collect::<Vec<_>>();
        let scale = (0..experts * 2 * n * (k / 32))
            .map(|i| bf16::from_f32((i % 7 + 1) as f32 / 512.0))
            .collect::<Vec<_>>();
        weights
            .slice(..experts)
            .view::<u32, _>([packed.len()])
            .write(s, &packed)
            .unwrap();
        scales
            .slice(..experts)
            .view::<bf16, _>([scale.len()])
            .write(s, &scale)
            .unwrap();
        for copy in 1..copies {
            weights
                .slice(..experts)
                .copy_to(&weights.slice(copy * experts..(copy + 1) * experts), s)
                .unwrap();
            scales
                .slice(..experts)
                .copy_to(&scales.slice(copy * experts..(copy + 1) * experts), s)
                .unwrap();
        }
        s.sync().unwrap();
        drop(packed);
        drop(scale);
        let iterations = 30;
        for bs in [16, 32, 64] {
            let routed = bs * 8;
            let state = (0..bs * k)
                .map(|i| bf16::from_f32(((i * 97 % 251) as f32 - 125.0) / 128.0))
                .collect::<Vec<_>>();
            let state = TensorView::load(s, &state, [bs, k]).unwrap();
            for family in ["repeated", "spread", "skewed"] {
                let selected = (0..routed)
                    .map(|row| {
                        let (token, top) = (row / 8, row % 8);
                        let expert = match family {
                            "repeated" => top * 47 + 13,
                            "spread" => (token * 17 + top * 47) % experts,
                            _ if row % 13 == 0 => experts - 1,
                            _ if top < 4 => top * 47 + 13,
                            _ => (token * 17 + top * 41) % experts,
                        };
                        expert as u32
                    })
                    .collect::<Vec<_>>();
                let mut order = (0..routed).collect::<Vec<_>>();
                order.sort_by_key(|&row| selected[row]);
                let sources = order
                    .iter()
                    .map(|&row| (row / 8) as u32)
                    .collect::<Vec<_>>();
                let mut counts = vec![0u32; experts];
                for &expert in &selected {
                    counts[expert as usize] += 1;
                }
                let mut total = 0;
                let ends = counts
                    .iter()
                    .map(|&count| {
                        total += count;
                        total
                    })
                    .collect::<Vec<_>>();
                let tasks = compact_chunk_tasks(&counts);
                let sources = TensorView::load(s, &sources, [routed]).unwrap();
                let counts = TensorView::load(s, &counts, [experts]).unwrap();
                let ends = TensorView::load(s, &ends, [experts]).unwrap();
                let tasks = TensorView::load(s, &tasks, [routed]).unwrap();
                let output = TensorView::<bf16>::calloc(s, [routed, n]).unwrap();
                let launch = |index: usize, copy: usize| unsafe {
                    launchers[index]
                        .launch_gather_chunks(
                            &kernels,
                            s,
                            &output,
                            &state,
                            &weights.slice(copy * experts..(copy + 1) * experts),
                            &scales.slice(copy * experts..(copy + 1) * experts),
                            &counts,
                            &ends,
                            &sources,
                            &tasks,
                        )
                        .unwrap();
                };
                let mut reference = Vec::new();
                let mut graphs = Vec::new();
                for index in 0..launchers.len() {
                    launch(index, 0);
                    let actual = output.to_page_locked_vec(s).unwrap();
                    s.sync().unwrap();
                    if index == 0 {
                        reference = actual.to_vec();
                    }
                    assert_eq!(
                        &actual[..],
                        &reference[..],
                        "config={index} bs={bs} family={family}"
                    );
                    s.begin_capture().unwrap();
                    for copy in 0..copies {
                        launch(index, copy);
                    }
                    graphs.push(s.end_capture().unwrap().instantiate().unwrap());
                }
                for run in 0..3 {
                    for offset in 0..graphs.len() {
                        let index = (offset + run * 3) % graphs.len();
                        for _ in 0..3 {
                            graphs[index].launch(s).unwrap();
                        }
                        s.sync().unwrap();
                        let start = ctx.device().new_event_with_timing().unwrap();
                        let end = ctx.device().new_event_with_timing().unwrap();
                        s.record_event(&start).unwrap();
                        for _ in 0..iterations {
                            graphs[index].launch(s).unwrap();
                        }
                        s.record_event(&end).unwrap();
                        s.sync().unwrap();
                        let us = end.time_since(&start).unwrap().as_secs_f64() * 1e6
                            / (iterations * copies) as f64;
                        let actual = output.to_page_locked_vec(s).unwrap();
                        s.sync().unwrap();
                        assert_eq!(&actual[..], &reference[..]);
                        let (kc, cols, stages, minb, warps, tma_weights) = configs[index];
                        println!(
                            "compact_gate_timing {{\"bs\":{bs},\"family\":\"{family}\",\"config\":{index},\"kc\":{kc},\"cols\":{cols},\"stages\":{stages},\"minb\":{minb},\"warps\":{warps},\"tma_weights\":{tma_weights},\"run\":{run},\"us\":{us:.6},\"bitwise_equal\":true,\"weight_replicas\":{copies}}}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Explicit single-GPU compact down configuration timing"]
    fn marlin_compact_down_configuration_timing() {
        let (experts, k, n, copies) = (384, 256, 7168, 8);
        let configs = [(256, 4, false), (256, 4, true)];
        let launchers = configs
            .iter()
            .map(|&(ntile, minb, tma_weights)| {
                let down =
                    ExpertsInt4MarlinDownLauncher::<bf16>::with_config(experts, k, ntile, minb, 1)
                        .with_compact_chunk_schedule();
                if tma_weights {
                    down.with_tma_weights()
                } else {
                    down
                }
            })
            .collect::<Vec<_>>();
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let kernels =
            KernelCompiler::new(launchers.iter().map(|value| value as &dyn KernelLauncher))
                .compile()
                .unwrap()
                .load_onto_device(&ctx)
                .unwrap();
        let weights = TensorView::<u32>::calloc(s, [copies * experts, n, k / 8]).unwrap();
        let scales = TensorView::<bf16>::calloc(s, [copies * experts, n, k / 32]).unwrap();
        let mut seed = 0x6d2b79f5u32;
        let packed = (0..experts * n * (k / 8))
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            })
            .collect::<Vec<_>>();
        let scale = (0..experts * n * (k / 32))
            .map(|i| bf16::from_f32((i % 7 + 1) as f32 / 512.0))
            .collect::<Vec<_>>();
        weights
            .slice(..experts)
            .view::<u32, _>([packed.len()])
            .write(s, &packed)
            .unwrap();
        scales
            .slice(..experts)
            .view::<bf16, _>([scale.len()])
            .write(s, &scale)
            .unwrap();
        for copy in 1..copies {
            weights
                .slice(..experts)
                .copy_to(&weights.slice(copy * experts..(copy + 1) * experts), s)
                .unwrap();
            scales
                .slice(..experts)
                .copy_to(&scales.slice(copy * experts..(copy + 1) * experts), s)
                .unwrap();
        }
        s.sync().unwrap();
        drop(packed);
        drop(scale);
        let iterations = 30;
        for bs in [16, 32, 64] {
            let routed = bs * 8;
            let state = (0..routed * k)
                .map(|i| bf16::from_f32(((i * 97 % 251) as f32 - 125.0) / 128.0))
                .collect::<Vec<_>>();
            let state = TensorView::load(s, &state, [routed, k]).unwrap();
            for family in ["repeated", "spread", "skewed"] {
                let selected = (0..routed)
                    .map(|row| {
                        let (token, top) = (row / 8, row % 8);
                        let expert = match family {
                            "repeated" => top * 47 + 13,
                            "spread" => (token * 17 + top * 47) % experts,
                            _ if row % 13 == 0 => experts - 1,
                            _ if top < 4 => top * 47 + 13,
                            _ => (token * 17 + top * 41) % experts,
                        };
                        expert as u32
                    })
                    .collect::<Vec<_>>();
                let mut counts = vec![0u32; experts];
                for &expert in &selected {
                    counts[expert as usize] += 1;
                }
                let mut total = 0;
                let ends = counts
                    .iter()
                    .map(|&count| {
                        total += count;
                        total
                    })
                    .collect::<Vec<_>>();
                let tasks = compact_chunk_tasks(&counts);
                let counts = TensorView::load(s, &counts, [experts]).unwrap();
                let ends = TensorView::load(s, &ends, [experts]).unwrap();
                let tasks = TensorView::load(s, &tasks, [routed]).unwrap();
                let output = TensorView::<bf16>::calloc(s, [routed, n]).unwrap();
                let launch = |index: usize, copy: usize| unsafe {
                    launchers[index]
                        .launch_chunks(
                            &kernels,
                            s,
                            &output,
                            &state,
                            &weights.slice(copy * experts..(copy + 1) * experts),
                            &scales.slice(copy * experts..(copy + 1) * experts),
                            &counts,
                            &ends,
                            &tasks,
                        )
                        .unwrap();
                };
                let mut reference = Vec::new();
                let mut graphs = Vec::new();
                for index in 0..launchers.len() {
                    launch(index, 0);
                    let actual = output.to_page_locked_vec(s).unwrap();
                    s.sync().unwrap();
                    if index == 0 {
                        reference = actual.to_vec();
                    }
                    assert_eq!(
                        &actual[..],
                        &reference[..],
                        "config={index} bs={bs} family={family}"
                    );
                    s.begin_capture().unwrap();
                    for copy in 0..copies {
                        launch(index, copy);
                    }
                    graphs.push(s.end_capture().unwrap().instantiate().unwrap());
                }
                for run in 0..3 {
                    for offset in 0..graphs.len() {
                        let index = (offset + run * 3) % graphs.len();
                        for _ in 0..3 {
                            graphs[index].launch(s).unwrap();
                        }
                        s.sync().unwrap();
                        let start = ctx.device().new_event_with_timing().unwrap();
                        let end = ctx.device().new_event_with_timing().unwrap();
                        s.record_event(&start).unwrap();
                        for _ in 0..iterations {
                            graphs[index].launch(s).unwrap();
                        }
                        s.record_event(&end).unwrap();
                        s.sync().unwrap();
                        let us = end.time_since(&start).unwrap().as_secs_f64() * 1e6
                            / (iterations * copies) as f64;
                        let actual = output.to_page_locked_vec(s).unwrap();
                        s.sync().unwrap();
                        assert_eq!(&actual[..], &reference[..]);
                        let (ntile, minb, tma_weights) = configs[index];
                        println!(
                            "compact_down_timing {{\"bs\":{bs},\"family\":\"{family}\",\"config\":{index},\"ntile\":{ntile},\"minb\":{minb},\"tma_weights\":{tma_weights},\"run\":{run},\"us\":{us:.6},\"bitwise_equal\":true,\"weight_replicas\":{copies}}}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_experts_int4_decode_direct_silu_c4_correctness() {
        let k = 7168; // Kimi production hidden size.
        let n = 67; // Exercise the partial final four-column CTA.
        let top_k = 8;
        let routed = top_k;
        let n_experts = 7;
        let k_packed = k / 8;
        let k_scale = k / 32;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let c4 = ExpertsInt4MatmulDecodeDirectSiluLauncher::<bf16>::new_c4(n_experts, top_k);
        let kernels = KernelCompiler::new(vec![&c4 as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

        let state = rand_vec_moderate(k);
        let (packed, scale) = rand_int4_experts_scaled(n_experts, 2 * n, k_packed, k_scale, 0.25);
        let marlin = marlized(&packed, n_experts, 2 * n, k);
        let mut rng = rand::rng();
        let selection = (0..routed)
            .map(|_| rng.random_range(0..n_experts as u32))
            .collect::<Vec<_>>();

        let state_tens = TensorView::load(s, &state, [1, k]).unwrap();
        let packed_tens = TensorView::load(s, &marlin, [n_experts, 2 * n, k_packed]).unwrap();
        let scale_tens = TensorView::load(s, &scale, [n_experts, 2 * n, k_scale]).unwrap();
        let selection_tens = TensorView::load(s, &selection, [routed]).unwrap();
        let c4_out = TensorView::<bf16>::calloc(s, [routed, n]).unwrap();
        s.sync().unwrap();

        unsafe {
            c4.launch(
                &kernels,
                s,
                &c4_out,
                &state_tens,
                &packed_tens,
                &scale_tens,
                &selection_tens,
                routed,
            )
            .unwrap();
        }

        let mut reference = vec![bf16::ZERO; routed * n];
        for row in 0..routed {
            let expert = selection[row] as usize;
            let packed_off = expert * 2 * n * k_packed;
            let scale_off = expert * 2 * n * k_scale;
            let dequant = dequant_expert_int4(
                &packed[packed_off..packed_off + 2 * n * k_packed],
                &scale[scale_off..scale_off + 2 * n * k_scale],
                k,
                2 * n,
                k_packed,
                k_scale,
            );
            let gate_up = ref_matmul(&state, &dequant, k);
            for col in 0..n {
                let gate = gate_up[col].to_f32();
                let up = gate_up[n + col].to_f32();
                let act = bf16::from_f32(silu_one(gate)).to_f32();
                reference[row * n + col] = bf16::from_f32(act * up);
            }
        }

        let c4_out = c4_out.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        compare_vecs_relative(&c4_out, &reference);
    }
}
