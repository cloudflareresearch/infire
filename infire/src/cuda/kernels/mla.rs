//! Kimi-K2 MLA Phase B kernel launchers: latent KV scatter + absorbed
//! attention, plus the small grouped per-head matmul used to absorb the
//! `kv_b_proj` up-projections onto the new tokens.

use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMapSwizzle, gpu};
use half::bf16;
use infire_model_bundle::DType;

use crate::Result;
use crate::TOKENS_PER_PAGE;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

/// Fused MLA latent front-end: q_latent RMSNorm + kv_c RMSNorm + k_pe RoPE +
/// paged-cache scatter in one launch (one CTA per batch row). Replaces the
/// four separate launches on the decode critical path.
#[derive(Clone)]
pub struct MlaQkvNormScatterKernelLauncher<C> {
    kernel_name: String,
    eps: f32,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> MlaQkvNormScatterKernelLauncher<C> {
    pub fn new(q_lora: usize, kv_lora: usize, rope: usize, max_pos: usize, eps: f32) -> Self {
        let kernel_name =
            format!("mla_qkv_norm_scatter<{q_lora},{kv_lora},{rope},{max_pos},false>");
        Self {
            kernel_name,
            eps,
            _d: PhantomData,
        }
    }

    pub fn with_fp8_cache(mut self) -> Self {
        assert_eq!(C::DTYPE, DType::Bfloat16);
        self.kernel_name = self.kernel_name.replace(",false>", ",true>");
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        qkv_latent: &TensorView<C>,
        q_weight: &TensorView<C>,
        kv_weight: &TensorView<C>,
        inv_freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        key_cache: &TensorView<u8>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        batch_sz: usize,
    ) -> Result<()> {
        let qkv_stride = qkv_latent.stride()[0];
        let total_cache_layers = cache_layer.total_cache_layers;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                qkv_latent,
                &qkv_stride,
                q_weight,
                kv_weight,
                &self.eps,
                inv_freq,
                params,
                key_cache,
                &total_cache_layers,
                alloc_map,
                &cache_layer.cache_layer
            )
        )
        .grid_x(batch_sz)
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for MlaQkvNormScatterKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

pub struct MlaFp8PrepareKernelLauncher {
    kernel_name: String,
    num_heads: usize,
}

impl MlaFp8PrepareKernelLauncher {
    pub fn new(num_heads: usize) -> Self {
        Self {
            kernel_name: "mla_fp8_prepare<576>".to_string(),
            num_heads,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        query_fp8: &TensorView<u8>,
        query: &TensorView<bf16>,
        n: usize,
    ) -> Result<()> {
        let elements = n * self.num_heads * 576;
        gpu!(
            kernels,
            &self.kernel_name,
            args:(query_fp8, query, &self.num_heads, &n)
        )
        .grid_x(elements.div_ceil(256))
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

impl KernelLauncher for MlaFp8PrepareKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[derive(Clone)]
pub struct MlaQueryRopeKernelLauncher<C> {
    kernel_name: String,
    heads: usize,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> MlaQueryRopeKernelLauncher<C> {
    pub fn new(qk_nope: usize, kv_lora: usize, rope: usize, heads: usize) -> Self {
        Self {
            kernel_name: format!("mla_query_rope<{qk_nope},{kv_lora},{rope}>"),
            heads,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        out_token_stride: usize,
        out_head_stride: usize,
        query: &TensorView<C>,
        query_token_stride: usize,
        query_head_stride: usize,
        inv_freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        n: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                out,
                &out_token_stride,
                &out_head_stride,
                query,
                &query_token_stride,
                &query_head_stride,
                inv_freq,
                params,
                &n
            )
        )
        .grid_x(n.div_ceil(8))
        .grid_y(self.heads)
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for MlaQueryRopeKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Apply query RoPE and emit saturated E4M3 prompt queries in batch row order.
/// The decoded prefix retains its BF16 query/absorbed rotary tail; prompt rows
/// need neither a separate Q-pack pass nor a BF16 rotary writeback.
pub struct MlaPrefillFp8QueryRopeKernelLauncher<C> {
    kernel_name: String,
    heads: usize,
    qk_nope: usize,
    kv_lora: usize,
    rope: usize,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> MlaPrefillFp8QueryRopeKernelLauncher<C> {
    /// # Panics
    ///
    /// Panics unless `C` is BF16 and the nonrotary/rotary widths are even,
    /// as required by the kernel's paired BF16 loads.
    #[track_caller]
    pub fn new(qk_nope: usize, kv_lora: usize, rope: usize, heads: usize) -> Self {
        assert_eq!(C::DTYPE, DType::Bfloat16);
        assert!(rope.is_multiple_of(2) && qk_nope.is_multiple_of(2));
        Self {
            kernel_name: format!("mla_prefill_fp8_query_rope<{qk_nope},{kv_lora},{rope}>"),
            heads,
            qk_nope,
            kv_lora,
            rope,
            _d: PhantomData,
        }
    }

    /// # Safety
    ///
    /// All views must be live, nonoverlapping allocations on `stream`'s device.
    /// Query/absorbed rows must be BF16-pair aligned, with unit column strides.
    /// `params[..n]` supplies each row's position. Prompt rows `[absorbed_rows,n)`
    /// are written to `query_fp8` without reordering; keep inputs alive through
    /// asynchronous completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        out: &TensorView<C>,
        query: &TensorView<C>,
        query_fp8: &TensorView<u8>,
        inv_freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        n: usize,
        absorbed_rows: usize,
    ) -> Result<()> {
        if query.shape().dim() != 2
            || out.shape().dim() != 2
            || query_fp8.shape().dim() != 2
            || params.shape().dim() != 1
            || inv_freq.shape().dim() != 1
        {
            return Err(crate::InfireError::InvalidExecutionConfig(
                "FP8 query RoPE requires matrix outputs/query and vector parameters/frequencies"
                    .into(),
            ));
        }
        let Some((query_width, out_width)) = self
            .qk_nope
            .checked_add(self.rope)
            .and_then(|width| self.heads.checked_mul(width))
            .zip(
                self.kv_lora
                    .checked_add(self.rope)
                    .and_then(|width| self.heads.checked_mul(width)),
            )
        else {
            return Err(crate::InfireError::InvalidExecutionConfig(
                "FP8 query RoPE head widths overflow usize".into(),
            ));
        };
        if absorbed_rows >= n
            || n > query.shape()[0]
            || n > params.shape()[0]
            || query.shape()[1] != query_width
            || out.shape()[1] != out_width
            || absorbed_rows > out.shape()[0]
            || n - absorbed_rows > query_fp8.shape()[0]
            || query_fp8.shape()[1] != query.shape()[1]
            || inv_freq.shape()[0] != self.rope / 2
            || query.stride()[1] != 1
            || out.stride()[1] != 1
            || query_fp8.stride()[1] != 1
            || query.stride()[0] < query_width
            || out.stride()[0] < out_width
            || query_fp8.stride()[0] < query_width
            || params.stride()[0] != 1
            || inv_freq.stride()[0] != 1
            || !query.stride()[0].is_multiple_of(2)
            || !out.stride()[0].is_multiple_of(2)
        {
            return Err(crate::InfireError::InvalidExecutionConfig(format!(
                "invalid FP8 query RoPE geometry: n={n}, absorbed={absorbed_rows}, query={:?}/{:?}, out={:?}/{:?}, fp8={:?}/{:?}, params={:?}, frequencies={:?}",
                query.shape(),
                query.stride(),
                out.shape(),
                out.stride(),
                query_fp8.shape(),
                query_fp8.stride(),
                params.shape(),
                inv_freq.shape()
            )));
        }
        let out_stride = out.stride()[0];
        let query_stride = query.stride()[0];
        let fp8_stride = query_fp8.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(out, query, query_fp8, inv_freq, params, &out_stride,
                &query_stride, &fp8_stride, &n, &absorbed_rows)
        )
        .grid_x(n.div_ceil(8))
        .grid_y(self.heads)
        .block_x(256)
        .call_in(stream)?;
        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for MlaPrefillFp8QueryRopeKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Split-K cap for the fixed and rectangular-adaptive WGMMA decode modes. Its
/// CTAs are heavy (384 threads, 231168 bytes smem = 1/SM) but each streams the latent
/// at full TMA rate, so the grid should fan out toward the SM count even for a
/// single decode row. The per-CTA work range derives from the row's RUNTIME
/// position (read from `params` on device), so a baked grid of `splits` CTAs
/// serves every context length: extra CTAs are empty and exit after writing
/// their neutral partial. Measured on H200: 64 wins decisively at long context;
/// the empty-split cost at short context is a few us per layer (fixed).
pub fn mla_wgmma_max_splits() -> usize {
    64
}

/// Physical split count for the separately-scratched dominant prefix used by
/// multi-row mode 1 and the dedicated single-row profile.
pub fn mla_wgmma_dominant_splits() -> usize {
    128
}

/// Split-K factor for the WGMMA decode kernel over `n` rows: fill the ~132 SM
/// array, clamped to the WGMMA partial-scratch cap. Must be a function of `n`
/// only: decode forwards are CUDA-graph captured keyed on the batch shape, so
/// the split factor is baked into the graph.
pub fn mla_decode_wgmma_splits(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    (132 / n).clamp(1, mla_wgmma_max_splits())
}

#[cfg(test)]
mod wgmma_splits_test {
    #[test]
    fn split_counts() {
        assert_eq!(super::mla_decode_wgmma_splits(0), 1);
        assert_eq!(super::mla_decode_wgmma_splits(1), 64);
        assert_eq!(super::mla_decode_wgmma_splits(2), 64);
        assert_eq!(super::mla_decode_wgmma_splits(3), 44);
        assert_eq!(super::mla_decode_wgmma_splits(4), 33);
        assert_eq!(super::mla_decode_wgmma_splits(8), 16);
        assert_eq!(super::mla_decode_wgmma_splits(33), 4);
        assert_eq!(super::mla_decode_wgmma_splits(64), 2);
        assert_eq!(super::mla_decode_wgmma_splits(65), 2);
        assert_eq!(super::mla_decode_wgmma_splits(66), 2);
        assert_eq!(super::mla_decode_wgmma_splits(67), 1);
        assert_eq!(super::mla_decode_wgmma_splits(132), 1);
        assert_eq!(super::mla_decode_wgmma_splits(133), 1);
        assert_eq!(super::mla_decode_wgmma_splits(1024), 1);
    }
}

/// Merge pass combining the split-K partials into the final latent output
/// (`flash_attention_mla_reduce`).
#[derive(Clone)]
pub struct FlashAttentionMlaReduceKernelLauncher<C> {
    kernel_name: String,
    num_heads: usize,
    col_splits: usize,
    head_dim_rsqrt: f32,
    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> FlashAttentionMlaReduceKernelLauncher<C> {
    pub fn new(kv_lora: usize, num_heads: usize, scale: f32) -> Self {
        Self::with_config(
            kv_lora,
            num_heads,
            scale,
            FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS,
        )
    }

    pub fn with_config(kv_lora: usize, num_heads: usize, scale: f32, col_splits: usize) -> Self {
        assert!(matches!(col_splits, 1 | 2 | 4 | 8 | 16));
        assert_eq!(kv_lora % (col_splits * 32), 0);
        let kernel_name = format!("flash_attention_mla_reduce<{kv_lora},{num_heads},{col_splits}>");
        Self {
            kernel_name,
            num_heads,
            col_splits,
            head_dim_rsqrt: scale,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        n: usize,
        splits: usize,
    ) -> Result<()> {
        let attn_out_stride = attn_out.stride()[0];

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                attn_out,
                &attn_out_stride,
                partial_o,
                partial_m,
                partial_l,
                &splits,
                &self.head_dim_rsqrt
            )
        )
        .grid_x(self.num_heads)
        .grid_y(n)
        .grid_z(self.col_splits)
        .block_x(FLASH_ATTENTION_MLA_REDUCE_WARPS * 32)
        .call_in(stream)?;

        Ok(())
    }
}

const FLASH_ATTENTION_MLA_REDUCE_WARPS: usize = 8;
const FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS: usize = 4;

impl<C: 'static + Sync + Send> KernelLauncher for FlashAttentionMlaReduceKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// WGMMA2 absorbed MLA decode launcher: cross-warpgroup role split
/// (QK/softmax/PV-half-0 on wg0, PV-half-1 via smem-exchanged P on wg1).
#[derive(Clone)]
pub struct FlashAttentionMlaWgmma2KernelLauncher<C> {
    kernel_name: String,
    num_heads: usize,
    max_pos: usize,
    head_dim_rsqrt: f32,
    fp8_cache: bool,
    _d: PhantomData<C>,
}

const MLA_WGMMA2_SMEM: usize = (64 * 576 + 4 * 32 * 576 + 2 * 64 * 32) * size_of::<bf16>()
    + (64 + 2 * 64) * size_of::<f32>()
    + 1024;

impl<C: GpuDTypeSupport> FlashAttentionMlaWgmma2KernelLauncher<C> {
    /// The kernel is specialized to the Kimi MLA latent (kv_lora 512 + rope
    /// 64) and a 64-row M tile, so it requires `num_heads <= 64`.
    pub fn supported(kv_lora: usize, rope: usize, num_heads: usize) -> bool {
        kv_lora == 512 && rope == 64 && num_heads <= 64 && TOKENS_PER_PAGE == 64
    }

    pub fn new(kv_lora: usize, rope: usize, num_heads: usize, max_pos: usize, scale: f32) -> Self {
        assert!(
            Self::supported(kv_lora, rope, num_heads),
            "flash_attention_mla_wgmma2 requires kv_lora=512, rope=64, num_heads<=64, TOKENS_PER_PAGE=64"
        );
        Self {
            kernel_name: "flash_attention_mla_wgmma2<false, false>".to_string(),
            num_heads,
            max_pos,
            head_dim_rsqrt: scale,
            fp8_cache: false,
            _d: PhantomData,
        }
    }

    pub fn with_fp8_cache(mut self) -> Self {
        assert_eq!(C::DTYPE, DType::Bfloat16);
        self.kernel_name = "flash_attention_mla_wgmma2<true, true>".to_string();
        self.fp8_cache = true;
        self
    }

    pub fn fp8_cache(&self) -> bool {
        self.fp8_cache
    }

    /// Launch with the fixed production split behavior.
    ///
    /// # Safety
    ///
    /// The view, allocation, bounds, and asynchronous-lifetime requirements
    /// of [`Self::launch_adaptive`] apply with a zero adaptive budget.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: &TensorView<C>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
        splits: usize,
    ) -> Result<()> {
        unsafe {
            self.launch_adaptive(
                kernels,
                stream,
                attn_out,
                query,
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                params,
                alloc_map,
                cache_layer,
                n,
                splits,
                0,
            )
        }
    }

    /// Launch the fixed 128-split dominant-prefix grid. Callers provide the
    /// separate four-row dominant scratch used by multi-row mode 1 and the
    /// single-row profile.
    ///
    /// # Safety
    ///
    /// The view, allocation, bounds, and asynchronous-lifetime requirements
    /// of [`Self::launch_adaptive`] apply; scratch must cover 128 splits for
    /// each of the `n` rows and its heads.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_dominant(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: &TensorView<C>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
    ) -> Result<()> {
        assert!(
            (1..=crate::cuda::MLA_DOMINANT_ROWS_CAP).contains(&n),
            "dominant launch requires 1..={} rows",
            crate::cuda::MLA_DOMINANT_ROWS_CAP
        );
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                attn_out,
                Some(query),
                None,
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                params,
                alloc_map,
                cache_layer,
                n,
                mla_wgmma_dominant_splits(),
                0,
            )
        }
    }

    /// Launch with a runtime proportional per-row CTA budget. A zero budget is
    /// exactly the fixed behavior; nonzero budgets leave the physical partial
    /// layout at `splits` while allowing each row to activate fewer CTAs.
    ///
    /// # Safety
    ///
    /// The BF16 query and paged cache must contain valid data for all `n`
    /// rows and their `params`/`alloc_map` references. `partial_o/m/l` must
    /// cover `n * splits` partials per head, and `attn_out` must cover the
    /// output rows without aliasing inputs. All views must belong to `stream`'s
    /// device and outlive its asynchronous launches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_adaptive(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: &TensorView<C>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
        splits: usize,
        adaptive_budget: u32,
    ) -> Result<()> {
        assert!(
            (1..=mla_wgmma_max_splits()).contains(&splits),
            "fixed and rectangular-adaptive splits must be between 1 and {}",
            mla_wgmma_max_splits()
        );
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                attn_out,
                Some(query),
                None,
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                params,
                alloc_map,
                cache_layer,
                n,
                splits,
                adaptive_budget,
            )
        }
    }

    /// Launch the FP8-cache WGMMA decode kernel with an E4M3 query.
    ///
    /// # Safety
    ///
    /// This launcher must have been configured with `with_fp8_cache`. `query`
    /// and `key_cache` must contain valid packed E4M3 rows for every attended
    /// position in `params`/`alloc_map`; `partial_o/m/l` must cover `n * splits`
    /// partials per head, and `attn_out` must cover the output rows without
    /// aliasing inputs. All views must be on `stream`'s device and remain live
    /// until its asynchronous launches finish.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_fp8(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: &TensorView<u8>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
        splits: usize,
        adaptive_budget: u32,
    ) -> Result<()> {
        assert!(self.fp8_cache);
        unsafe {
            self.launch_impl(
                kernels,
                stream,
                attn_out,
                None,
                Some(query),
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                params,
                alloc_map,
                cache_layer,
                n,
                splits,
                adaptive_budget,
            )
        }
    }

    /// Choose BF16 or FP8-cache decode and the requested split schedule.
    ///
    /// # Safety
    ///
    /// For an FP8 cache, `fp8_query` must contain E4M3 queries for `n` rows;
    /// otherwise `query` must contain BF16 queries. The paged `key_cache`,
    /// `params`, and `alloc_map` must describe valid attended histories. The
    /// partial buffers must cover `n * splits` entries per head, and `attn_out`
    /// must cover the output rows without aliasing inputs. Every view must
    /// belong to `stream`'s device and outlive its asynchronous launches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_selected(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: &TensorView<C>,
        fp8_query: Option<&TensorView<u8>>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
        splits: usize,
        adaptive_budget: u32,
    ) -> Result<()> {
        if splits == mla_wgmma_dominant_splits() {
            assert!(
                (1..=crate::cuda::MLA_DOMINANT_ROWS_CAP).contains(&n),
                "dominant launch requires 1..={} rows",
                crate::cuda::MLA_DOMINANT_ROWS_CAP
            );
            return if self.fp8_cache {
                unsafe {
                    self.launch_impl(
                        kernels,
                        stream,
                        attn_out,
                        None,
                        Some(fp8_query.expect("FP8 MLA requires a quantized query")),
                        key_cache,
                        partial_o,
                        partial_m,
                        partial_l,
                        params,
                        alloc_map,
                        cache_layer,
                        n,
                        splits,
                        adaptive_budget,
                    )
                }
            } else {
                unsafe {
                    self.launch_impl(
                        kernels,
                        stream,
                        attn_out,
                        Some(query),
                        None,
                        key_cache,
                        partial_o,
                        partial_m,
                        partial_l,
                        params,
                        alloc_map,
                        cache_layer,
                        n,
                        splits,
                        adaptive_budget,
                    )
                }
            };
        }
        if self.fp8_cache {
            unsafe {
                self.launch_fp8(
                    kernels,
                    stream,
                    attn_out,
                    fp8_query.expect("FP8 MLA requires a quantized query"),
                    key_cache,
                    partial_o,
                    partial_m,
                    partial_l,
                    params,
                    alloc_map,
                    cache_layer,
                    n,
                    splits,
                    adaptive_budget,
                )
            }
        } else {
            unsafe {
                self.launch_adaptive(
                    kernels,
                    stream,
                    attn_out,
                    query,
                    key_cache,
                    partial_o,
                    partial_m,
                    partial_l,
                    params,
                    alloc_map,
                    cache_layer,
                    n,
                    splits,
                    adaptive_budget,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_impl(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn_out: &TensorView<C>,
        query: Option<&TensorView<C>>,
        fp8_query: Option<&TensorView<u8>>,
        key_cache: &TensorView<u8>,
        partial_o: &TensorView<f32>,
        partial_m: &TensorView<f32>,
        partial_l: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        n: usize,
        splits: usize,
        adaptive_budget: u32,
    ) -> Result<()> {
        const QK: usize = 576;
        let attn_out_stride = attn_out.stride()[0];
        let total_cache_layers = cache_layer.total_cache_layers;
        let cache_layer_idx = cache_layer.cache_layer;
        let num_heads = self.num_heads;
        let alloc_map_pages = self.max_pos.div_ceil(TOKENS_PER_PAGE);

        // Trim the Q tile's TMA box height: only `num_heads` of the 64 M-rows
        // are ever consumed, so the default 64-row box wastes 4x smem-fill
        // bandwidth on padding rows (the fill is ~40% of the kernel at bs=32).
        let q_box_rows = if num_heads <= 16 { 16usize } else { 64 };
        let kernel_name = &self.kernel_name;
        macro_rules! launch {
            ($query_map:expr, $key_map:expr) => {
                gpu!(
                    kernels,
                    kernel_name,
                    args:(
                        $query_map,
                        $key_map,
                        attn_out,
                        &attn_out_stride,
                        partial_o,
                        partial_m,
                        partial_l,
                        &total_cache_layers,
                        &cache_layer_idx,
                        &self.head_dim_rsqrt,
                        params,
                        alloc_map,
                        &num_heads,
                        &alloc_map_pages,
                        &q_box_rows,
                        &adaptive_budget,
                        &n
                    )
                )
                .grid_x(splits)
                .grid_y(n)
                .block_x(384)
                .smem(MLA_WGMMA2_SMEM)
                .call_in(stream)?
            };
        }
        let shape = [
            cache_layer.page_cnt,
            total_cache_layers,
            TOKENS_PER_PAGE,
            QK,
        ];
        if self.fp8_cache {
            let key_map =
                key_cache.tile_reshape(TensorMapSwizzle::Swizzle64B, &shape, &[1, 1, 64, 64])?;
            let query = fp8_query.expect("FP8 MLA requires a quantized query");
            let query_map = query.tile_reshape(
                TensorMapSwizzle::Swizzle64B,
                &[n * num_heads, QK],
                &[q_box_rows, 64],
            )?;
            launch!(&query_map, &key_map);
        } else {
            let query = query.expect("BF16 MLA requires a BF16 query");
            let query_map = query.tile_reshape(
                TensorMapSwizzle::Swizzle128B,
                &[n * num_heads, QK],
                &[q_box_rows, 64],
            )?;
            let key_map = key_cache
                .view::<C, _>([key_cache.shape()[0] / std::mem::size_of::<C>()])
                .tile_reshape(TensorMapSwizzle::Swizzle128B, &shape, &[1, 1, 32, 64])?;
            launch!(&query_map, &key_map);
        }

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for FlashAttentionMlaWgmma2KernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(MLA_WGMMA2_SMEM)
    }
}

#[cfg(test)]
mod test {
    use cuda_jit::test_utils::compare_vecs_relative;
    use half::bf16;

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::materialize_mla_kv::{
        GatherMlaLatentKernelLauncher, OverlayMlaCurrentLatentKernelLauncher,
    };
    use crate::cuda::kernels::test::rand_vec;
    use crate::cuda::kernels::{KernelCompiler, PrefillInstruction, PromptParams};

    /// Decode the raw NVIDIA finite E4M3 representation used by the MLA cache.
    /// E4M3 has a sign bit, exponent bias 7, three mantissa bits, and no
    /// infinities; the two all-ones encodings are NaNs.
    fn decode_raw_e4m3(raw: u8) -> f32 {
        if raw == 0x7f || raw == 0xff {
            return f32::NAN;
        }

        let sign = if raw & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = (raw >> 3) & 0x0f;
        let mantissa = f32::from(raw & 0x07);
        let magnitude = if exponent == 0 {
            mantissa * 2.0f32.powi(1 - 7 - 3)
        } else {
            (1.0 + mantissa / 8.0) * 2.0f32.powi(i32::from(exponent) - 7)
        };
        sign * magnitude
    }

    #[test]
    fn overlay_mla_current_latent_uses_slot_representative_base() {
        const Q_LORA: usize = 1;
        const KV_LORA: usize = 1;
        const ROPE: usize = 1;
        const ROW_W: usize = Q_LORA + KV_LORA + ROPE;

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let overlay = OverlayMlaCurrentLatentKernelLauncher::<bf16>::new(Q_LORA, KV_LORA, ROPE);
        let kernels = KernelCompiler::new(vec![&overlay as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let instructions = [
            PrefillInstruction {
                slot: 0,
                len: PrefillInstruction::encode_len(2),
                position: 2,
                batch_position: 0,
            },
            PrefillInstruction {
                slot: 0,
                len: PrefillInstruction::encode_len(2),
                position: 0,
                batch_position: 2,
            },
            PrefillInstruction {
                slot: 1,
                len: PrefillInstruction::encode_len(2),
                position: 0,
                batch_position: 4,
            },
        ];
        let qkv: Vec<bf16> = (0..6)
            .flat_map(|row| {
                [
                    bf16::ZERO,
                    bf16::from_f32(10.0 + row as f32),
                    bf16::from_f32(20.0 + row as f32),
                ]
            })
            .collect();
        let sentinel = bf16::from_f32(-1.0);
        let qkv = TensorView::load(stream, &qkv, [6, ROW_W]).unwrap();
        let params = TensorView::load(stream, &instructions, [instructions.len()]).unwrap();
        let kv = TensorView::load(stream, &[sentinel; 8], [8, KV_LORA]).unwrap();
        let pe = TensorView::load(stream, &[sentinel; 8], [8, ROPE]).unwrap();

        unsafe {
            overlay
                .launch(
                    &kernels,
                    stream,
                    &kv,
                    &pe,
                    &qkv,
                    &params,
                    instructions.len(),
                )
                .unwrap();
        }
        let kv = kv.to_page_locked_vec(stream).unwrap();
        let pe = pe.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();

        assert_eq!(
            kv.iter().map(|value| value.to_f32()).collect::<Vec<_>>(),
            [13.0, 12.0, 11.0, 10.0, 15.0, 14.0, -1.0, -1.0]
        );
        assert_eq!(
            pe.iter().map(|value| value.to_f32()).collect::<Vec<_>>(),
            [23.0, 22.0, 21.0, 20.0, 25.0, 24.0, -1.0, -1.0]
        );
    }
    /// The fused norm+rope+scatter launch must match the standalone norm and
    /// RoPE kernels, then write their normalized latent to the paged cache.
    #[test]
    fn mla_qkv_norm_scatter() {
        run_mla_qkv_norm_scatter();
    }

    fn run_mla_qkv_norm_scatter() {
        use crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher;
        use crate::cuda::kernels::rope::RopeInPlaceKernelLauncher;

        const Q_LORA: usize = 1536;
        const KV_LORA: usize = 512;
        const ROPE: usize = 64;
        const QK: usize = KV_LORA + ROPE;
        const ROW_W: usize = Q_LORA + QK;
        const MAX_POS: usize = 512;
        const PAGE_TOKENS: usize = crate::TOKENS_PER_PAGE;
        const EPS: f32 = 1e-6;

        let positions = [5usize, 100, 300, 4, 64];
        let cache_slots = [0u16, 0, 0, 1, 1];
        let n = positions.len();

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let fused =
            MlaQkvNormScatterKernelLauncher::<bf16>::new(Q_LORA, KV_LORA, ROPE, MAX_POS, EPS);
        let fused_fp8 =
            MlaQkvNormScatterKernelLauncher::<bf16>::new(Q_LORA, KV_LORA, ROPE, MAX_POS, EPS)
                .with_fp8_cache();
        let gather_bf16 = GatherMlaLatentKernelLauncher::<bf16>::new(KV_LORA, ROPE, MAX_POS);
        let gather_fp8 =
            GatherMlaLatentKernelLauncher::<bf16>::new(KV_LORA, ROPE, MAX_POS).with_fp8_cache();
        let rms_q = RMSNormKernelLauncher::<bf16>::new(Q_LORA, EPS);
        let rms_kv = RMSNormKernelLauncher::<bf16>::new(KV_LORA, EPS);
        let rope = RopeInPlaceKernelLauncher::<bf16>::new(ROPE);
        let kernels = KernelCompiler::new(vec![
            &fused as &dyn KernelLauncher,
            &fused_fp8,
            &gather_bf16,
            &gather_fp8,
            &rms_q,
            &rms_kv,
            &rope,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();

        let pages_per_slot = MAX_POS.div_ceil(PAGE_TOKENS);
        let total_cache_layers = 3usize;
        let cache_layer = 1usize;
        let page_cnt = pages_per_slot * 2;

        let qkv: Vec<bf16> = rand_vec(n * ROW_W)
            .into_iter()
            .map(|v| bf16::from_f32(v.to_f32() * 0.05))
            .collect();
        let w_q = rand_vec(Q_LORA);
        let w_kv = rand_vec(KV_LORA);
        let inv_freq: Vec<f32> = (0..ROPE / 2).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let alloc_map: Vec<u32> = (0..page_cnt as u32).rev().collect();
        let params: Vec<PromptParams> = positions
            .iter()
            .zip(cache_slots)
            .map(|(&p, cache_slot)| PromptParams {
                position: p as u32,
                cache_slot,
                ..Default::default()
            })
            .collect();

        let qkv_ref = TensorView::load(s, &qkv, [n, ROW_W]).unwrap();
        let qkv_new = TensorView::load(s, &qkv, [n, ROW_W]).unwrap();
        let qkv_fp8 = TensorView::load(s, &qkv, [n, ROW_W]).unwrap();
        let key_new =
            TensorView::<bf16>::calloc(s, [page_cnt * total_cache_layers * PAGE_TOKENS * QK])
                .unwrap();
        let key_new_raw = key_new.view::<u8, _>([key_new.shape()[0] * size_of::<bf16>()]);
        let fp8_row_bytes = QK;
        let key_fp8 = TensorView::<u8>::calloc(
            s,
            [page_cnt * total_cache_layers * PAGE_TOKENS * fp8_row_bytes],
        )
        .unwrap();
        let slot_lengths = [positions.iter().copied().max().unwrap() + 1, 65];
        let gather_len = slot_lengths.iter().sum();
        let num_pages = slot_lengths[0].div_ceil(PAGE_TOKENS);
        let gathered_bf16_kv = TensorView::<bf16>::calloc(s, [gather_len, KV_LORA]).unwrap();
        let gathered_bf16_pe = TensorView::<bf16>::calloc(s, [gather_len, ROPE]).unwrap();
        let gathered_kv = TensorView::<bf16>::calloc(s, [gather_len, KV_LORA]).unwrap();
        let gathered_pe = TensorView::<bf16>::calloc(s, [gather_len, ROPE]).unwrap();
        let prefill = [
            PrefillInstruction {
                slot: 0,
                len: PrefillInstruction::encode_len(slot_lengths[0]),
                position: 0,
                batch_position: 0,
            },
            PrefillInstruction {
                slot: 0,
                len: PrefillInstruction::encode_len(1),
                position: 0,
                batch_position: 0,
            },
            PrefillInstruction {
                slot: 1,
                len: PrefillInstruction::encode_len(slot_lengths[1]),
                position: 0,
                batch_position: 0,
            },
        ];
        let prefill_t = TensorView::load(s, &prefill, [prefill.len()]).unwrap();
        let w_q_t = TensorView::load(s, &w_q, [Q_LORA]).unwrap();
        let w_kv_t = TensorView::load(s, &w_kv, [KV_LORA]).unwrap();
        let freq_t = TensorView::load(s, &inv_freq, [inv_freq.len()]).unwrap();
        let alloc_t = TensorView::load(s, &alloc_map, [alloc_map.len()]).unwrap();
        let params_t = TensorView::load(s, &params, [n]).unwrap();
        s.sync().unwrap();

        let cfg = CacheLayerConfig {
            cache_layer,
            total_cache_layers,
            page_cnt,
            enable_native_prefill: true,
        };

        // Reference: the unfused launch sequence over strided sub-views.
        unsafe {
            let (q_lat, kv_rest) = qkv_ref.split_at_col(Q_LORA);
            let (kv_c, k_pe) = kv_rest.split_at_col(KV_LORA);
            rms_q
                .launch(&kernels, s, &q_lat, &q_lat, &w_q_t, n)
                .unwrap();
            rms_kv
                .launch(&kernels, s, &kv_c, &kv_c, &w_kv_t, n)
                .unwrap();
            let k_pe3 = k_pe.view::<bf16, _>([n, 1, ROPE]);
            rope.launch(&kernels, s, &k_pe3, &freq_t, &params_t, n)
                .unwrap();

            fused
                .launch(
                    &kernels,
                    s,
                    &qkv_new,
                    &w_q_t,
                    &w_kv_t,
                    &freq_t,
                    &params_t,
                    &key_new_raw,
                    &alloc_t,
                    cfg,
                    n,
                )
                .unwrap();
            gather_bf16
                .launch(
                    &kernels,
                    s,
                    &gathered_bf16_kv,
                    &gathered_bf16_pe,
                    &key_new_raw,
                    &prefill_t,
                    &alloc_t,
                    cfg,
                    prefill.len(),
                    num_pages,
                )
                .unwrap();
            fused_fp8
                .launch(
                    &kernels, s, &qkv_fp8, &w_q_t, &w_kv_t, &freq_t, &params_t, &key_fp8, &alloc_t,
                    cfg, n,
                )
                .unwrap();
            gather_fp8
                .launch(
                    &kernels,
                    s,
                    &gathered_kv,
                    &gathered_pe,
                    &key_fp8,
                    &prefill_t,
                    &alloc_t,
                    cfg,
                    prefill.len(),
                    num_pages,
                )
                .unwrap();
        }

        let qkv_ref_h = qkv_ref.to_page_locked_vec(s).unwrap();
        let qkv_new_h = qkv_new.to_page_locked_vec(s).unwrap();
        let qkv_fp8_h = qkv_fp8.to_page_locked_vec(s).unwrap();
        let key_new_h = key_new.to_page_locked_vec(s).unwrap();
        let key_fp8_h = key_fp8.to_page_locked_vec(s).unwrap();
        let gathered_bf16_kv_h = gathered_bf16_kv.to_page_locked_vec(s).unwrap();
        let gathered_bf16_pe_h = gathered_bf16_pe.to_page_locked_vec(s).unwrap();
        let gathered_kv_h = gathered_kv.to_page_locked_vec(s).unwrap();
        let gathered_pe_h = gathered_pe.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();

        assert_eq!(*qkv_new_h, *qkv_ref_h, "fused qkv_latent mismatch");
        assert_eq!(*qkv_fp8_h, *qkv_ref_h, "FP8 fused qkv_latent mismatch");
        for (row, &pos) in positions.iter().enumerate() {
            let page =
                alloc_map[cache_slots[row] as usize * pages_per_slot + pos / PAGE_TOKENS] as usize;
            let pip = pos % PAGE_TOKENS;
            let cache_row = (page * total_cache_layers + cache_layer) * PAGE_TOKENS + pip;
            let key_row = &key_new_h[cache_row * QK..(cache_row + 1) * QK];
            let kv_c = &qkv_ref_h[row * ROW_W + Q_LORA..row * ROW_W + Q_LORA + KV_LORA];
            let k_pe = &qkv_ref_h[row * ROW_W + Q_LORA + KV_LORA..(row + 1) * ROW_W];
            assert_eq!(
                &key_row[..KV_LORA],
                kv_c,
                "fused key_cache kv_c prefix mismatch at row {row}"
            );
            assert_eq!(
                &key_row[KV_LORA..],
                k_pe,
                "fused key_cache RoPE tail mismatch at row {row}"
            );
            let dense_pos = if cache_slots[row] == 0 {
                pos
            } else {
                slot_lengths[0] + pos
            };
            assert_eq!(
                &gathered_bf16_kv_h[dense_pos * KV_LORA..(dense_pos + 1) * KV_LORA],
                kv_c
            );
            assert_eq!(
                &gathered_bf16_pe_h[dense_pos * ROPE..(dense_pos + 1) * ROPE],
                k_pe
            );
        }

        const FP8_REL_TOL: f32 = 0.07;
        const FP8_ABS_TOL: f32 = 0.002;
        for (row, &pos) in positions.iter().enumerate() {
            let page =
                alloc_map[cache_slots[row] as usize * pages_per_slot + pos / PAGE_TOKENS] as usize;
            let pip = pos % PAGE_TOKENS;
            let cache_row = (page * total_cache_layers + cache_layer) * PAGE_TOKENS + pip;
            let row_base = cache_row * fp8_row_bytes;
            for d in 0..QK {
                let decoded = decode_raw_e4m3(key_fp8_h[row_base + d]);
                let expected = qkv_ref_h[row * ROW_W + Q_LORA + d].to_f32();
                let error = (decoded - expected).abs();
                assert!(
                    error <= FP8_ABS_TOL || error <= FP8_REL_TOL * expected.abs(),
                    "FP8 key_cache mismatch at row {row}, col {d}: decoded={decoded}, expected={expected}, error={error}"
                );
                let dense_pos = if cache_slots[row] == 0 {
                    pos
                } else {
                    slot_lengths[0] + pos
                };
                let gathered = if d < KV_LORA {
                    gathered_kv_h[dense_pos * KV_LORA + d].to_f32()
                } else {
                    gathered_pe_h[dense_pos * ROPE + d - KV_LORA].to_f32()
                };
                assert!(
                    (gathered - decoded).abs() <= FP8_ABS_TOL,
                    "FP8 gather mismatch at row {row}, col {d}: gathered={gathered}, decoded={decoded}"
                );
            }
        }
    }

    #[test]
    fn mla_query_rope() {
        let qk_nope = 128usize;
        let kv_lora = 512usize;
        let rope_dim = 64usize;
        let heads = 4usize;
        let qk_head = qk_nope + rope_dim;
        let q_eff_head = kv_lora + rope_dim;
        let n = 3usize;

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let launcher = MlaQueryRopeKernelLauncher::<bf16>::new(qk_nope, kv_lora, rope_dim, heads);
        let rope = crate::cuda::kernels::rope::RopeInPlaceKernelLauncher::<bf16>::new(rope_dim);
        let kernels = KernelCompiler::new(vec![&launcher as &dyn KernelLauncher, &rope])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let query = rand_vec(n * heads * qk_head);
        let inv_freq: Vec<f32> = (0..rope_dim / 2).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let params: Vec<PromptParams> = (0..n)
            .map(|i| PromptParams {
                position: (7 + 13 * i) as u32,
                ..Default::default()
            })
            .collect();
        let query_ref = TensorView::load(s, &query, [n, heads * qk_head]).unwrap();
        let query_new = TensorView::load(s, &query, [n, heads * qk_head]).unwrap();
        let out = TensorView::<bf16>::calloc(s, [n, heads * q_eff_head]).unwrap();
        let freq = TensorView::load(s, &inv_freq, [inv_freq.len()]).unwrap();
        let params = TensorView::load(s, &params, [n]).unwrap();
        unsafe {
            let q3 = query_ref.view::<bf16, _>([n, heads, qk_head]);
            let (_, q_pe) = q3.split_at_col(qk_nope);
            rope.launch(&kernels, s, &q_pe, &freq, &params, n).unwrap();
            launcher
                .launch(
                    &kernels,
                    s,
                    &out,
                    heads * q_eff_head,
                    q_eff_head,
                    &query_new,
                    heads * qk_head,
                    qk_head,
                    &freq,
                    &params,
                    n,
                )
                .unwrap();
        }
        let query_ref = query_ref.to_page_locked_vec(s).unwrap();
        let query_new = query_new.to_page_locked_vec(s).unwrap();
        let out = out.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();
        assert_eq!(*query_new, *query_ref);
        for row in 0..n {
            for head in 0..heads {
                let src = (row * heads + head) * qk_head + qk_nope;
                let dst = (row * heads + head) * q_eff_head + kv_lora;
                assert_eq!(&out[dst..dst + rope_dim], &query_ref[src..src + rope_dim]);
            }
        }
    }

    #[test]
    fn mla_prefill_fp8_query_rope_preserves_rounding_layout_and_prefix() {
        const NOPE: usize = 128;
        const ROPE: usize = 64;
        const KV: usize = 512;
        let magnitudes = (0..=0x7e).map(decode_raw_e4m3).collect::<Vec<_>>();
        let mut quantized = vec![0_u8; 65536];
        for bits in 0_u16..0x7f80 {
            let value = bf16::from_bits(bits).to_f32().min(448.0);
            let nearest = (0..magnitudes.len())
                .min_by(|&a, &b| {
                    (magnitudes[a] - value)
                        .abs()
                        .total_cmp(&(magnitudes[b] - value).abs())
                        .then((a & 1).cmp(&(b & 1)))
                })
                .unwrap() as u8;
            quantized[usize::from(bits)] = nearest;
            quantized[usize::from(bits | 0x8000)] = nearest | 0x80;
        }
        let ctx = CudaContext::new(0).unwrap();
        ctx.set_current().unwrap();
        let stream = ctx.main_stream();
        let heads_list = [1, 8, 16];
        let fused = heads_list
            .iter()
            .map(|&h| MlaPrefillFp8QueryRopeKernelLauncher::<bf16>::new(NOPE, KV, ROPE, h))
            .collect::<Vec<_>>();
        let original = heads_list
            .iter()
            .map(|&h| MlaQueryRopeKernelLauncher::<bf16>::new(NOPE, KV, ROPE, h))
            .collect::<Vec<_>>();
        let kernels = KernelCompiler::new(
            fused
                .iter()
                .map(|p| p as &dyn KernelLauncher)
                .chain(original.iter().map(|p| p as &dyn KernelLauncher)),
        )
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        let freqs = (0..ROPE / 2)
            .map(|i| 0.0001 * (i + 1) as f32)
            .collect::<Vec<_>>();
        let freqs_t = TensorView::load(stream, &freqs, [freqs.len()]).unwrap();
        let sentinel = bf16::from_f32(-17.0);
        let mut covered = vec![false; 65536];
        for ((&heads, fused), original) in heads_list.iter().zip(&fused).zip(&original) {
            let width = heads * (NOPE + ROPE);
            let eff_width = heads * (KV + ROPE);
            let q_stride = width + 16;
            let eff_stride = eff_width + 16;
            let fp8_stride = width + 16;
            for prompt_rows in [1, 7, 8, 9, 63, 64, 65, 129, 257, 7988] {
                for decoded in [0, 3] {
                    let n = prompt_rows + decoded;
                    let capacity = n + 4;
                    let mut source = (0..capacity * q_stride)
                        .map(|i| {
                            let bits = (i.wrapping_mul(40503).wrapping_add(53) & 0xffff) as u16;
                            bf16::from_bits(if bits & 0x7f80 == 0x7f80 {
                                bits ^ 0x0100
                            } else {
                                bits
                            })
                        })
                        .collect::<Vec<_>>();
                    // Keep rotary values finite through complex multiplication;
                    // nonrotary columns exercise the entire finite BF16 domain.
                    for row in 0..n {
                        for head in 0..heads {
                            for col in NOPE..NOPE + ROPE {
                                let i = (row + 1) * q_stride + 2 + head * (NOPE + ROPE) + col;
                                source[i] =
                                    bf16::from_f32(((i * 17 + 3) as f32 * 0.013).sin() * 8.0);
                            }
                        }
                    }
                    let params = (0..n)
                        .map(|row| PromptParams {
                            position: if row < decoded {
                                (73 + 17 * row) as u32
                            } else {
                                (200704 + n - 1 - row) as u32
                            },
                            ..Default::default()
                        })
                        .collect::<Vec<_>>();
                    let params_t = TensorView::load(stream, &params, [n]).unwrap();
                    let q_ref = TensorView::load(stream, &source, [capacity, q_stride]).unwrap();
                    let q_new = TensorView::load(stream, &source, [capacity, q_stride]).unwrap();
                    let out_ref = TensorView::load(
                        stream,
                        &vec![sentinel; capacity * eff_stride],
                        [capacity, eff_stride],
                    )
                    .unwrap();
                    let out_new = TensorView::load(
                        stream,
                        &vec![sentinel; capacity * eff_stride],
                        [capacity, eff_stride],
                    )
                    .unwrap();
                    let fp8 = TensorView::load(
                        stream,
                        &vec![0x7f_u8; (prompt_rows + 4) * fp8_stride],
                        [prompt_rows + 4, fp8_stride],
                    )
                    .unwrap();
                    let (_, qr) = q_ref.slice(1..n + 1).split_at_col(2);
                    let (qr, _) = qr.split_at_col(width);
                    let (_, qn) = q_new.slice(1..n + 1).split_at_col(2);
                    let (qn, _) = qn.split_at_col(width);
                    let (_, er) = out_ref.slice(1..n + 1).split_at_col(2);
                    let (er, _) = er.split_at_col(eff_width);
                    let (_, en) = out_new.slice(1..n + 1).split_at_col(2);
                    let (en, _) = en.split_at_col(eff_width);
                    let (_, qf) = fp8.slice(2..prompt_rows + 2).split_at_col(4);
                    let (qf, _) = qf.split_at_col(width);
                    if heads == 1 && prompt_rows == 1 && decoded == 0 {
                        let expect_invalid = |result: Result<()>| {
                            assert!(matches!(
                                result,
                                Err(crate::InfireError::InvalidExecutionConfig(_))
                            ));
                        };
                        unsafe {
                            for (rows, absorbed) in
                                [(0, 0), (n, n), (n, usize::MAX), (usize::MAX, 0)]
                            {
                                expect_invalid(fused.launch(
                                    &kernels, stream, &en, &qn, &qf, &freqs_t, &params_t, rows,
                                    absorbed,
                                ));
                            }
                            expect_invalid(fused.launch(
                                &kernels,
                                stream,
                                &en,
                                &qn.get(0),
                                &qf,
                                &freqs_t,
                                &params_t,
                                n,
                                decoded,
                            ));
                            expect_invalid(fused.launch(
                                &kernels,
                                stream,
                                &en,
                                &qn,
                                &qf.slice(..0),
                                &freqs_t,
                                &params_t,
                                n,
                                decoded,
                            ));
                            expect_invalid(fused.launch(
                                &kernels,
                                stream,
                                &en,
                                &qn,
                                &qf,
                                &freqs_t.get(0),
                                &params_t,
                                n,
                                decoded,
                            ));
                        }
                    }
                    unsafe {
                        original
                            .launch(
                                &kernels,
                                stream,
                                &er,
                                eff_stride,
                                KV + ROPE,
                                &qr,
                                q_stride,
                                NOPE + ROPE,
                                &freqs_t,
                                &params_t,
                                n,
                            )
                            .unwrap();
                        fused
                            .launch(
                                &kernels, stream, &en, &qn, &qf, &freqs_t, &params_t, n, decoded,
                            )
                            .unwrap();
                    }
                    let reference = q_ref.to_page_locked_vec(stream).unwrap();
                    let got_q = q_new.to_page_locked_vec(stream).unwrap();
                    let got_eff = out_new.to_page_locked_vec(stream).unwrap();
                    let got_fp8 = fp8.to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    let mut expected_q = source.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    let mut expected_eff = vec![sentinel.to_bits(); capacity * eff_stride];
                    let mut expected_fp8 = vec![0x7f_u8; (prompt_rows + 4) * fp8_stride];
                    for row in 0..n {
                        for head in 0..heads {
                            for col in 0..NOPE + ROPE {
                                let src = (row + 1) * q_stride + 2 + head * (NOPE + ROPE) + col;
                                let bits = reference[src].to_bits();
                                if row < decoded && col >= NOPE {
                                    expected_q[src] = bits;
                                    expected_eff[(row + 1) * eff_stride
                                        + 2
                                        + head * (KV + ROPE)
                                        + KV
                                        + col
                                        - NOPE] = bits;
                                } else if row >= decoded {
                                    assert!(bits & 0x7f80 != 0x7f80);
                                    covered[usize::from(bits)] = true;
                                    expected_fp8[(row - decoded + 2) * fp8_stride
                                        + 4
                                        + head * (NOPE + ROPE)
                                        + col] = quantized[usize::from(bits)];
                                }
                            }
                        }
                    }
                    assert_eq!(
                        got_q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_q,
                        "query/prefix guards: heads={heads} prompts={prompt_rows} decoded={decoded}"
                    );
                    assert_eq!(
                        got_eff.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_eff,
                        "absorbed-tail guards: heads={heads} prompts={prompt_rows} decoded={decoded}"
                    );
                    assert_eq!(
                        &got_fp8[..],
                        &expected_fp8,
                        "FP8 bytes/row order/guards: heads={heads} prompts={prompt_rows} decoded={decoded}"
                    );
                }
            }
        }
        assert_eq!(covered.iter().filter(|&&yes| yes).count(), 65280);
    }

    // ---- WGMMA2 absorbed decode kernel ----

    /// CPU reference for the absorbed MLA decode attention: per (row, head),
    /// softmax over `[0, position]` of the 576-dim latent dot, output the
    /// 512-dim kv_c-weighted sum. The WGMMA kernel reads the value straight
    /// out of the key cache (cols [0,512)), so the reference does the same.
    /// `rows` are `(cache_slot, position)`; the paged key lookup follows the
    /// same `alloc_map` the kernel uses (single cache layer).
    fn mla_wgmma_reference(
        rows: &[(usize, usize)],
        num_heads: usize,
        query: &[bf16],
        key: &[bf16],
        alloc_map: &[u32],
        pages_per_slot: usize,
        scale: f32,
    ) -> Vec<bf16> {
        const KV_LORA: usize = 512;
        const QK: usize = 576;
        const PAGE_TOKENS: usize = crate::TOKENS_PER_PAGE;
        let key_row = |slot: usize, pos: usize| -> usize {
            let page = alloc_map[slot * pages_per_slot + pos / PAGE_TOKENS] as usize;
            page * PAGE_TOKENS + pos % PAGE_TOKENS
        };
        let n = rows.len();
        let mut reference = vec![bf16::ZERO; n * num_heads * KV_LORA];
        for (row, &(slot, position)) in rows.iter().enumerate() {
            for h in 0..num_heads {
                let q = &query[(row * num_heads + h) * QK..(row * num_heads + h + 1) * QK];

                let mut scores = vec![0f32; position + 1];
                for (pos, sc) in scores.iter_mut().enumerate() {
                    let krow = &key[key_row(slot, pos) * QK..key_row(slot, pos) * QK + QK];
                    let mut dot = 0f32;
                    for d in 0..QK {
                        dot += q[d].to_f32() * krow[d].to_f32();
                    }
                    *sc = dot;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0f32;
                for sc in scores.iter_mut() {
                    *sc = ((*sc - max) * scale).exp();
                    denom += *sc;
                }

                for d in 0..KV_LORA {
                    let mut acc = 0f32;
                    for (pos, &w) in scores.iter().enumerate() {
                        acc += w * key[key_row(slot, pos) * QK + d].to_f32();
                    }
                    reference[(row * num_heads + h) * KV_LORA + d] = bf16::from_f32(acc / denom);
                }
            }
        }
        reference
    }

    /// Build a paged latent cache over the `(cache_slot, position)` rows (one
    /// page arena per slot, each slot's page map REVERSED so the physical
    /// mapping is non-identity) plus matching absorbed queries, scaled so the
    /// softmax over the full latent width is well-conditioned. The kv_c columns
    /// carry a +2.0 DC offset so the softmax-weighted output is robustly
    /// non-zero.
    fn mla_wgmma_case(
        rows: &[(usize, usize)],
        num_heads: usize,
        max_pos: usize,
    ) -> (Vec<bf16>, Vec<bf16>, Vec<u32>, Vec<PromptParams>) {
        const KV_LORA: usize = 512;
        const QK: usize = 576;
        const PAGE_TOKENS: usize = crate::TOKENS_PER_PAGE;
        let n = rows.len();
        let pages_per_slot = max_pos.div_ceil(PAGE_TOKENS);
        let slots = rows.iter().map(|&(s, _)| s).max().unwrap_or(0) + 1;
        let total_pages = slots * pages_per_slot;

        let mut key = vec![bf16::ZERO; total_pages * PAGE_TOKENS * QK];
        let raw_k = rand_vec(total_pages * PAGE_TOKENS * QK);
        for (i, v) in raw_k.iter().enumerate() {
            let d = i % QK;
            let scaled = v.to_f32() * 0.03 + if d < KV_LORA { 2.0 } else { 0.0 };
            key[i] = bf16::from_f32(scaled);
        }
        let query: Vec<bf16> = rand_vec(n * num_heads * QK)
            .into_iter()
            .map(|x| bf16::from_f32(x.to_f32() * 0.03))
            .collect();

        // Per-slot page map with reversed physical pages: logical page p of
        // slot s -> physical page s * pages_per_slot + (pages_per_slot-1 - p).
        let alloc_map: Vec<u32> = (0..slots)
            .flat_map(|s| {
                (0..pages_per_slot)
                    .map(move |p| (s * pages_per_slot + (pages_per_slot - 1 - p)) as u32)
            })
            .collect();
        let params: Vec<PromptParams> = rows
            .iter()
            .map(|&(slot, p)| PromptParams {
                position: p as u32,
                cache_slot: slot as u16,
                ..Default::default()
            })
            .collect();
        (query, key, alloc_map, params)
    }

    /// Run the WGMMA2 decode kernel (+ reduce when `splits > 1`) over the case
    /// built by `mla_wgmma_case` and compare against the CPU reference. Rows
    /// are `(cache_slot, position)` pairs.
    fn run_mla_wgmma_case(rows: &[(usize, usize)], num_heads: usize, splits: usize) {
        run_mla_wgmma_case_adaptive(rows, num_heads, splits, 0);
    }

    fn run_mla_wgmma_case_adaptive(
        rows: &[(usize, usize)],
        num_heads: usize,
        splits: usize,
        adaptive_budget: u32,
    ) {
        run_mla_wgmma_case_config(
            rows,
            num_heads,
            splits,
            adaptive_budget,
            None,
            FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS,
        );
    }

    fn run_mla_wgmma_case_config(
        rows: &[(usize, usize)],
        num_heads: usize,
        splits: usize,
        adaptive_budget: u32,
        dominant_rows: Option<usize>,
        reduce_col_splits: usize,
    ) {
        const KV_LORA: usize = 512;
        const ROPE: usize = 64;
        const QK: usize = 576;
        const PAGE_TOKENS: usize = crate::TOKENS_PER_PAGE;
        let max_pos = 4096;

        let scale = 1.0f32 / (192.0f32).sqrt();
        let n = rows.len();

        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();

        let wgmma2 = FlashAttentionMlaWgmma2KernelLauncher::<bf16>::new(
            KV_LORA, ROPE, num_heads, max_pos, scale,
        );
        let reduce = FlashAttentionMlaReduceKernelLauncher::<bf16>::with_config(
            KV_LORA,
            num_heads,
            scale,
            reduce_col_splits,
        );
        let kernels = KernelCompiler::new(vec![
            &wgmma2 as &dyn KernelLauncher,
            &reduce as &dyn KernelLauncher,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();

        let (query, key, alloc_map, params) = mla_wgmma_case(rows, num_heads, max_pos);
        let pages_per_slot = max_pos.div_ceil(PAGE_TOKENS);

        let query_t = TensorView::load(s, &query, [n, num_heads * QK]).unwrap();
        let key_len = key.len();
        let key_t = TensorView::load(s, &key, [key_len]).unwrap();
        let key_raw = key_t.view::<u8, _>([key_len * size_of::<bf16>()]);
        let alloc_t = TensorView::load(s, &alloc_map, [alloc_map.len()]).unwrap();
        let params_t = TensorView::load(s, &params, [n]).unwrap();
        let out_t = TensorView::<bf16>::calloc(s, [n, num_heads * KV_LORA]).unwrap();
        let partial_rows = dominant_rows
            .map(|long_rows| long_rows * mla_wgmma_dominant_splits() + (n - long_rows) * splits)
            .unwrap_or(n * splits);
        let partial_o = TensorView::<f32>::calloc(s, [partial_rows * num_heads * KV_LORA]).unwrap();
        let partial_m = TensorView::<f32>::calloc(s, [partial_rows * num_heads]).unwrap();
        let partial_l = TensorView::<f32>::calloc(s, [partial_rows * num_heads]).unwrap();
        s.sync().unwrap();

        let cache_layer = CacheLayerConfig {
            cache_layer: 0,
            total_cache_layers: 1,
            page_cnt: key_len / (PAGE_TOKENS * QK),
            enable_native_prefill: true,
        };

        unsafe {
            if let Some(long_rows) = dominant_rows {
                assert!((1..=n).contains(&long_rows));
                assert!(long_rows <= crate::cuda::MLA_DOMINANT_ROWS_CAP);
                assert_eq!(adaptive_budget, 0);
                let short_rows = n - long_rows;
                let long_splits = mla_wgmma_dominant_splits();
                let long_ml_elems = long_rows * num_heads * long_splits;
                let short_ml_elems = short_rows * num_heads * splits;
                let long_o_elems = long_ml_elems * KV_LORA;
                let short_o_elems = short_ml_elems * KV_LORA;
                let query_long = query_t.slice(..long_rows);
                let params_long = params_t.slice(..long_rows);
                let out_long = out_t.slice(..long_rows);
                let partial_o_long = partial_o.slice(..long_o_elems);
                let partial_m_long = partial_m.slice(..long_ml_elems);
                let partial_l_long = partial_l.slice(..long_ml_elems);

                if short_rows > 0 {
                    let query_short = query_t.slice(long_rows..);
                    let params_short = params_t.slice(long_rows..);
                    let out_short = out_t.slice(long_rows..);
                    let partial_o_short =
                        partial_o.slice(long_o_elems..long_o_elems + short_o_elems);
                    let partial_m_short =
                        partial_m.slice(long_ml_elems..long_ml_elems + short_ml_elems);
                    let partial_l_short =
                        partial_l.slice(long_ml_elems..long_ml_elems + short_ml_elems);
                    let short_stream = ctx.new_stream().unwrap();
                    let start = ctx.new_event().unwrap();
                    let done = ctx.new_event().unwrap();

                    s.record_event(&start).unwrap();
                    short_stream.wait_event(&start).unwrap();
                    wgmma2
                        .launch_dominant(
                            &kernels,
                            s,
                            &out_long,
                            &query_long,
                            &key_raw,
                            &partial_o_long,
                            &partial_m_long,
                            &partial_l_long,
                            &params_long,
                            &alloc_t,
                            cache_layer,
                            long_rows,
                        )
                        .unwrap();
                    wgmma2
                        .launch(
                            &kernels,
                            &short_stream,
                            &out_short,
                            &query_short,
                            &key_raw,
                            &partial_o_short,
                            &partial_m_short,
                            &partial_l_short,
                            &params_short,
                            &alloc_t,
                            cache_layer,
                            short_rows,
                            splits,
                        )
                        .unwrap();
                    reduce
                        .launch(
                            &kernels,
                            s,
                            &out_long,
                            &partial_o_long,
                            &partial_m_long,
                            &partial_l_long,
                            long_rows,
                            long_splits,
                        )
                        .unwrap();
                    if splits > 1 {
                        reduce
                            .launch(
                                &kernels,
                                &short_stream,
                                &out_short,
                                &partial_o_short,
                                &partial_m_short,
                                &partial_l_short,
                                short_rows,
                                splits,
                            )
                            .unwrap();
                    }
                    short_stream.record_event(&done).unwrap();
                    s.wait_event(&done).unwrap();
                } else {
                    wgmma2
                        .launch_dominant(
                            &kernels,
                            s,
                            &out_long,
                            &query_long,
                            &key_raw,
                            &partial_o_long,
                            &partial_m_long,
                            &partial_l_long,
                            &params_long,
                            &alloc_t,
                            cache_layer,
                            long_rows,
                        )
                        .unwrap();
                    reduce
                        .launch(
                            &kernels,
                            s,
                            &out_long,
                            &partial_o_long,
                            &partial_m_long,
                            &partial_l_long,
                            long_rows,
                            long_splits,
                        )
                        .unwrap();
                }
            } else {
                wgmma2
                    .launch_adaptive(
                        &kernels,
                        s,
                        &out_t,
                        &query_t,
                        &key_raw,
                        &partial_o,
                        &partial_m,
                        &partial_l,
                        &params_t,
                        &alloc_t,
                        cache_layer,
                        n,
                        splits,
                        adaptive_budget,
                    )
                    .unwrap();
                if splits > 1 {
                    reduce
                        .launch(
                            &kernels, s, &out_t, &partial_o, &partial_m, &partial_l, n, splits,
                        )
                        .unwrap();
                }
            }
        }
        let r = out_t.to_page_locked_vec(s).unwrap();
        s.sync().unwrap();

        let reference = mla_wgmma_reference(
            rows,
            num_heads,
            &query,
            &key,
            &alloc_map,
            pages_per_slot,
            scale,
        );
        compare_vecs_relative(&r, &reference);
    }

    fn run_mla_wgmma_fp8_case(rows: &[(usize, usize)], num_heads: usize, splits: usize) {
        run_mla_wgmma_fp8_case_config(rows, num_heads, splits, 0);
    }

    fn run_mla_wgmma_fp8_case_config(
        rows: &[(usize, usize)],
        num_heads: usize,
        splits: usize,
        adaptive_budget: u32,
    ) {
        const KV_LORA: usize = 512;
        const ROPE: usize = 64;
        const QK: usize = 576;
        const PAGE_TOKENS: usize = crate::TOKENS_PER_PAGE;
        let max_pos = rows
            .iter()
            .map(|&(_, position)| position + 1)
            .max()
            .unwrap()
            .max(2048)
            .next_multiple_of(TOKENS_PER_PAGE);
        let scale = 1.0f32 / 192.0f32.sqrt();
        let n = rows.len();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let wgmma = FlashAttentionMlaWgmma2KernelLauncher::<bf16>::new(
            KV_LORA, ROPE, num_heads, max_pos, scale,
        )
        .with_fp8_cache();
        // Compile the previous ordering alongside the overlapped kernel so every
        // FP8 fixture checks exact output/partial bits, not only CPU tolerance.
        let mut reference = wgmma.clone();
        reference.kernel_name = "flash_attention_mla_wgmma2<true, true, false>".into();
        let reduce = FlashAttentionMlaReduceKernelLauncher::<bf16>::new(KV_LORA, num_heads, scale);
        let quantize = MlaFp8PrepareKernelLauncher::new(1);
        let quantize_query = MlaFp8PrepareKernelLauncher::new(num_heads);
        let kernels = KernelCompiler::new([
            &wgmma as &dyn KernelLauncher,
            &reference as &dyn KernelLauncher,
            &reduce as &dyn KernelLauncher,
            &quantize as &dyn KernelLauncher,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();

        let (query, key, alloc_map, params) = mla_wgmma_case(rows, num_heads, max_pos);
        let pages_per_slot = max_pos.div_ceil(PAGE_TOKENS);
        let key_rows = key.len() / QK;
        let query_t = TensorView::load(stream, &query, [n, num_heads * QK]).unwrap();
        let query_fp8 = TensorView::<u8>::calloc(stream, [n, num_heads * QK]).unwrap();
        let key_bf16 = TensorView::load(stream, &key, [key_rows, QK]).unwrap();
        let key_fp8 = TensorView::<u8>::calloc(stream, [key_rows, QK]).unwrap();
        let alloc_t = TensorView::load(stream, &alloc_map, [alloc_map.len()]).unwrap();
        let params_t = TensorView::load(stream, &params, [n]).unwrap();
        let out = TensorView::<bf16>::calloc(stream, [n, num_heads * KV_LORA]).unwrap();
        let partial_o =
            TensorView::<f32>::calloc(stream, [n * splits * num_heads * KV_LORA]).unwrap();
        let partial_m = TensorView::<f32>::calloc(stream, [n * splits * num_heads]).unwrap();
        let partial_l = TensorView::<f32>::calloc(stream, [n * splits * num_heads]).unwrap();
        let mut previous = None::<Vec<u32>>;
        unsafe {
            quantize_query
                .launch(&kernels, stream, &query_fp8, &query_t, n)
                .unwrap();
            quantize
                .launch(&kernels, stream, &key_fp8, &key_bf16, key_rows)
                .unwrap();
            for _ in 0..4 {
                for kernel in [&reference, &wgmma] {
                    kernel
                        .launch_selected(
                            &kernels,
                            stream,
                            &out,
                            &query_t,
                            Some(&query_fp8),
                            &key_fp8,
                            &partial_o,
                            &partial_m,
                            &partial_l,
                            &params_t,
                            &alloc_t,
                            CacheLayerConfig {
                                cache_layer: 0,
                                total_cache_layers: 1,
                                page_cnt: key_rows / PAGE_TOKENS,
                                enable_native_prefill: true,
                            },
                            n,
                            splits,
                            adaptive_budget,
                        )
                        .unwrap();
                    if splits > 1 {
                        reduce
                            .launch(
                                &kernels, stream, &out, &partial_o, &partial_m, &partial_l, n,
                                splits,
                            )
                            .unwrap();
                    }
                    let replay = out.to_page_locked_vec(stream).unwrap();
                    let partials = if splits > 1 {
                        [&partial_o, &partial_m, &partial_l]
                            .into_iter()
                            .map(|tensor| tensor.to_page_locked_vec(stream).unwrap())
                            .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    };
                    stream.sync().unwrap();
                    let mut bits: Vec<_> = replay
                        .iter()
                        .map(|value| u32::from(value.to_bits()))
                        .collect();
                    for values in partials {
                        bits.extend(values.iter().map(|value| value.to_bits()));
                    }
                    if let Some(expected) = &previous {
                        assert!(
                            bits == *expected,
                            "FP8 QK overlap changed output/partial bits"
                        );
                    }
                    previous = Some(bits);
                }
            }
        }
        let actual = out.to_page_locked_vec(stream).unwrap();
        let query_fp8 = query_fp8.to_page_locked_vec(stream).unwrap();
        let key_fp8 = key_fp8.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        let decoded_query: Vec<_> = query_fp8
            .iter()
            .map(|value| bf16::from_f32(decode_raw_e4m3(*value)))
            .collect();
        let decoded_key: Vec<_> = key_fp8
            .iter()
            .map(|value| bf16::from_f32(decode_raw_e4m3(*value)))
            .collect();
        let reference = mla_wgmma_reference(
            rows,
            num_heads,
            &decoded_query,
            &decoded_key,
            &alloc_map,
            pages_per_slot,
            scale,
        );
        compare_vecs_relative(&actual, &reference);
    }

    /// CUDA-graph timing of FP8 decode plus split reduction, with nonzero
    /// paged histories and four distinct layers to expose KV memory traffic.
    #[test]
    #[ignore = "GPU decode timing sweep; run explicitly with --ignored"]
    fn mla_fp8_decode_timing() {
        const HEADS: usize = 8;
        const QK: usize = 576;
        const KV: usize = 512;
        const LAYERS: usize = 4;
        let cases = std::env::var("INFIRE_MLA_BENCH_CASES")
            .unwrap_or_else(|_| "16:512,16:16384,32:8192,64:4096".into());
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let scale = 1.0 / 192.0f32.sqrt();
        let quantize = MlaFp8PrepareKernelLauncher::new(HEADS);
        let reduce = FlashAttentionMlaReduceKernelLauncher::<bf16>::new(KV, HEADS, scale);
        for case in cases.split(',') {
            let (rows, length) = case.split_once(':').unwrap();
            let n: usize = rows.parse().unwrap();
            let length: usize = length.parse().unwrap();
            let max_pos = length.next_multiple_of(TOKENS_PER_PAGE);
            let pages_per_slot = max_pos / TOKENS_PER_PAGE;
            let page_cnt = n * pages_per_slot;
            let decode =
                FlashAttentionMlaWgmma2KernelLauncher::<bf16>::new(KV, 64, HEADS, max_pos, scale)
                    .with_fp8_cache();
            let kernels = KernelCompiler::new([&decode as &dyn KernelLauncher, &quantize, &reduce])
                .compile()
                .unwrap()
                .load_onto_device(&ctx)
                .unwrap();
            let function = kernels.module.get(decode.name()).unwrap();
            println!(
                "mla_fp8_resources regs={} smem={} occupancy={}",
                function.attributes().num_regs,
                decode.smem().unwrap(),
                function.occupancy(384, decode.smem().unwrap()).unwrap(),
            );
            let query =
                TensorView::load(stream, &rand_vec(n * HEADS * QK), [n, HEADS * QK]).unwrap();
            let query_fp8 = TensorView::<u8>::calloc(stream, [n, HEADS * QK]).unwrap();
            let mut state = 123456789u64;
            let key: Vec<u8> = (0..page_cnt * LAYERS * TOKENS_PER_PAGE * QK)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state as u8) & 0x87) | (5 << 3)
                })
                .collect();
            let key = TensorView::load(stream, &key, [key.len()]).unwrap();
            let alloc: Vec<u32> = (0..page_cnt as u32).rev().collect();
            let alloc = TensorView::load(stream, &alloc, [alloc.len()]).unwrap();
            let params: Vec<_> = (0..n)
                .map(|row| PromptParams {
                    position: (length - 1) as u32,
                    cache_slot: row as u16,
                    ..Default::default()
                })
                .collect();
            let params = TensorView::load(stream, &params, [n]).unwrap();
            let output = TensorView::<bf16>::calloc(stream, [n, HEADS * KV]).unwrap();
            let po = TensorView::<f32>::calloc(stream, [n * 64 * HEADS * KV]).unwrap();
            let pm = TensorView::<f32>::calloc(stream, [n * 64 * HEADS]).unwrap();
            let pl = TensorView::<f32>::calloc(stream, [n * 64 * HEADS]).unwrap();
            unsafe {
                quantize
                    .launch(&kernels, stream, &query_fp8, &query, n)
                    .unwrap();
            }
            stream.sync().unwrap();
            for splits in [1, 2, 4, 8, 16, 32, 64] {
                stream.begin_capture().unwrap();
                for layer in 0..LAYERS {
                    unsafe {
                        decode
                            .launch_selected(
                                &kernels,
                                stream,
                                &output,
                                &query,
                                Some(&query_fp8),
                                &key,
                                &po,
                                &pm,
                                &pl,
                                &params,
                                &alloc,
                                CacheLayerConfig {
                                    cache_layer: layer,
                                    total_cache_layers: LAYERS,
                                    page_cnt,
                                    enable_native_prefill: false,
                                },
                                n,
                                splits,
                                0,
                            )
                            .unwrap();
                        if splits > 1 {
                            reduce
                                .launch(&kernels, stream, &output, &po, &pm, &pl, n, splits)
                                .unwrap();
                        }
                    }
                }
                let graph = stream.end_capture().unwrap().instantiate().unwrap();
                for _ in 0..10 {
                    graph.launch(stream).unwrap();
                }
                stream.sync().unwrap();
                let start = ctx.device().new_event_with_timing().unwrap();
                let end = ctx.device().new_event_with_timing().unwrap();
                for run in 0..3 {
                    stream.record_event(&start).unwrap();
                    for _ in 0..40 {
                        graph.launch(stream).unwrap();
                    }
                    stream.record_event(&end).unwrap();
                    end.sync().unwrap();
                    println!(
                        "mla_fp8_timing n={n} context={length} splits={splits} run={run} us={:.3}",
                        end.time_since(&start).unwrap().as_secs_f64() * 1e6 / (40 * LAYERS) as f64,
                    );
                }
            }
        }
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8() {
        run_mla_wgmma_fp8_case(&[(0, 5), (1, 100), (2, 1000)], 8, 8);
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8_split4() {
        run_mla_wgmma_fp8_case(&[(0, 5), (1, 100), (2, 1000)], 8, 4);
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8_ring_boundaries() {
        // One, two, and three initial tiles, plus independent key/value ring
        // wraps and a partially masked final tile without split reduction.
        run_mla_wgmma_fp8_case(
            &[(0, 63), (1, 127), (2, 191), (3, 192), (4, 447), (5, 1000)],
            8,
            1,
        );
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8_long_split8() {
        // TP8 batch-16 decode: distinct slots, page-boundary masking, and
        // repeated ring reuse in the long row under eight-way partitioning.
        let mut rows = vec![(0, 16383), (1, 8192)];
        rows.extend((2..16).map(|slot| (slot, 127 + slot)));
        run_mla_wgmma_fp8_case(&rows, 8, 8);
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8_adaptive_ring() {
        // Proportional partitions exercise independent ring wraps and neutral
        // physical splits, with the adaptive grid-to-row reversal enabled.
        run_mla_wgmma_fp8_case_config(&[(0, 4095), (1, 191), (2, 63), (3, 1000)], 8, 16, 16);
    }

    #[test]
    fn flash_attention_mla_wgmma2_fp8_dominant_splits() {
        // Raw-cache pure decode may select a 128-split dominant prefix.
        run_mla_wgmma_fp8_case(
            &[(0, 5), (1, 100), (2, 1000)],
            8,
            mla_wgmma_dominant_splits(),
        );
    }

    #[test]
    fn flash_attention_mla_wgmma2() {
        // Short/multi-page/ring-wrapping histories, TP=8 head count.
        run_mla_wgmma_case(&[(0, 5), (0, 100), (0, 1000)], 8, 1);
    }

    #[test]
    fn mla_fp8_prepare_quantizes_query() {
        const HEADS: usize = 2;
        const QK: usize = 576;
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let launcher = MlaFp8PrepareKernelLauncher::new(HEADS);
        let kernels = KernelCompiler::new([&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let query = rand_vec(2 * HEADS * QK);
        let query_t = TensorView::load(stream, &query, [2, HEADS * QK]).unwrap();
        let query_fp8 = TensorView::<u8>::calloc(stream, [2, HEADS * QK]).unwrap();
        unsafe {
            launcher
                .launch(&kernels, stream, &query_fp8, &query_t, 2)
                .unwrap();
        }
        let query_fp8_h = query_fp8.to_page_locked_vec(stream).unwrap();
        stream.sync().unwrap();
        for (actual, expected) in query_fp8_h.iter().zip(query) {
            let decoded = decode_raw_e4m3(*actual);
            let expected = expected.to_f32();
            assert!(
                (decoded - expected).abs() <= 0.002
                    || (decoded - expected).abs() <= 0.07 * expected.abs()
            );
        }
    }

    #[test]
    fn flash_attention_mla_wgmma2_two_heads() {
        // Heavy M-tile padding with two heads in the 64-row MMA tile.
        run_mla_wgmma_case(&[(0, 5), (0, 100), (0, 1000)], 2, 1);
    }

    #[test]
    fn flash_attention_mla_wgmma2_split() {
        // splits=8 over a 1-block row exercises the neutral-partial path; the
        // 16-block row exercises repeated BF16 ring reuse across splits.
        run_mla_wgmma_case(&[(0, 5), (0, 100), (0, 1000)], 8, 8);
    }

    #[test]
    fn flash_attention_mla_wgmma2_adaptive_asymmetric() {
        // Runtime proportional allocation gives the long row most of the CTA
        // budget while the short row keeps one active split. The remaining
        // physical split slots must still be neutral for the unchanged reduce.
        run_mla_wgmma_case_adaptive(&[(0, 4000), (1, 5)], 8, 64, 32);
    }

    #[test]
    fn flash_attention_mla_wgmma2_dual_stream() {
        // Production mode 1: disjoint long-prefix/short-suffix tensor views,
        // separate 128/64-way scratch, concurrent streams, and an event rejoin.
        // The combined output is checked against one full CPU reference.
        run_mla_wgmma_case_config(
            &[(0, 1000), (1, 900), (2, 64), (3, 5)],
            8,
            64,
            0,
            Some(2),
            FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS,
        );
    }

    #[test]
    fn flash_attention_mla_wgmma2_dual_stream_large_single_split_suffix() {
        let mut rows = vec![(0, 1000)];
        rows.extend((1..68).map(|slot| (slot, 64)));
        run_mla_wgmma_case_config(
            &rows,
            8,
            1,
            0,
            Some(1),
            FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS,
        );
    }

    #[test]
    fn flash_attention_mla_wgmma2_dominant_launcher_suffix_empty() {
        // Synthetic launcher coverage: a suffix-empty dominant launch must not
        // touch the side stream or standard scratch.
        run_mla_wgmma_case_config(
            &[(0, 1000), (1, 900)],
            8,
            64,
            0,
            Some(2),
            FLASH_ATTENTION_MLA_REDUCE_COL_SPLITS,
        );
    }

    #[test]
    fn flash_attention_mla_wgmma2_single_row_reduce_col8() {
        run_mla_wgmma_case_config(&[(0, 1000)], 8, 64, 0, Some(1), 8);
    }

    #[test]
    fn flash_attention_mla_wgmma2_high_positions() {
        // Regression: the kernel misread long histories (>= ~2800 tokens).
        run_mla_wgmma_case(&[(0, 1000), (0, 2048), (0, 2816), (0, 3072)], 8, 1);
        run_mla_wgmma_case(&[(0, 1000), (0, 2048), (0, 2816), (0, 3072)], 8, 8);
        run_mla_wgmma_case(&[(0, 1000), (0, 2048), (0, 2816), (0, 3072)], 8, 64);
    }

    #[test]
    fn flash_attention_mla_wgmma2_chunk_batch() {
        // The absorbed prefill chunk-batch geometry: 64 rows of one slot at
        // positions 0..=63, splits=2 (production n=64 decode split count).
        let rows: Vec<(usize, usize)> = (0..64).map(|p| (0, p)).collect();
        run_mla_wgmma_case(&rows, 8, 2);
        run_mla_wgmma_case(&rows, 8, 1);
    }

    #[test]
    fn flash_attention_mla_wgmma2_split33() {
        // Regression: production n=4 decode launches splits=33; exercise it
        // over 4 slots at a page-boundary position.
        run_mla_wgmma_case(&[(0, 128), (1, 128), (2, 128), (3, 128)], 8, 33);
        run_mla_wgmma_case(&[(0, 128), (1, 128), (2, 128), (3, 128)], 8, 64);
    }

    #[test]
    fn flash_attention_mla_wgmma2_split_long_context() {
        // Fixed-launcher component coverage at long context: all 64 assigned
        // ranges are non-empty, exercising the reducer's cross-warp combine.
        // Production single-row decode uses the 128-split dominant launcher.
        run_mla_wgmma_case(&[(0, 4000)], 8, 64);
        run_mla_wgmma_case(&[(0, 3800), (1, 3900), (2, 4000)], 8, 64);
    }

    #[test]
    fn flash_attention_mla_wgmma2_multi_slot() {
        // Concurrent decode streams: distinct cache slots per row, non-identity
        // per-slot page maps, mixed history lengths, with and without split-K.
        let rows = [(0, 5), (1, 1000), (2, 64), (1, 3), (0, 511), (2, 100)];
        run_mla_wgmma_case(&rows, 8, 1);
        run_mla_wgmma_case(&rows, 8, 8);
    }
}
