use std::fmt::Display;
use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMap, TensorMapSwizzle, gpu};

use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::{Result, TOKENS_PER_PAGE};

#[derive(Clone)]
pub struct AttentionKernelLauncher<C> {
    head_dim: usize,
    prefill: bool,
    num_attn_heads: usize,
    num_kv_heads: usize,

    /// Query tokens packed per block (== scheduler `prefill_step`). Equals
    /// `query_rows / head_ratio`.
    batch_per_iter: usize,

    head_dim_rsqrt: f32,

    kernel_name: String,

    smem: usize,

    _d: PhantomData<C>,
}

/// Pick `(bn, query_rows)` for the prefill flash-attention tile.
///
/// One block packs `query_rows = batch_per_iter * head_ratio` query rows into a
/// `BN`-wide WGMMA tile. Three constraints must hold simultaneously:
///   - `query_rows % 8 == 0` — the query `StackedTile` uses a `Swizzle128B`
///     layout whose row period is 8; a non-multiple-of-8 row count produces a
///     mismatched layout when reinterpreted as the WGMMA B-operand.
///   - `bn % 16 == 0` — WGMMA issues `bn / 16` N-fragments.
///   - `batch_per_iter` divides `TOKENS_PER_PAGE` — the batcher only splits
///     prefill at page boundaries, so the prefill chunking quantum (which equals
///     `batch_per_iter`) must divide a page for `submit_batch`'s alignment.
///
/// We choose the largest `bn <= MAX_PREFILL_BN` that is a multiple of
/// `lcm(16, head_ratio)` (so `query_rows == bn`, i.e. 100% packing) with
/// `batch_per_iter | TOKENS_PER_PAGE`. For head ratios where no such `bn` fits
/// the budget we fall back to a 64-wide tile with the legacy power-of-two
/// packing (`query_rows` may then be < `bn`, leaving padding columns).
fn prefill_tiling(head_ratio: usize) -> (usize, usize) {
    const MAX_PREFILL_BN: usize = 80;

    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    let lcm16 = 16 / gcd(16, head_ratio) * head_ratio;

    let mut chosen = None;
    let mut bn = lcm16;
    while bn <= MAX_PREFILL_BN {
        if TOKENS_PER_PAGE.is_multiple_of(bn / head_ratio) {
            chosen = Some(bn);
        }
        bn += lcm16;
    }

    match chosen {
        Some(bn) => (bn, bn),
        None => {
            let bn = 64;
            let query_rows = bn / head_ratio.next_power_of_two() * head_ratio;
            (bn, query_rows)
        }
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub struct ChunkedAttentionConfig {
    pub chunk_size: usize,
    pub page_count: usize,
    pub page_aligment: usize,
}

impl Display for ChunkedAttentionConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AttentionLayerConfig{{{}, {}, {}}}",
            self.chunk_size, self.page_count, self.page_aligment
        )
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum AttentionKind {
    Full(usize),
    Chunked(ChunkedAttentionConfig),
}

impl<C: GpuDTypeSupport> AttentionKernelLauncher<C> {
    pub fn new(
        kind: AttentionKind,
        prefill: bool,
        attn_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_position_embeddings: usize,
    ) -> Self {
        assert_eq!(attn_heads % kv_heads, 0);
        let head_ratio = attn_heads / kv_heads;

        // Prefill packs `batch_per_iter` query tokens per block into a BN-wide
        // tile (see `prefill_tiling`); decode processes one token in an 8-wide
        // tile.
        let (bn, query_rows) = if prefill {
            prefill_tiling(head_ratio)
        } else {
            (8, head_ratio)
        };
        let batch_per_iter = query_rows / head_ratio;

        // Decode is latency-bound on the producer->consumer TMA pipeline, so a
        // deeper ring buffer measurably cuts its runtime; prefill is
        // compute-bound and unaffected, so keep it lean on shared memory.
        let q_size = if prefill { 2 } else { 3 };

        let smem = {
            let max_head_ratio = 8;

            let max_batch_size = if prefill { bn.div_ceil(head_ratio) } else { 1 };

            assert!(max_head_ratio >= head_ratio);

            let head_tiles = head_dim.div_ceil(64);
            let k = 64;
            let pos_per_iter = 64;

            let q_tile_size = head_tiles * bn * k;
            let k_tile_size = head_tiles * pos_per_iter * k;
            let v_tile_size = head_dim * pos_per_iter;
            let s_tile_size = bn * pos_per_iter;

            let aux_size = 3 * max_batch_size * head_ratio * size_of::<f32>();

            let padded_k_tile_size = if k_tile_size > s_tile_size {
                k_tile_size
            } else {
                s_tile_size
            };

            (q_tile_size + q_size * (padded_k_tile_size + v_tile_size)) * size_of::<C>() + aux_size
        };

        let chunked = match kind {
            AttentionKind::Full(cnt) => ChunkedAttentionConfig {
                chunk_size: 0,
                page_count: cnt,
                page_aligment: 1,
            },
            AttentionKind::Chunked(c) => c,
        };

        let dtype = C::INFIRE_TYPE;
        let attn_tile =
            format!("SharedMemoryTile<{dtype}, {head_dim}, {bn}, Swizzle::None, Majority::MN>");
        let query_base_tile =
            format!("SharedMemoryTile<{dtype}, 64, 1, Swizzle::Swizzle128B, Majority::K>");
        let query_tile = format!("StackedTile<{query_base_tile}, {query_rows}, true>");
        let key_tile =
            format!("SharedMemoryTile<{dtype}, 64, 64, Swizzle::Swizzle128B, Majority::K>");
        let value_tile =
            format!("SharedMemoryTile<{dtype}, 64, 64, Swizzle::Swizzle128B, Majority::MN>");

        let kernel_name = format!(
            "flash_attention<{attn_tile}, {query_tile}, {key_tile}, {value_tile}, {}, {}, {}, {}, {}, {}, 64, 64, {}, {chunked}>",
            attn_heads, kv_heads, head_dim, max_position_embeddings, bn, q_size, prefill
        );

        AttentionKernelLauncher {
            head_dim,
            prefill,
            num_attn_heads: attn_heads,
            num_kv_heads: kv_heads,

            batch_per_iter,

            head_dim_rsqrt: (head_dim as f32).sqrt().recip(),

            kernel_name,

            smem,

            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch<PARAMS>(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        attn: &TensorView<C>,
        q: &TensorView<C>,
        k_cache: &TensorView<C>,
        v_cache: &TensorView<C>,
        params: &TensorView<PARAMS>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        batch_size: usize,
    ) -> Result<()> {
        let head_ratio = self.num_attn_heads.div_ceil(self.num_kv_heads);

        let q_tiled = q.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[q.shape()[0], self.num_attn_heads, self.head_dim],
            &[self.prefill_batch().unwrap_or(1), head_ratio, 64],
        )?;

        let cached_keys_tiled = k_cache.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[
                cache_layer.page_cnt,
                cache_layer.total_cache_layers,
                TOKENS_PER_PAGE,
                self.num_kv_heads,
                self.head_dim,
            ],
            &[1, 1, 64, 1, 64],
        )?;

        let cached_values_tiled = v_cache.tile_reshape(
            TensorMapSwizzle::Swizzle128B,
            &[
                cache_layer.page_cnt,
                cache_layer.total_cache_layers,
                TOKENS_PER_PAGE,
                self.num_kv_heads,
                self.head_dim,
            ],
            &[1, 1, 64, 1, 64],
        )?;

        if !self.prefill {
            let attn_tiled = attn.tile_reshape(
                TensorMapSwizzle::None,
                &[attn.shape()[0], self.num_attn_heads, self.head_dim],
                &[1, head_ratio, self.head_dim],
            )?;

            gpu!(
                kernels,
                self.name(),
                args:(
                    &attn_tiled,
                    &q_tiled,
                    &cached_keys_tiled,
                    &cached_values_tiled,
                    &self.head_dim_rsqrt,
                    params,
                    alloc_map,
                    &cache_layer.cache_layer
                )
            )
            .block_x(self.block_x())
            .grid_x(self.grid_x())
            .grid_y(batch_size)
            .smem(self.smem)
            .call_in(stream)?;
        } else {
            let attn_pretiled: [TensorMap<C>; 64] = std::array::from_fn(|i| {
                attn.tile_reshape(
                    TensorMapSwizzle::None,
                    &[attn.shape()[0], self.num_attn_heads, self.head_dim],
                    &[i + 1, head_ratio, self.head_dim],
                )
                .unwrap()
            });

            gpu!(
                kernels,
                self.name(),
                args:(
                    &attn_pretiled[0],
                    &q_tiled,
                    &cached_keys_tiled,
                    &cached_values_tiled,
                    &self.head_dim_rsqrt,
                    params,
                    alloc_map,
                    &cache_layer.cache_layer
                )
            )
            .block_x(self.block_x())
            .grid_x(self.grid_x())
            .grid_y(batch_size)
            .smem(self.smem)
            .call_in(stream)?;
        }

        Ok(())
    }

    fn grid_x(&self) -> usize {
        self.num_kv_heads
    }

    fn block_x(&self) -> usize {
        2 * 128 + 128
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for AttentionKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem)
    }

    fn prefill_batch(&self) -> Option<usize> {
        self.prefill.then_some(self.batch_per_iter)
    }
}
