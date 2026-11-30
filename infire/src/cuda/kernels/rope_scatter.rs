use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMapSwizzle, TensorMapType, gpu};
use infire_model_bundle::DTypeSupport;

use crate::cuda::kernels::attention::{AttentionKind, ChunkedAttentionConfig};
use crate::cuda::kernels::rope::{KqNormStyle, RopeStyle};
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::{Result, TOKENS_PER_PAGE};

/// Fused query/key RoPE + key/value scatter.
///
/// Replaces the previous trio of kernels — `rope` (Q), `scatter_key` (RoPE on K
/// then TMA store), and `scatter_value` (TMA store of V) — and their
/// inter-stream synchronization with a single launch. One CTA per batch row
/// rotates the query in place, rotates the key (optionally per-head
/// RMS-normalizing both), and writes the rotated key and the value into their
/// paged KV-cache slots via TMA.
pub struct FusedRopeScatterKernelLauncher<T> {
    kernel_name: String,

    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    kv_heads: usize,

    rms_norm_eps: f32,

    _d: PhantomData<T>,
}

impl<T: DTypeSupport + TensorMapType> FusedRopeScatterKernelLauncher<T> {
    pub fn new(
        head_dim: usize,
        q_len: usize,
        kv_len: usize,
        max_position_embeddings: usize,
        rope: RopeStyle,
        kq_norm: KqNormStyle,
        attn_kind: AttentionKind,
    ) -> Self {
        // RoPE must be active; the non-RoPE path keeps the unfused kernels.
        match rope {
            RopeStyle::None => unimplemented!("fused rope scatter requires RoPE"),
            RopeStyle::Regular | RopeStyle::Neox => {}
        };

        let (with_norm, rms_norm_eps) = match kq_norm {
            KqNormStyle::None => ("false", 0f32),
            KqNormStyle::WithRmsNormEps(eps) => ("true", eps),
        };

        let chunked = match attn_kind {
            AttentionKind::Full(cnt) => ChunkedAttentionConfig {
                chunk_size: 0,
                page_count: cnt,
                page_aligment: 1,
            },
            AttentionKind::Chunked(c) => c,
        };

        let vtype = T::INFIRE_TYPE;

        let kernel_name = format!(
            "rope_scatter_fused<{head_dim},{q_len},{kv_len},{max_position_embeddings},{with_norm},{vtype},{chunked}>"
        );

        Self {
            kernel_name,
            q_len,
            kv_len,
            head_dim,
            kv_heads: kv_len / head_dim,
            rms_norm_eps,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        key_cache: &TensorView<T>,
        value_cache: &TensorView<T>,
        q: &TensorView<T>,
        k: &TensorView<T>,
        v: &TensorView<T>,
        freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        batch_sz: usize,
    ) -> Result<()>
    where
        T: GpuDTypeSupport,
    {
        assert_eq!(q.shape()[1], self.q_len);
        assert_eq!(k.shape()[1], self.kv_len);
        assert_eq!(v.shape()[1], self.kv_len);
        assert_eq!(freq.shape()[0], self.head_dim / 2);

        let q_stride = q.stride()[0];
        let k_stride = k.stride()[0];
        let v_stride = v.stride()[0];

        let cache_shape = [
            cache_layer.page_cnt,
            cache_layer.total_cache_layers,
            TOKENS_PER_PAGE,
            self.kv_heads,
            self.head_dim,
        ];
        let cache_tile = [1, 1, 1, self.kv_heads, self.head_dim];

        let cached_keys_tiled =
            key_cache.tile_reshape(TensorMapSwizzle::None, &cache_shape, &cache_tile)?;
        let cached_values_tiled =
            value_cache.tile_reshape(TensorMapSwizzle::None, &cache_shape, &cache_tile)?;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                q,
                &q_stride,
                k,
                &k_stride,
                v,
                &v_stride,
                freq,
                params,
                alloc_map,
                &self.rms_norm_eps,
                &cache_layer.cache_layer,
                &cached_keys_tiled,
                &cached_values_tiled
            )
        )
        .grid_y(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.q_len.div_ceil(2).min(1024)
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for FusedRopeScatterKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
