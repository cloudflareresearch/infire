use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMapSwizzle, TensorMapType, gpu};
use infire_model_bundle::DTypeSupport;

use crate::cuda::kernels::attention::{AttentionKind, ChunkedAttentionConfig};
use crate::cuda::kernels::rope::{KqNormStyle, RopeStyle};
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::{Result, TOKENS_PER_PAGE};

pub struct ScatterKeyKernelLauncher<T> {
    kernel_name: String,

    kv_heads: usize,
    head_dim: usize,
    kv_len: usize,

    rms_norm_eps: f32,

    _d: PhantomData<T>,
}

impl<T: DTypeSupport + TensorMapType> ScatterKeyKernelLauncher<T> {
    pub fn new(
        head_dim: usize,
        kv_len: usize,
        max_position_embeddings: usize,
        rope: RopeStyle,
        kq_norm: KqNormStyle,
        attn_kind: AttentionKind,
    ) -> Self {
        let do_rope = match rope {
            RopeStyle::None => "false",
            RopeStyle::Regular | RopeStyle::Neox => "true",
        };

        let (kq_norm, rms_norm_eps) = match kq_norm {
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

        let kernel_name = format!(
            "scatter_key<{head_dim},{kv_len},{max_position_embeddings},{do_rope},{kq_norm},{chunked}>"
        );

        Self {
            head_dim,
            kv_heads: kv_len / head_dim,
            kernel_name,
            kv_len,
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
        key: &TensorView<T>,
        freq: &TensorView<f32>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        batch_sz: usize,
    ) -> Result<()>
    where
        T: GpuDTypeSupport,
    {
        let key_stride = key.stride()[0];

        let cached_keys_tiled = key_cache.tile_reshape(
            TensorMapSwizzle::None,
            &[
                cache_layer.page_cnt,
                cache_layer.total_cache_layers,
                TOKENS_PER_PAGE,
                self.kv_heads,
                self.head_dim,
            ],
            &[1, 1, 1, self.kv_heads, self.head_dim],
        )?;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                &cached_keys_tiled,
                key,
                &key_stride,
                freq,
                params,
                alloc_map,
                &self.rms_norm_eps,
                &cache_layer.cache_layer
            )
        )
        .grid_y(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.kv_len.div_ceil(2).min(1024)
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for ScatterKeyKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
