use std::marker::PhantomData;

use cuda_jit::{Stream, TensorMapSwizzle, gpu};
use infire_model_bundle::DTypeSupport;

use crate::cuda::kernels::attention::{AttentionKind, ChunkedAttentionConfig};
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::CacheLayerConfig;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::{Result, TOKENS_PER_PAGE};

pub struct ScatterValueKernelLauncher<T> {
    kernel_name: String,

    kv_len: usize,
    head_dim: usize,

    _d: PhantomData<T>,
}

impl<T: DTypeSupport> ScatterValueKernelLauncher<T> {
    pub fn new(
        head_dim: usize,
        kv_len: usize,
        max_position_embeddings: usize,
        attn_kind: AttentionKind,
    ) -> Self {
        let t = T::INFIRE_TYPE;

        let chunked = match attn_kind {
            AttentionKind::Full(cnt) => ChunkedAttentionConfig {
                chunk_size: 0,
                page_count: cnt,
                page_aligment: 1,
            },
            AttentionKind::Chunked(c) => c,
        };

        let kernel_name =
            format!("scatter_value<{t},{kv_len},{max_position_embeddings},{chunked}>");

        Self {
            kernel_name,

            kv_len,
            head_dim,

            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        value_cache: &TensorView<T>,
        value: &TensorView<T>,
        params: &TensorView<PromptParams>,
        alloc_map: &TensorView<u32>,
        cache_layer: CacheLayerConfig,
        batch_sz: usize,
    ) -> Result<()>
    where
        T: GpuDTypeSupport,
    {
        let value_stride = value.stride()[0];
        let kv_heads = self.kv_len / self.head_dim;
        let cached_values_tiled = value_cache.tile_reshape(
            TensorMapSwizzle::None,
            &[
                cache_layer.page_cnt,
                cache_layer.total_cache_layers,
                TOKENS_PER_PAGE,
                kv_heads,
                self.head_dim,
            ],
            &[1, 1, 1, kv_heads, self.head_dim],
        )?;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                &cached_values_tiled,
                value,
                &value_stride,
                params,
                alloc_map,
                &cache_layer.cache_layer
            )
        )
        .grid_y(batch_sz)
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    fn block_x(&self) -> usize {
        self.kv_len.min(1024)
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for ScatterValueKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}
