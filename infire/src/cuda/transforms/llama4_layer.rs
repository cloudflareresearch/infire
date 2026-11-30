use std::collections::HashSet;

use cuda_jit::nvtx_range;
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::attention::{AttentionKind, ChunkedAttentionConfig};
use crate::cuda::kernels::rope::{KqNormStyle, RopeStyle};
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader, LayerLoader};
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::moe::MoePhaseBuilder;
use crate::cuda::transforms::rmsnorm::RMSNormBuilder;
use crate::cuda::transforms::self_attention::SelfAttentionPhaseBuilder;
use crate::cuda::transforms::{
    TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo, load_phase,
};

struct Llama4Layer<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: Box<dyn Transform<C>>,
    attn: Box<dyn Transform<C>>,
    post_attn: Box<dyn Transform<C>>,
    moe: Box<dyn Transform<C>>,
}

pub struct Llama4LayerBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: RMSNormBuilder<C>,
    attn: SelfAttentionPhaseBuilder<C>,
    post_attn: RMSNormBuilder<C>,
    moe: MoePhaseBuilder<C>,
}

impl<C: GpuDTypeSupport> LayerLoader<C> for Llama4LayerBuilder<C> {
    fn new<A: CudaLoader>(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
        cache_config: CacheLayerConfig,
    ) -> Box<dyn TransformLoader<C, A>> {
        let nope_interval = cfg.nope_layer_interval().unwrap();
        let use_rope = !(layer_idx + 1).is_multiple_of(nope_interval);
        let attn_chunk = cfg.llama4_specific.unwrap().attention_chunk_size;
        let full_layers = cache_config.total_cache_layers / nope_interval;

        let cache_config = if use_rope {
            CacheLayerConfig {
                cache_layer: cache_config.cache_layer / nope_interval * (nope_interval - 1)
                    + cache_config.cache_layer % nope_interval
                    + full_layers,
                total_cache_layers: cache_config.total_cache_layers,
                page_cnt: cache_config.page_cnt / nope_interval,
                enable_native_prefill: cache_config.enable_native_prefill,
            }
        } else {
            // TODO: avoid this ugly hack for cache size calculation
            CacheLayerConfig {
                cache_layer: cache_config.cache_layer / nope_interval,
                total_cache_layers: full_layers,
                page_cnt: cache_config.page_cnt,
                enable_native_prefill: cache_config.enable_native_prefill,
            }
        };

        Box::new(Self {
            layer_idx,
            pre_attn: RMSNormBuilder::new(
                cfg,
                max_batch_size,
                format!("layers.{layer_idx}.input_layernorm.weight"),
            ),
            attn: SelfAttentionPhaseBuilder::new(
                cfg,
                max_batch_size,
                layer_idx,
                if use_rope {
                    AttentionKind::Chunked(ChunkedAttentionConfig {
                        chunk_size: attn_chunk,
                        page_count: cache_config.page_cnt,
                        page_aligment: nope_interval,
                    })
                } else {
                    AttentionKind::Full(cache_config.page_cnt)
                },
                cache_config,
                if use_rope {
                    RopeStyle::Regular
                } else {
                    RopeStyle::None
                },
                if cfg.use_qk_norm() && use_rope {
                    KqNormStyle::WithRmsNormEps(cfg.rms_norm_eps)
                } else {
                    KqNormStyle::None
                },
                true,
                tensor_parallelism,
                false,
            ),
            post_attn: RMSNormBuilder::new(
                cfg,
                max_batch_size,
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
            ),
            moe: MoePhaseBuilder::new(cfg, max_batch_size, layer_idx, tensor_parallelism),
        })
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for Llama4LayerBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::new();
        kernels.extend(self.pre_attn.required_kernels());
        kernels.extend(self.attn.required_kernels());
        kernels.extend(self.post_attn.required_kernels());
        kernels.extend(self.moe.required_kernels());
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::new();
        tensors.extend(self.pre_attn.required_compute_tensors());
        tensors.extend(self.attn.required_compute_tensors());
        tensors.extend(self.post_attn.required_compute_tensors());
        tensors.extend(self.moe.required_compute_tensors());
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for Llama4LayerBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        Ok(Box::new(Llama4Layer {
            layer_idx: s.layer_idx,
            pre_attn: load_phase::<C, A>(s.pre_attn, bundle, gpu)?,
            attn: load_phase::<C, A>(s.attn, bundle, gpu)?,
            post_attn: load_phase::<C, A>(s.post_attn, bundle, gpu)?,
            moe: load_phase::<C, A>(s.moe, bundle, gpu)?,
        }))
    }
}
impl<C: GpuDTypeSupport> Transform<C> for Llama4Layer<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!("layer={layer} transform=llama4 stage=forward"));

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama4 stage=pre_attn"
            ));
            self.pre_attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama4 stage=self_attention"
            ));
            self.attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama4 stage=post_attn"
            ));
            self.post_attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!("layer={layer} transform=llama4 stage=moe"));
            self.moe.forward(ctx, batch)?;
        }

        Ok(())
    }
}
