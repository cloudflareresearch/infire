use std::collections::HashSet;

use cuda_jit::nvtx_range;
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::attention::AttentionKind;
use crate::cuda::kernels::rope::{KqNormStyle, RopeStyle};
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader, LayerLoader};
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::mlp::MlpPhaseBuilder;
use crate::cuda::transforms::peer_reduce_rms::FusedPostAttentionPeerReduceRmsBuilder;
use crate::cuda::transforms::rmsnorm::RMSNormBuilder;
use crate::cuda::transforms::self_attention::SelfAttentionPhaseBuilder;
use crate::cuda::transforms::{
    TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo, load_phase,
};

struct Llama3Layer<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: Box<dyn Transform<C>>,
    attn: Box<dyn Transform<C>>,
    post_attn: Box<dyn Transform<C>>,
    mlp: Box<dyn Transform<C>>,
}

pub struct LLama3LayerBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: RMSNormBuilder<C>,
    attn: SelfAttentionPhaseBuilder<C>,
    post_attn: FusedPostAttentionPeerReduceRmsBuilder<C>,
    mlp: MlpPhaseBuilder<C>,
}

impl<C: GpuDTypeSupport> LayerLoader<C> for LLama3LayerBuilder<C> {
    fn new<A: CudaLoader>(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
        cache_config: CacheLayerConfig,
    ) -> Box<dyn TransformLoader<C, A>> {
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
                AttentionKind::Full(cache_config.page_cnt),
                cache_config,
                RopeStyle::Neox,
                KqNormStyle::None,
                false,
                tensor_parallelism,
                true,
            ),
            post_attn: FusedPostAttentionPeerReduceRmsBuilder::new(
                cfg,
                max_batch_size,
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                tensor_parallelism,
            ),
            mlp: MlpPhaseBuilder::new(
                cfg,
                max_batch_size,
                layer_idx,
                "mlp",
                tensor_parallelism,
                false,
            ),
        })
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for LLama3LayerBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::new();
        kernels.extend(self.pre_attn.required_kernels());
        kernels.extend(self.attn.required_kernels());
        kernels.extend(self.post_attn.required_kernels());
        kernels.extend(self.mlp.required_kernels());
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::new();
        tensors.extend(self.pre_attn.required_compute_tensors());
        tensors.extend(self.attn.required_compute_tensors());
        tensors.extend(self.post_attn.required_compute_tensors());
        tensors.extend(self.mlp.required_compute_tensors());
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for LLama3LayerBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        Ok(Box::new(Llama3Layer {
            layer_idx: s.layer_idx,
            pre_attn: load_phase::<C, A>(s.pre_attn, bundle, gpu)?,
            attn: load_phase::<C, A>(s.attn, bundle, gpu)?,
            post_attn: load_phase::<C, A>(s.post_attn, bundle, gpu)?,
            mlp: load_phase::<C, A>(s.mlp, bundle, gpu)?,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for Llama3Layer<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!("layer={layer} transform=llama3 stage=forward"));

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama3 stage=pre_attn"
            ));
            self.pre_attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama3 stage=self_attention"
            ));
            self.attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=llama3 stage=post_attn"
            ));
            self.post_attn.forward(ctx, batch)?;
        }

        {
            let _range = nvtx_range(format_args!("layer={layer} transform=llama3 stage=mlp"));
            self.mlp.forward(ctx, batch)?;
        }

        Ok(())
    }
}
