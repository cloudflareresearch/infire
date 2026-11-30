//! Kimi-K2 (DeepseekV3-style) decoder layer, built in the same llama4-style
//! builder pattern as [`Llama4LayerBuilder`].
//!
//! Structure per layer:
//! ```text
//! pre_attn  : RMSNorm(input_layernorm)
//! attn      : MLA (compressed latent attention)
//! post_attn : RMSNorm(post_attention_layernorm)
//! ffn       : dense MLP (layers < first_k_dense_replace) OR sparse INT4 MoE
//! ```

use std::collections::HashSet;

use cuda_jit::nvtx_range;
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader, LayerLoader};
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::kimi_mla_attention::KimiMlaAttentionPhaseBuilder;
use crate::cuda::transforms::kimi_moe::KimiMoeBuilder;
use crate::cuda::transforms::mlp::MlpPhaseBuilder;
use crate::cuda::transforms::peer_ar_rms::FusedPeerArRmsBuilder;
use crate::cuda::transforms::rmsnorm::RMSNormBuilder;
use crate::cuda::transforms::{
    TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo, load_phase,
};

/// Input (pre-attention) norm: layer 0 reads the replicated embedding output
/// (plain rmsnorm); later layers' norms carry the previous layer's FFN
/// allreduce (fused, parity-B input) when the peer path is active.
enum PreAttnBuilder<C: GpuDTypeSupport> {
    Plain(RMSNormBuilder<C>),
    Fused(FusedPeerArRmsBuilder<C>),
}

struct KimiK2Layer<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: Box<dyn Transform<C>>,
    attn: Box<dyn Transform<C>>,
    post_attn: Box<dyn Transform<C>>,
    ffn: Box<dyn Transform<C>>,
}

pub struct KimiK2LayerBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    pre_attn: PreAttnBuilder<C>,
    attn: KimiMlaAttentionPhaseBuilder<C>,
    post_attn: FusedPeerArRmsBuilder<C>,
    ffn: KimiFfnBuilder<C>,
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for PreAttnBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        match self {
            Self::Plain(b) => b.required_kernels(),
            Self::Fused(b) => b.required_kernels(),
        }
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        match self {
            Self::Plain(b) => b.required_compute_tensors(),
            Self::Fused(b) => b.required_compute_tensors(),
        }
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for PreAttnBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        match *self {
            Self::Plain(b) => load_phase::<C, A>(b, bundle, gpu),
            Self::Fused(b) => load_phase::<C, A>(b, bundle, gpu),
        }
    }
}

/// Feed-forward variant: the first `first_k_dense_replace` layers use a dense
/// MLP (bf16, reuses [`MlpPhaseBuilder`]); the rest use a sparse MoE block
/// (sigmoid top-k router + bf16 shared expert + int4 routed experts).
enum KimiFfnBuilder<C: GpuDTypeSupport> {
    Dense(Box<MlpPhaseBuilder<C>>),
    Moe(Box<KimiMoeBuilder<C>>),
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for KimiFfnBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        match self {
            Self::Dense(b) => b.required_kernels(),
            Self::Moe(b) => b.required_kernels(),
        }
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        match self {
            Self::Dense(b) => b.required_compute_tensors(),
            Self::Moe(b) => b.required_compute_tensors(),
        }
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for KimiFfnBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        match *self {
            Self::Dense(b) => load_phase::<C, A>(*b, bundle, gpu),
            Self::Moe(b) => load_phase::<C, A>(*b, bundle, gpu),
        }
    }
}

impl<C: GpuDTypeSupport> LayerLoader<C> for KimiK2LayerBuilder<C> {
    fn new<A: CudaLoader>(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
        cache_config: CacheLayerConfig,
    ) -> Box<dyn TransformLoader<C, A>> {
        let kimi = cfg.kimik2_specific.expect("Kimi config required");

        let ffn = if layer_idx < kimi.first_k_dense_replace {
            // Dense MLP: `layers.{i}.mlp.{gate,up,down}_proj.weight` (bf16),
            // sized by `cfg.intermediate_size`. Does its own TP all-reduce
            // unless the fused peer AR+RMSNorm path is active for the batch
            // (then the next layer's input norm reduces).
            KimiFfnBuilder::Dense(Box::new(
                MlpPhaseBuilder::new(
                    cfg,
                    max_batch_size,
                    layer_idx,
                    "mlp",
                    tensor_parallelism,
                    false,
                )
                .with_fused_peer(),
            ))
        } else {
            KimiFfnBuilder::Moe(Box::new(KimiMoeBuilder::new(
                cfg,
                max_batch_size,
                layer_idx,
                tensor_parallelism,
            )))
        };

        Box::new(Self {
            layer_idx,
            pre_attn: if layer_idx == 0 {
                PreAttnBuilder::Plain(RMSNormBuilder::new(
                    cfg,
                    max_batch_size,
                    format!("layers.{layer_idx}.input_layernorm.weight"),
                ))
            } else {
                PreAttnBuilder::Fused(FusedPeerArRmsBuilder::new(
                    cfg,
                    max_batch_size,
                    format!("layers.{layer_idx}.input_layernorm.weight"),
                    true,
                ))
            },
            attn: KimiMlaAttentionPhaseBuilder::new(
                cfg,
                max_batch_size,
                layer_idx,
                tensor_parallelism,
                cache_config,
            ),
            post_attn: FusedPeerArRmsBuilder::new(
                cfg,
                max_batch_size,
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                false,
            ),
            ffn,
        })
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for KimiK2LayerBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::new();
        kernels.extend(self.pre_attn.required_kernels());
        kernels.extend(self.attn.required_kernels());
        kernels.extend(self.post_attn.required_kernels());
        kernels.extend(TransformLoaderInfo::<C>::required_kernels(&self.ffn));
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::new();
        tensors.extend(self.pre_attn.required_compute_tensors());
        tensors.extend(self.attn.required_compute_tensors());
        tensors.extend(self.post_attn.required_compute_tensors());
        tensors.extend(TransformLoaderInfo::<C>::required_compute_tensors(
            &self.ffn,
        ));
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for KimiK2LayerBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        Ok(Box::new(KimiK2Layer {
            layer_idx: s.layer_idx,
            pre_attn: load_phase::<C, A>(s.pre_attn, bundle, gpu)?,
            attn: load_phase::<C, A>(s.attn, bundle, gpu)?,
            post_attn: load_phase::<C, A>(s.post_attn, bundle, gpu)?,
            ffn: load_phase::<C, A>(s.ffn, bundle, gpu)?,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for KimiK2Layer<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=kimi_k2 stage=forward"
        ));

        self.pre_attn.forward(ctx, batch)?;
        {
            let _r = nvtx_range(format_args!("layer={layer} stage=attn"));
            self.attn.forward(ctx, batch)?;
        }
        self.post_attn.forward(ctx, batch)?;
        {
            let _r = nvtx_range(format_args!("layer={layer} stage=ffn"));
            self.ffn.forward(ctx, batch)?;
        }

        Ok(())
    }
}
