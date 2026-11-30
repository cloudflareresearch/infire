use std::collections::HashSet;

use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::gather_embeddings::GatherEmbeddingsKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

struct EmbeddingPhase<C: GpuDTypeSupport> {
    gather_embeddings: GatherEmbeddingsKernelLauncher<C>,
    token_embeddings: Vec<TensorView<C>>,
}

pub struct EmbeddingPhaseBuilder<C: GpuDTypeSupport> {
    gather_embeddings: GatherEmbeddingsKernelLauncher<C>,

    hidden_size: usize,
    vocab_size: usize,
}

impl<C: GpuDTypeSupport> EmbeddingPhaseBuilder<C> {
    pub fn new(cfg: &ModelConfig, count_frequencies: bool) -> Self {
        let hidden_size = cfg.hidden_size;
        let vocab_size = cfg.vocab_size;

        Self {
            gather_embeddings: GatherEmbeddingsKernelLauncher::new(
                hidden_size,
                vocab_size,
                count_frequencies,
            ),
            hidden_size,
            vocab_size,
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for EmbeddingPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([&self.gather_embeddings as &dyn KernelLauncher])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::new()
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for EmbeddingPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let mut token_embeddings = Vec::with_capacity(gpu.len());

        for g in gpu {
            g.set_current()?;

            token_embeddings.push(A::load_tensor::<_, C>(
                bundle,
                "embed_tokens.weight",
                &[self.vocab_size, self.hidden_size],
                g.main_stream(),
            )?);
        }

        Ok(Box::new(EmbeddingPhase {
            gather_embeddings: self.gather_embeddings,
            token_embeddings,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for EmbeddingPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        match ctx {
            CudaContextSet::Single(ctx) => {
                let (kernels, tensors) = (&ctx.kernels, &ctx.tensors);
                let hidden_state = &tensors.hidden_state;
                let params = &tensors.params[batch.batch_slot];
                let frequencies = &tensors.frequencies;

                unsafe {
                    self.gather_embeddings.launch(
                        kernels,
                        ctx.main_stream(),
                        hidden_state,
                        &self.token_embeddings[0],
                        params,
                        frequencies,
                        batch.size,
                    )
                }
            }
            CudaContextSet::Parallel { contexts, .. } => {
                assert_eq!(
                    contexts.len(),
                    self.token_embeddings.len(),
                    "embedding shard count mismatch"
                );

                for (rank, ctx) in contexts.iter().enumerate() {
                    let (kernels, tensors) = (&ctx.kernels, &ctx.tensors);
                    let hidden_state = &tensors.hidden_state;
                    let params = &tensors.params[batch.batch_slot];
                    let frequencies = &tensors.frequencies;

                    unsafe {
                        self.gather_embeddings.launch(
                            kernels,
                            ctx.main_stream(),
                            hidden_state,
                            &self.token_embeddings[rank],
                            params,
                            frequencies,
                            batch.size,
                        )?;
                    }
                }

                Ok(())
            }
        }
    }
}
