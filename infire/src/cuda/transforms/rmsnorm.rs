use std::collections::HashSet;

use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

pub struct RMSNormBuilder<C: GpuDTypeSupport> {
    weight_tensor_name: String,

    rmsnorm: RMSNormKernelLauncher<C>,

    temp_hs: TensorDescriptor,

    hidden_size: usize,
}

impl<C: GpuDTypeSupport> RMSNormBuilder<C> {
    pub fn new(cfg: &ModelConfig, max_batch_size: usize, weight_tensor_name: String) -> Self {
        Self {
            weight_tensor_name,
            rmsnorm: RMSNormKernelLauncher::new(cfg.hidden_size, cfg.rms_norm_eps),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, cfg.hidden_size]),
            hidden_size: cfg.hidden_size,
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for RMSNormBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([&self.rmsnorm as &dyn KernelLauncher])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([&self.temp_hs])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for RMSNormBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        // Read the (small) norm weight once (ModelBundle is !Sync), then upload
        // it to every shard concurrently.
        let weight_tensor =
            A::get_prefixed_tensor(bundle, &self.weight_tensor_name, &[self.hidden_size])?;
        let weight_data: &[C] = weight_tensor.data()?;
        let hidden_size = self.hidden_size;
        let temp_hs_desc = &self.temp_hs;

        struct RmsShard<C: GpuDTypeSupport> {
            weights: TensorView<C>,
            temp_hs: TensorView<C>,
        }

        let shards = gpu.try_par_map(|_, g| {
            Ok(RmsShard {
                weights: TensorView::load(g.main_stream(), weight_data, [hidden_size])?,
                temp_hs: g.tensors.get_tensor(temp_hs_desc),
            })
        })?;

        let mut weights = Vec::with_capacity(gpu.len());
        let mut temp_hs = Vec::with_capacity(gpu.len());

        for shard in shards {
            weights.push(shard.weights);
            temp_hs.push(shard.temp_hs);
        }

        Ok(Box::new(RMSNorm {
            rmsnorm: self.rmsnorm,
            weights,
            temp_hs,
        }))
    }
}

struct RMSNorm<C: GpuDTypeSupport> {
    rmsnorm: RMSNormKernelLauncher<C>,
    weights: Vec<TensorView<C>>,
    temp_hs: Vec<TensorView<C>>,
}

impl<C: GpuDTypeSupport> Transform<C> for RMSNorm<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        match ctx {
            CudaContextSet::Single(ctx) => unsafe {
                self.rmsnorm.launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &self.temp_hs[0],
                    &ctx.tensors.hidden_state,
                    &self.weights[0],
                    batch.size,
                )
            },
            CudaContextSet::Parallel { contexts, .. } => {
                assert_eq!(
                    contexts.len(),
                    self.temp_hs.len(),
                    "tensor parallel shard count mismatch"
                );
                assert_eq!(
                    contexts.len(),
                    self.weights.len(),
                    "rmsnorm weight shard count mismatch"
                );

                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;

                    unsafe {
                        self.rmsnorm.launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &self.temp_hs[rank],
                            &ctx.tensors.hidden_state,
                            &self.weights[rank],
                            batch.size,
                        )?;
                    }
                }

                Ok(())
            }
        }
    }
}
