use std::collections::HashSet;

use infire_model_bundle::ModelBundle;

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::merge_params::{
    MergeParamsKernelLauncher, MergeParamsPrefillKernelLauncher,
};
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

pub struct MergeParamsPhaseBuilder {
    merge_params: MergeParamsKernelLauncher,
    merge_params_prefill: MergeParamsPrefillKernelLauncher,
    /// Anchors the dense decode GEMV (`gemv_decode_bf16`) into the compiled
    /// module: `CudaKernels::do_matmul` dispatches to it at decode-sized
    /// batches, and this phase is the one loader present on every pipeline
    /// stage regardless of model family.
    gemv: crate::cuda::kernels::gemv::GemvDecodeKernelLauncher,
}

struct MergeParamsPhase {
    merge_params: MergeParamsKernelLauncher,
    merge_params_prefill: MergeParamsPrefillKernelLauncher,
}

impl MergeParamsPhaseBuilder {
    pub fn new(max_position_embeddings: usize) -> Self {
        Self {
            merge_params: MergeParamsKernelLauncher::new(max_position_embeddings),
            merge_params_prefill: MergeParamsPrefillKernelLauncher::new(max_position_embeddings),
            gemv: crate::cuda::kernels::gemv::GemvDecodeKernelLauncher::new(),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for MergeParamsPhaseBuilder {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([
            &self.merge_params as &dyn KernelLauncher,
            &self.merge_params_prefill as &dyn KernelLauncher,
            &self.gemv as &dyn KernelLauncher,
        ])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for MergeParamsPhaseBuilder {
    fn load(
        self: Box<Self>,
        _bundle: &ModelBundle,
        _gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        Ok(Box::new(MergeParamsPhase {
            merge_params: self.merge_params,
            merge_params_prefill: self.merge_params_prefill,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for MergeParamsPhase {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let slot = batch.batch_slot;

        for ctx in ctx {
            let streams = &ctx.work_streams;

            let is_capturing = streams[0].is_capturing()?;

            if is_capturing {
                streams[0].wait_event_external(&ctx.params_ready)?;
            } else {
                streams[0].wait_event(&ctx.params_ready)?;
            }

            if batch.prefill_groups > 0 {
                let p = batch.prefill_groups;
                streams.sync(1, 0)?;
                ctx.tensors.prefill_params_in[slot]
                    .slice(..p)
                    .copy_to(&ctx.tensors.prefill_params[slot].slice(..p), &streams[1])?;
            }

            unsafe {
                if batch.max_attn > 0 {
                    self.merge_params.launch(
                        &ctx.kernels,
                        &streams[0],
                        &ctx.tensors.params[slot],
                        &ctx.tensors.params[batch.prev_slot],
                        &ctx.tensors.params_in[slot],
                        &ctx.tensors.alloc_map,
                        batch.max_attn,
                        batch.relay_tokens,
                    )?;
                }
                if batch.max_attn < batch.size {
                    self.merge_params_prefill.launch(
                        &ctx.kernels,
                        &streams[0],
                        &ctx.tensors.params[slot].slice(batch.max_attn..batch.size),
                        &ctx.tensors.params_in[slot].slice(batch.max_attn..batch.size),
                        &ctx.tensors.alloc_map,
                        batch.size - batch.max_attn,
                    )?;
                }
            }

            if batch.prefill_groups > 0 {
                streams.sync(0, 1)?;
            }

            if is_capturing {
                streams[0].record_event_external(&ctx.ready_for_params)?;
            } else {
                streams[0].record_event(&ctx.ready_for_params)?;
            }
        }

        Ok(())
    }
}
