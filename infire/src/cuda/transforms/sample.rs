use std::collections::HashSet;
use std::marker::PhantomData;

use cuda_jit::{DevicePtr, NcclComm};
use infire_model_bundle::{DTypeSupport, ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::sample::{
    SampleKernelLauncher, SampleMergedKernelLauncher, ScatterSampledTokensKernelLauncher,
    distributed_sample_top_k,
};
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

/// Compute-tensor descriptors backing the distributed (tensor-parallel)
/// sampler. The `*_local` buffers hold each rank's per-shard top-K candidates;
/// the `*_gathered` buffers receive all ranks' candidates on rank 0, laid out
/// `[TP, batch, top_k]`. Both the output (stage 1) and sample (stage 2) phases
/// must construct these identically so they map to the same arena slots.
pub struct DistributedSampleTensors {
    pub top_k: usize,
    pub cand_logits: TensorDescriptor,
    pub cand_indices: TensorDescriptor,
    pub cand_logits_gathered: TensorDescriptor,
    pub cand_indices_gathered: TensorDescriptor,
}

impl DistributedSampleTensors {
    pub fn new<C: GpuDTypeSupport>(
        max_batch_size: usize,
        tp_shards: usize,
        tp_logits_cols: usize,
    ) -> Self {
        let top_k = distributed_sample_top_k(tp_logits_cols);

        Self {
            top_k,
            cand_logits: TensorDescriptor::new(
                "sample_cand_logits",
                C::DTYPE,
                [max_batch_size, top_k],
            ),
            cand_indices: TensorDescriptor::new(
                "sample_cand_indices",
                u32::DTYPE,
                [max_batch_size, top_k],
            ),
            cand_logits_gathered: TensorDescriptor::new(
                "sample_cand_logits_gathered",
                C::DTYPE,
                [tp_shards * max_batch_size, top_k],
            ),
            cand_indices_gathered: TensorDescriptor::new(
                "sample_cand_indices_gathered",
                u32::DTYPE,
                [tp_shards * max_batch_size, top_k],
            ),
        }
    }

    pub fn descriptors(&self) -> [&TensorDescriptor; 4] {
        [
            &self.cand_logits,
            &self.cand_indices,
            &self.cand_logits_gathered,
            &self.cand_indices_gathered,
        ]
    }
}

struct SamplePhase<C: GpuDTypeSupport> {
    // Single-GPU path: dense sort + sample over the full logits.
    sample: SampleKernelLauncher<C>,
    scatter: ScatterSampledTokensKernelLauncher,
    logits: TensorView<C>,

    // Tensor-parallel path: finalize over gathered per-rank candidates.
    merged: Option<SampleMergedKernelLauncher<C>>,
    cand_logits_gathered: Option<TensorView<C>>,
    cand_indices_gathered: Option<TensorView<u32>>,
}

pub struct SamplePhaseBuilder<C: GpuDTypeSupport> {
    sample: SampleKernelLauncher<C>,
    scatter: ScatterSampledTokensKernelLauncher,

    logits: TensorDescriptor,

    merged: Option<SampleMergedKernelLauncher<C>>,
    cand: Option<DistributedSampleTensors>,

    _p: PhantomData<C>,
}

impl<C: GpuDTypeSupport> SamplePhaseBuilder<C> {
    pub fn new(cfg: &ModelConfig, max_sample_slots: usize, tp_shards: usize) -> Self {
        let tp_shards = tp_shards.max(1);
        let tp_logits_cols = cfg.vocab_size.div_ceil(tp_shards);

        let sample = SampleKernelLauncher::new(cfg.vocab_size, tp_logits_cols);
        let scatter = ScatterSampledTokensKernelLauncher::new();

        let (merged, cand) = if tp_shards > 1 {
            let cand =
                DistributedSampleTensors::new::<C>(max_sample_slots, tp_shards, tp_logits_cols);
            let merged = SampleMergedKernelLauncher::new(tp_shards, cand.top_k);
            (Some(merged), Some(cand))
        } else {
            (None, None)
        };

        Self {
            sample,
            scatter,
            logits: TensorDescriptor::new(
                "logits",
                C::DTYPE,
                [max_sample_slots, tp_logits_cols * tp_shards],
            ),
            merged,
            cand,
            _p: PhantomData,
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for SamplePhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::from([&self.scatter as &dyn KernelLauncher]);
        match &self.merged {
            Some(merged) => {
                kernels.insert(merged as &dyn KernelLauncher);
            }
            None => {
                kernels.insert(&self.sample as &dyn KernelLauncher);
            }
        }
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::from([&self.logits]);
        if let Some(cand) = &self.cand {
            tensors.extend(cand.descriptors());
        }
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for SamplePhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        _bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let ctx0 = &gpu[0];

        let (cand_logits_gathered, cand_indices_gathered) = match &self.cand {
            Some(cand) => (
                Some(ctx0.tensors.get_tensor(&cand.cand_logits_gathered)),
                Some(ctx0.tensors.get_tensor(&cand.cand_indices_gathered)),
            ),
            None => (None, None),
        };

        Ok(Box::new(SamplePhase {
            sample: self.sample,
            scatter: self.scatter,
            logits: ctx0.tensors.get_tensor(&self.logits),
            merged: self.merged,
            cand_logits_gathered,
            cand_indices_gathered,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for SamplePhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let ctx0 = &ctx[0];
        let tensors = &ctx0.tensors;
        let params = if batch.compact_sampled_rows {
            &tensors.compact_params
        } else {
            &tensors.params[batch.batch_slot]
        };
        let tokens = if batch.compact_sampled_rows {
            &tensors.compact_tokens
        } else {
            &tensors.tokens
        };

        match &self.merged {
            // Tensor-parallel: finalize sampling over the gathered per-rank
            // candidate lists (no full-logits gather needed).
            Some(merged) => {
                ctx0.set_current()?;

                unsafe {
                    merged.launch(
                        &ctx0.kernels,
                        ctx0.main_stream(),
                        tokens,
                        self.cand_logits_gathered.as_ref().unwrap(),
                        self.cand_indices_gathered.as_ref().unwrap(),
                        params,
                        batch.max_sample,
                    )?;
                }

                if let set @ CudaContextSet::Parallel {
                    contexts,
                    ncclcomms,
                    ..
                } = ctx
                {
                    // The cached peer-broadcast pointer table is bound to the
                    // persistent token allocation. Sparse output uses a distinct
                    // compact allocation, so broadcast that scratch with NCCL
                    // rather than reusing a pointer table for the wrong buffer.
                    let peer = (!batch.compact_sampled_rows
                        && crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled())
                    .then(|| {
                        set.peer_broadcast(|| {
                            contexts
                                .iter()
                                .map(|c| c.tensors.tokens.device_ptr())
                                .collect()
                        })
                    })
                    .flatten();
                    if let Some(peer) = peer {
                        for (rank, ctx) in contexts.iter().enumerate() {
                            ctx.set_current()?;
                            let tokens = ctx.tensors.tokens.slice(..batch.max_sample);
                            unsafe {
                                peer.launch(
                                    &ctx.kernels,
                                    ctx.main_stream(),
                                    &tokens,
                                    rank,
                                    batch.max_sample,
                                )?;
                            }
                        }
                    } else {
                        NcclComm::group_start()?;
                        for (ctx, comm) in contexts.iter().zip(ncclcomms.iter()) {
                            ctx.set_current()?;
                            let tokens = if batch.compact_sampled_rows {
                                ctx.tensors.compact_tokens.slice(..batch.max_sample)
                            } else {
                                ctx.tensors.tokens.slice(..batch.max_sample)
                            };
                            comm.broadcast(&tokens, 0, ctx.main_stream())?;
                        }
                        NcclComm::group_end()?;
                    }
                }
            }
            // Single GPU: dense sort + sample over the full logits.
            None => unsafe {
                self.sample.launch(
                    &ctx0.kernels,
                    ctx0.main_stream(),
                    tokens,
                    &self.logits,
                    params,
                    &tensors.frequencies,
                    batch.max_sample,
                )?;
            },
        }

        // Sampling executes on rank 0. Scatter updates every rank's persistent
        // token field; for identity-dense rows this is the original in-place
        // identity fast path, while sparse rows read disjoint compact tokens.
        for ctx in ctx {
            ctx.set_current()?;
            let sampled_tokens = if batch.compact_sampled_rows {
                &ctx.tensors.compact_tokens
            } else {
                &ctx.tensors.tokens
            };
            unsafe {
                self.scatter.launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &ctx.tensors.params[batch.batch_slot],
                    &ctx.tensors.tokens,
                    sampled_tokens,
                    &ctx.tensors.sample_slots[batch.batch_slot],
                    batch.max_sample,
                )?;
            }
        }

        Ok(())
    }
}
