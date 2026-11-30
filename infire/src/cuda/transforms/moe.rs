use std::collections::HashSet;

use cuda_jit::{NcclComm, nvtx_range};
use infire_model_bundle::{DTypeSupport, ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::unshuffle_for_experts::UnshuffleKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::experts::ExpertsPhaseBuilder;
use crate::cuda::transforms::mlp::MlpPhaseBuilder;
use crate::cuda::transforms::{
    TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo, load_phase,
};

struct MoePhase<C: GpuDTypeSupport> {
    layer_idx: usize,
    shared: Box<dyn Transform<C>>,
    experts: Box<dyn Transform<C>>,

    unshuffle: UnshuffleKernelLauncher<C>,

    expert_hs: Vec<TensorView<C>>,
    expert_selection: Vec<TensorView<u32>>,
}

pub struct MoePhaseBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    mlp: MlpPhaseBuilder<C>,
    experts: ExpertsPhaseBuilder<C>,

    unshuffle: UnshuffleKernelLauncher<C>,

    expert_hs: TensorDescriptor,
    expert_selection: TensorDescriptor,
}

impl<C: GpuDTypeSupport> MoePhaseBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
    ) -> Self {
        let hidden_size = cfg.hidden_size;
        Self {
            layer_idx,
            mlp: MlpPhaseBuilder::new(
                cfg,
                max_batch_size,
                layer_idx,
                "feed_forward.shared_expert",
                tensor_parallelism,
                // Under TP-experts the shared MLP defers its all-reduce so it
                // can be fused with the routed-expert reduction.
                true,
            ),
            experts: ExpertsPhaseBuilder::new(cfg, max_batch_size, layer_idx, tensor_parallelism),
            unshuffle: UnshuffleKernelLauncher::new(cfg.hidden_size),

            expert_hs: TensorDescriptor::new("expert_hs", C::DTYPE, [max_batch_size, hidden_size]),
            expert_selection: TensorDescriptor::new("expert_select", u32::DTYPE, [max_batch_size]),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for MoePhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::new();

        kernels.extend(self.mlp.required_kernels());
        kernels.extend(self.experts.required_kernels());

        kernels.insert(&self.unshuffle as &dyn KernelLauncher);
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::new();
        tensors.extend(self.mlp.required_compute_tensors());
        tensors.extend(self.experts.required_compute_tensors());
        tensors.extend([&self.expert_hs, &self.expert_selection]);
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for MoePhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let mut expert_hs = Vec::with_capacity(gpu.len());
        let mut expert_selection = Vec::with_capacity(gpu.len());

        for g in gpu {
            expert_hs.push(g.tensors.get_tensor(&self.expert_hs));
            expert_selection.push(g.tensors.get_tensor(&self.expert_selection));
        }

        Ok(Box::new(MoePhase {
            layer_idx: self.layer_idx,
            shared: load_phase::<C, A>(self.mlp, bundle, gpu)?,
            experts: load_phase::<C, A>(self.experts, bundle, gpu)?,
            unshuffle: self.unshuffle,

            expert_hs,
            expert_selection,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for MoePhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!("layer={layer} transform=moe stage=forward"));
        // Order the routing substream (work_streams[2]) behind temp_hs on the
        // main stream (work_streams[0]) on every rank, since each rank now routes
        // its own temp_hs locally (see ExpertsPhase distributed routing).
        for ctx in ctx.iter() {
            ctx.set_current()?;
            ctx.work_streams.sync(2, 0)?;
        }

        {
            let _range = nvtx_range(format_args!("layer={layer} transform=moe stage=shared_mlp"));
            self.shared.forward(ctx, batch)?;
        }
        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=moe stage=routed_experts"
            ));
            self.experts.forward(ctx, batch)?;
        }

        match ctx {
            CudaContextSet::Single(ctx) => {
                let streams = &ctx.work_streams;
                streams.sync(0, 2)?;

                unsafe {
                    let _range = nvtx_range(format_args!(
                        "layer={layer} transform=moe rank=0 stage=unshuffle"
                    ));
                    self.unshuffle.launch(
                        &ctx.kernels,
                        &streams[0],
                        &ctx.tensors.hidden_state,
                        &self.expert_hs[0],
                        &self.expert_selection[0],
                        batch.size,
                    )?;
                }

                streams.sync(0, 3)?;

                Ok(())
            }
            CudaContextSet::Parallel {
                contexts,
                ncclcomms,
                ..
            } => {
                // Fallback path: expert_hs holds the shuffled expert outputs;
                // unshuffle them additively into hidden_state on every rank
                // (expert_selection from the ExpertsPhase routing).
                //
                // For TP-experts, hidden_state currently holds the (un-reduced)
                // shared-MLP partials and expert_hs holds this rank's routed
                // partial; the unshuffle folds the routed partial into the
                // shared partial and the single all-reduce below sums both
                // across ranks. For EP fallback, expert_hs was already
                // all-reduced in the experts phase.
                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;
                    ctx.main_stream().wait_event(&ctx.expert_route_ready)?;
                    ctx.work_streams.sync(0, 2)?;

                    unsafe {
                        let _range = nvtx_range(format_args!(
                            "layer={layer} transform=moe rank={rank} stage=unshuffle"
                        ));
                        self.unshuffle.launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &ctx.tensors.hidden_state,
                            &self.expert_hs[rank],
                            &self.expert_selection[rank],
                            batch.size,
                        )?;
                    }

                    ctx.work_streams.sync(0, 3)?;
                }

                // Single fused all-reduce: combines residual + shared-expert +
                // routed-expert contributions in one dense reduction (replaces
                // the separate shared and routed all-reduces of the EP path).
                let _range =
                    nvtx_range(format_args!("layer={layer} transform=moe stage=all_reduce"));
                NcclComm::all_reduce_sum_in_place(contexts.iter().zip(ncclcomms.iter()).map(
                    |(ctx, comm)| {
                        (
                            comm,
                            ctx.tensors.hidden_state.slice(..batch.size),
                            ctx.main_stream(),
                        )
                    },
                ))?;

                Ok(())
            }
        }
    }
}
