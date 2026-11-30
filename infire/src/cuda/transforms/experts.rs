use std::collections::HashSet;

use cuda_jit::{CublasLt, DevicePtr, nvtx_range};
use infire_model_bundle::{DTypeSupport, ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::experts::ExpertsMatmulKernelLauncher;
use crate::cuda::kernels::router::RouterKernelLauncher;
use crate::cuda::kernels::shuffle_for_experts::ShuffleKernelLauncher;
use crate::cuda::kernels::silu::SiluKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

/// Worker count for the per-expert CPU reshape. Bounded to roughly
/// `cores / shards` so that all `shards` per-device loader threads together use
/// about all available cores without heavy oversubscription.
pub(crate) fn par_workers(shards: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    (cores / shards.max(1)).max(1)
}

/// Allocate a buffer of `n_experts` contiguous `chunk_len`-sized chunks (one per
/// expert) and fill it by invoking `fill(expert_idx, chunk)` for every expert,
/// parallelized across up to `workers` scoped threads.
///
/// The buffer is left uninitialized rather than zeroed first: zeroing `bf16`/`f16`
/// (which std does not special-case to `alloc_zeroed`) would memset gigabytes per
/// shard only to immediately overwrite them, costing ~50% of load time. Instead
/// `fill` is the sole writer of every element.
///
/// NOTE: a pinned (`CudaPageLockedVec`) buffer was tried here to speed the H2D
/// copy, but the one-shot `cuMemHostAlloc` of ~1GB per shard is far more
/// expensive than the transfer it saves (load went 35s -> 68s). Pinning only
/// pays off when amortized across many reuses (a small staging ring).
pub(crate) fn par_fill_by_expert<C: Send + Copy>(
    n_experts: usize,
    chunk_len: usize,
    workers: usize,
    fill: impl Fn(usize, &mut [C]) + Sync,
) -> Vec<C> {
    let total = n_experts * chunk_len;
    let mut buf: Vec<C> = Vec::with_capacity(total);

    let workers = workers.clamp(1, n_experts.max(1));
    let experts_per_worker = n_experts.div_ceil(workers);
    let fill = &fill;

    std::thread::scope(|scope| {
        for (group_idx, group) in buf.spare_capacity_mut()[..total]
            .chunks_mut(experts_per_worker * chunk_len)
            .enumerate()
        {
            scope.spawn(move || {
                let base = group_idx * experts_per_worker;
                for (i, chunk) in group.chunks_mut(chunk_len).enumerate() {
                    let chunk = unsafe {
                        &mut *(std::ptr::slice_from_raw_parts_mut(
                            chunk.as_mut_ptr() as *mut C,
                            chunk.len(),
                        ))
                    };
                    fill(base + i, chunk);
                }
            });
        }
    });

    // SAFETY: the worker threads above partition `buf`'s spare capacity into
    // `total / chunk_len` disjoint `chunk_len`-sized chunks covering exactly
    // `0..total`, and each chunk is fully written by `fill` (which must
    // initialize every element of its slice). `thread::scope` joins all workers
    // before we return, so all `total` elements are initialized by this point.
    unsafe { buf.set_len(total) };

    buf
}

struct ExpertsPhase<C: GpuDTypeSupport> {
    layer_idx: usize,
    router: Vec<TensorView<C>>,
    gate_up_proj: Vec<TensorView<C>>,
    down_proj: Vec<TensorView<C>>,

    silu: SiluKernelLauncher<C>,
    expert_matmul: ExpertsMatmulKernelLauncher<C>,
    routing: RouterKernelLauncher<C>,
    shuffle: ShuffleKernelLauncher<C>,

    tp_shards: usize,
    n_experts: usize,
    intermediate_size: usize,

    expert_hs: Vec<TensorView<C>>,
    expert_gate_up: Vec<TensorView<C>>,
    routing_score: Vec<TensorView<C>>,
    expert_selection: Vec<TensorView<u32>>,
    expert_scale: Vec<TensorView<f32>>,
    temp_hs: Vec<TensorView<C>>,

    expert_metadata: Vec<TensorView<u32>>,
    expert_count: Vec<TensorView<u32>>,
    expert_offsets: Vec<TensorView<u32>>,
}

pub struct ExpertsPhaseBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    tp_shards: usize,
    n_experts: usize,
    local_intermediate: usize,

    silu: SiluKernelLauncher<C>,
    expert_matmul: ExpertsMatmulKernelLauncher<C>,
    routing: RouterKernelLauncher<C>,
    shuffle: ShuffleKernelLauncher<C>,

    expert_hs: TensorDescriptor,
    expert_gate_up: TensorDescriptor,
    routing_score: TensorDescriptor,

    expert_selection: TensorDescriptor,
    expert_scale: TensorDescriptor,
    temp_hs: TensorDescriptor,

    expert_metadata: TensorDescriptor,
}

impl<C: GpuDTypeSupport> ExpertsPhaseBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
    ) -> Self {
        let n_experts = cfg.num_local_experts().unwrap();
        let tp_shards = tensor_parallelism.max(1);

        assert_eq!(
            n_experts % tp_shards,
            0,
            "experts must be divisible by tensor parallel shards"
        );

        let hidden_size = cfg.hidden_size;
        let im_size = cfg.intermediate_size;
        let gate_up_size = cfg.llama4_specific.unwrap().intermediate_size_mlp;

        assert_eq!(gate_up_size, 2 * im_size);

        let local_intermediate = im_size.div_ceil(tp_shards);
        let local_gate_up = 2 * local_intermediate;
        let matmul_experts = n_experts;

        Self {
            layer_idx,
            tp_shards,
            n_experts,
            local_intermediate,

            silu: SiluKernelLauncher::new(local_intermediate),
            expert_matmul: ExpertsMatmulKernelLauncher::new(matmul_experts),
            routing: RouterKernelLauncher::new(n_experts),
            shuffle: ShuffleKernelLauncher::new(cfg.hidden_size),

            expert_hs: TensorDescriptor::new("expert_hs", C::DTYPE, [max_batch_size, hidden_size]),
            expert_gate_up: TensorDescriptor::new(
                "expert_gate_up",
                C::DTYPE,
                [max_batch_size, local_gate_up],
            ),
            routing_score: TensorDescriptor::new("routing", C::DTYPE, [max_batch_size, n_experts]),

            expert_selection: TensorDescriptor::new("expert_select", u32::DTYPE, [max_batch_size]),
            expert_scale: TensorDescriptor::new("expert_scale", f32::DTYPE, [max_batch_size]),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, hidden_size]),

            expert_metadata: TensorDescriptor::new("expert_metadata", u32::DTYPE, [2 * n_experts]),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for ExpertsPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([
            &self.silu as &dyn KernelLauncher,
            &self.expert_matmul as &dyn KernelLauncher,
            &self.routing as &dyn KernelLauncher,
            &self.shuffle as &dyn KernelLauncher,
        ])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([
            &self.expert_gate_up,
            &self.expert_hs,
            &self.routing_score,
            &self.expert_selection,
            &self.expert_scale,
            &self.temp_hs,
            &self.expert_metadata,
        ])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for ExpertsPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let cfg = bundle.config();

        let tp = gpu.len();
        assert_eq!(tp, s.tp_shards, "tensor parallel shard count mismatch");

        let size_mlp = cfg.llama4_specific.unwrap().intermediate_size_mlp;
        let n_experts = s.n_experts;

        let name = |suffix: &str| format!("layers.{}.feed_forward.{suffix}", s.layer_idx);

        let gate_up_proj = A::get_prefixed_tensor(
            bundle,
            name("experts.gate_up_proj"),
            &[n_experts, cfg.hidden_size, size_mlp],
        )?;
        let down_proj = A::get_prefixed_tensor(
            bundle,
            name("experts.down_proj"),
            &[n_experts, cfg.intermediate_size, cfg.hidden_size],
        )?;

        let gate_up_proj: &[C] = gate_up_proj.data()?;
        let down_proj: &[C] = down_proj.data()?;

        // Replicate the router weight on every rank so each rank can route its
        // (bit-identical) `temp_hs` locally. Read it from the bundle once here
        // (ModelBundle is !Sync) and upload per shard inside the parallel load.
        let router_tensor =
            A::get_prefixed_tensor(bundle, name("router.weight"), &[n_experts, cfg.hidden_size])?;
        let router_data: &[C] = router_tensor.data()?;

        // Bundle-free locals captured by the per-shard closure.
        let hidden_size = cfg.hidden_size;
        let expert_hs_desc = &s.expert_hs;
        let expert_gate_up_desc = &s.expert_gate_up;
        let routing_score_desc = &s.routing_score;
        let expert_scale_desc = &s.expert_scale;
        let temp_hs_desc = &s.temp_hs;
        let expert_selection_desc = &s.expert_selection;
        let expert_metadata_desc = &s.expert_metadata;

        struct ExpertShard<C: GpuDTypeSupport> {
            gate_up_proj: TensorView<C>,
            down_proj: TensorView<C>,
            router: TensorView<C>,
            expert_hs: TensorView<C>,
            expert_gate_up: TensorView<C>,
            routing_score: TensorView<C>,
            expert_scale: TensorView<f32>,
            temp_hs: TensorView<C>,
            expert_selection: TensorView<u32>,
            expert_metadata: TensorView<u32>,
            expert_count: TensorView<u32>,
            expert_offsets: TensorView<u32>,
        }

        // Load every shard's expert weights concurrently, one thread per GPU.
        let shards = gpu.try_par_map(|shard, gpu| {
            let cublas = CublasLt::new()?;

            let router =
                TensorView::load(gpu.main_stream(), router_data, [n_experts, hidden_size])?;

            let (gate_up_proj_trans, down_proj_trans) = {
                // Tensor-parallel experts: this rank holds an intermediate-dim
                // slice of EVERY expert. gate_up is sliced along its two halves
                // (gate cols [r*itp, (r+1)*itp) and up cols [im+r*itp, ...));
                // down is the contiguous intermediate-row slice.
                let hidden = cfg.hidden_size;
                let im = cfg.intermediate_size;
                let itp = im / tp;
                let gate_up_local = 2 * itp;

                // Reshape this rank's gate/up slice of every expert. This is a
                // large pure-CPU gather (n_experts * hidden * gate_up_local
                // elements), so fill the per-expert chunks in parallel across
                // cores (bounded so all shards together use ~all cores). Each
                // expert writes a disjoint chunk.
                let workers = par_workers(tp);
                let gu_chunk = hidden * gate_up_local;
                let gu_host = par_fill_by_expert(n_experts, gu_chunk, workers, |e, chunk| {
                    let ebase = e * hidden * size_mlp;
                    for h in 0..hidden {
                        let row = ebase + h * size_mlp;
                        let dst = &mut chunk[h * gate_up_local..(h + 1) * gate_up_local];
                        dst[..itp].copy_from_slice(
                            &gate_up_proj[row + shard * itp..row + (shard + 1) * itp],
                        );
                        dst[itp..].copy_from_slice(
                            &gate_up_proj[row + im + shard * itp..row + im + (shard + 1) * itp],
                        );
                    }
                });

                let gate_up_local_tens = TensorView::load(
                    gpu.main_stream(),
                    &gu_host,
                    [n_experts, hidden, gate_up_local],
                )?;
                let gate_up_proj_trans =
                    A::calloc_tensor::<C>(&[n_experts, gate_up_local, hidden], gpu.main_stream())?;
                for i in 0..n_experts {
                    let off = (i * gate_up_local * hidden * size_of::<C>()) as u64;
                    unsafe {
                        cublas.transpose::<C>(
                            gate_up_proj_trans.device_ptr() + off,
                            gate_up_local_tens.device_ptr() + off,
                            hidden,
                            gate_up_local,
                            gate_up_local,
                        )
                    }
                    .call_in(gpu.main_stream())?;
                }

                // Same gather for this rank's intermediate-row slice of every
                // expert's down_proj, filled in parallel across experts.
                let dn_chunk = itp * hidden;
                let dn_host = par_fill_by_expert(n_experts, dn_chunk, workers, |e, chunk| {
                    let start = e * im * hidden + shard * itp * hidden;
                    chunk.copy_from_slice(&down_proj[start..start + dn_chunk]);
                });

                let down_local_tens =
                    TensorView::load(gpu.main_stream(), &dn_host, [n_experts, itp, hidden])?;
                let down_proj_trans =
                    A::calloc_tensor::<C>(&[n_experts, hidden, itp], gpu.main_stream())?;
                for i in 0..n_experts {
                    let off = (i * hidden * itp * size_of::<C>()) as u64;
                    unsafe {
                        cublas.transpose::<C>(
                            down_proj_trans.device_ptr() + off,
                            down_local_tens.device_ptr() + off,
                            itp,
                            hidden,
                            hidden,
                        )
                    }
                    .call_in(gpu.main_stream())?;
                }

                gpu.sync()?;

                (gate_up_proj_trans, down_proj_trans)
            };

            let metadata = gpu.tensors.get_tensor(expert_metadata_desc);
            let (count, offsets) = metadata.split_at_col(n_experts);

            Ok(ExpertShard {
                gate_up_proj: gate_up_proj_trans,
                down_proj: down_proj_trans,
                router,
                expert_hs: gpu.tensors.get_tensor(expert_hs_desc),
                expert_gate_up: gpu.tensors.get_tensor(expert_gate_up_desc),
                routing_score: gpu.tensors.get_tensor(routing_score_desc),
                expert_scale: gpu.tensors.get_tensor(expert_scale_desc),
                temp_hs: gpu.tensors.get_tensor(temp_hs_desc),
                expert_selection: gpu.tensors.get_tensor(expert_selection_desc),
                expert_metadata: metadata,
                expert_count: count,
                expert_offsets: offsets,
            })
        })?;

        let mut gate_up_proj_shards = Vec::with_capacity(tp);
        let mut down_proj_shards = Vec::with_capacity(tp);
        let mut router = Vec::with_capacity(tp);
        let mut expert_hs = Vec::with_capacity(tp);
        let mut expert_gate_up = Vec::with_capacity(tp);
        let mut routing_score = Vec::with_capacity(tp);
        let mut expert_scale = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);
        let mut expert_selection = Vec::with_capacity(tp);
        let mut expert_metadata = Vec::with_capacity(tp);
        let mut expert_count = Vec::with_capacity(tp);
        let mut expert_offsets = Vec::with_capacity(tp);

        for shard in shards {
            gate_up_proj_shards.push(shard.gate_up_proj);
            down_proj_shards.push(shard.down_proj);
            router.push(shard.router);
            expert_hs.push(shard.expert_hs);
            expert_gate_up.push(shard.expert_gate_up);
            routing_score.push(shard.routing_score);
            expert_scale.push(shard.expert_scale);
            temp_hs.push(shard.temp_hs);
            expert_selection.push(shard.expert_selection);
            expert_metadata.push(shard.expert_metadata);
            expert_count.push(shard.expert_count);
            expert_offsets.push(shard.expert_offsets);
        }

        Ok(Box::new(ExpertsPhase {
            layer_idx: s.layer_idx,
            router,
            gate_up_proj: gate_up_proj_shards,
            down_proj: down_proj_shards,

            silu: s.silu,
            expert_matmul: s.expert_matmul,
            routing: s.routing,
            shuffle: s.shuffle,

            tp_shards: s.tp_shards,
            n_experts: s.n_experts,

            routing_score,
            expert_selection,
            expert_scale,
            expert_hs,
            expert_gate_up,
            temp_hs,
            expert_metadata,
            expert_count,
            expert_offsets,

            intermediate_size: s.local_intermediate,
        }))
    }
}

impl<C: GpuDTypeSupport> ExpertsPhase<C> {
    fn split_gate_up(&self, shard: usize) -> (TensorView<C>, TensorView<C>) {
        self.expert_gate_up[shard].split_at_col(self.intermediate_size)
    }

    fn route_and_shuffle(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=experts rank={shard} stage=route"
        ));
        let (_, streams) = ctx.work_streams.split();
        let stream = &streams[0];
        streams.sync(1, 0)?;

        self.expert_metadata[shard].clear(&streams[1])?;

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=experts rank={shard} stage=router_matmul"
            ));
            ctx.kernels.matmul(
                &self.routing_score[shard],
                &self.temp_hs[shard],
                &self.router[shard],
                batch.size,
                stream,
            )?;
        }

        streams.sync(0, 1)?;

        unsafe {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=experts rank={shard} stage=top1_route_shuffle"
            ));
            self.routing.launch(
                &ctx.kernels,
                stream,
                &self.expert_selection[shard],
                &self.expert_scale[shard],
                &self.expert_count[shard],
                &self.expert_offsets[shard],
                &self.routing_score[shard],
                batch.size,
            )?;

            self.shuffle.launch(
                &ctx.kernels,
                stream,
                &self.expert_hs[shard],
                &self.expert_selection[shard],
                &self.expert_offsets[shard],
                &self.temp_hs[shard],
                &self.expert_scale[shard],
                batch.size,
            )?;
        }

        Ok(())
    }

    fn run_local_experts(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch_sz: usize,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=experts rank={shard} stage=local_experts routed={batch_sz}"
        ));
        let (_, streams) = ctx.work_streams.split();
        let stream = &streams[0];

        let n_experts = self.n_experts;

        let expert_count = self.expert_count[shard].slice(0..n_experts);
        let expert_offsets = self.expert_offsets[shard].slice(0..n_experts);

        unsafe {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=experts rank={shard} stage=bf16_gate_up"
            ));
            self.expert_matmul.launch(
                &ctx.kernels,
                stream,
                &self.expert_gate_up[shard],
                &self.expert_hs[shard],
                &self.gate_up_proj[shard],
                &expert_count,
                &expert_offsets,
            )?;
        }

        let (expert_gate, expert_up) = self.split_gate_up(shard);

        unsafe {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=experts rank={shard} stage=bf16_silu"
            ));
            self.silu
                .launch(&ctx.kernels, stream, &expert_gate, &expert_up, batch_sz)?
        }

        unsafe {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=experts rank={shard} stage=bf16_down"
            ));
            self.expert_matmul.launch(
                &ctx.kernels,
                stream,
                &self.expert_hs[shard],
                &expert_gate,
                &self.down_proj[shard],
                &expert_count,
                &expert_offsets,
            )?;
        }

        Ok(())
    }
}

impl<C: GpuDTypeSupport> Transform<C> for ExpertsPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=experts stage=forward routed={}",
            batch.size
        ));
        match ctx {
            CudaContextSet::Single(ctx) => {
                self.route_and_shuffle(0, ctx, batch)?;
                self.run_local_experts(0, ctx, batch.size)?;
                Ok(())
            }
            CudaContextSet::Parallel { contexts, .. } => {
                assert_eq!(
                    contexts.len(),
                    self.tp_shards,
                    "tensor parallel shard count mismatch"
                );

                // Distributed routing: every rank routes + shuffles its own copy
                // of `temp_hs` (bit-identical across ranks, and routing is
                // deterministic), so all ranks independently arrive at the same
                // selection/offsets/shuffled `expert_hs`. This removes the rank-0
                // route followed by NCCL broadcasts of `expert_hs` (full
                // [batch, hidden]), `expert_metadata`, and `expert_selection`.
                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;
                    self.route_and_shuffle(rank, ctx, batch)?;
                }

                // TP-experts: each rank computes a dense partial over ALL
                // experts (sliced intermediate dim). No all-reduce here; the
                // partial in expert_hs is folded into the shared-expert
                // reduction by MoePhase (single all-reduce of hidden_state).
                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;
                    self.run_local_experts(rank, ctx, batch.size)?;

                    let (_, streams) = ctx.work_streams.split();
                    streams[0].record_event(&ctx.expert_route_ready)?;
                }

                Ok(())
            }
        }
    }
}
