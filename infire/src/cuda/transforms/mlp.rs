use std::collections::HashSet;

use cuda_jit::{DevicePtr, NcclComm, Stream, nvtx_range};
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::peer_allreduce::{peer_allreduce_enabled, peer_allreduce_launch};
use crate::cuda::kernels::silu::SiluKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

pub struct MlpPhaseBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    tensor_subpath: &'static str,
    tp_shards: usize,
    intermediate_size: usize,
    full_intermediate: usize,
    defer_reduce: bool,
    /// Kimi dense layer: when the fused peer allreduce+RMSNorm path is active
    /// for the batch, write the down-proj partial into the parity-B residual
    /// and skip the all-reduce (the next layer's input norm reduces).
    fused_peer: bool,

    silu: SiluKernelLauncher<C>,

    gate_up: TensorDescriptor,
    temp_hs: TensorDescriptor,
}

impl<C: GpuDTypeSupport> MlpPhaseBuilder<C> {
    /// The un-sharded intermediate width (Kimi shared expert:
    /// moe_intermediate * n_shared_experts).
    pub(crate) fn full_intermediate(&self) -> usize {
        self.full_intermediate
    }
}

pub(crate) struct MlpPhase<C: GpuDTypeSupport> {
    layer_idx: usize,
    tensor_subpath: &'static str,
    gate_up_proj: Vec<TensorView<C>>,
    down_proj: Vec<TensorView<C>>,

    tp_shards: usize,
    intermediate_size: usize,
    defer_reduce: bool,
    fused_peer: bool,

    silu: SiluKernelLauncher<C>,

    gate_up: Vec<TensorView<C>>,
    temp_hs: Vec<TensorView<C>>,
}

impl<C: GpuDTypeSupport> MlpPhaseBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_subpath: &'static str,
        tensor_parallelism: usize,
        defer_reduce: bool,
    ) -> Self {
        Self::new_with_intermediate(
            cfg,
            max_batch_size,
            layer_idx,
            tensor_subpath,
            tensor_parallelism,
            defer_reduce,
            cfg.intermediate_size,
            "gate_up",
        )
    }

    /// As [`Self::new`], but with an explicit (un-sharded) intermediate size and
    /// a distinct `gate_up` arena buffer name, used for the Kimi-K2 shared
    /// expert (`moe_intermediate_size`), whose gate_up width differs from the
    /// dense `cfg.intermediate_size` and so must not alias the dense buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_intermediate(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_subpath: &'static str,
        tensor_parallelism: usize,
        defer_reduce: bool,
        full_intermediate: usize,
        gate_up_name: &'static str,
    ) -> Self {
        let tp_shards = tensor_parallelism.max(1);

        assert_eq!(
            full_intermediate % tp_shards,
            0,
            "intermediate size must be divisible by tensor parallel shards"
        );

        let intermediate_size = full_intermediate / tp_shards;

        Self {
            layer_idx,
            tensor_subpath,
            tp_shards,
            intermediate_size,
            full_intermediate,
            defer_reduce,
            fused_peer: false,

            silu: SiluKernelLauncher::new(intermediate_size),

            gate_up: TensorDescriptor::new(
                gate_up_name,
                C::DTYPE,
                [max_batch_size, 2 * intermediate_size],
            ),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, cfg.hidden_size]),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for MlpPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([&self.silu as &dyn KernelLauncher])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([&self.gate_up, &self.temp_hs])
    }
}

impl<C: GpuDTypeSupport> MlpPhaseBuilder<C> {
    /// Kimi dense layer: opt into the fused peer allreduce+RMSNorm protocol
    /// (parity-B partial write, no all-reduce) whenever that path is active
    /// for the batch.
    pub fn with_fused_peer(mut self) -> Self {
        self.fused_peer = true;
        self
    }

    /// Build the concrete [`MlpPhase`] (not boxed) so callers such as
    /// [`super::kimi_moe`] can drive `run_shard` directly on a chosen stream.
    pub(crate) fn load_concrete<A: CudaLoader>(
        self,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<MlpPhase<C>> {
        let s = self;
        let cfg = bundle.config();
        let tp = gpu.len();

        assert_eq!(tp, s.tp_shards, "tensor parallel shard count mismatch");

        let name = |suffix: &str| {
            format!(
                "layers.{}.{}.{suffix}.weight",
                s.layer_idx, s.tensor_subpath
            )
        };

        let gate_proj = A::get_prefixed_tensor(
            bundle,
            name("gate_proj"),
            &[s.full_intermediate, cfg.hidden_size],
        )?;
        let up_proj = A::get_prefixed_tensor(
            bundle,
            name("up_proj"),
            &[s.full_intermediate, cfg.hidden_size],
        )?;
        let down_proj = A::get_prefixed_tensor(
            bundle,
            name("down_proj"),
            &[cfg.hidden_size, s.full_intermediate],
        )?;

        let gate_proj: &[C] = gate_proj.data()?;
        let up_proj: &[C] = up_proj.data()?;
        let down_proj: &[C] = down_proj.data()?;

        // Bundle-free locals so the per-shard closure can run on its own thread
        // (ModelBundle is !Sync; the extracted &[C] weight slices are Sync).
        let intermediate_size = s.intermediate_size;
        let hidden_size = cfg.hidden_size;
        let full_intermediate = s.full_intermediate;
        let gate_up_desc = &s.gate_up;
        let temp_hs_desc = &s.temp_hs;

        struct MlpShard<C: GpuDTypeSupport> {
            gate_up_proj: TensorView<C>,
            down_proj: TensorView<C>,
            gate_up: TensorView<C>,
            temp_hs: TensorView<C>,
        }

        // Load every shard's weights concurrently, one thread per GPU.
        let shards = gpu.try_par_map(|shard, gpu| {
            let shard_start = shard * intermediate_size;

            let gate_up_off = shard_start * hidden_size;
            let gate_up_len = intermediate_size * hidden_size;

            // Merge gate and up projections into a single weight matrix so the
            // forward pass issues one matmul instead of two. Rows [0, I) are the
            // gate projection and rows [I, 2I) the up projection, matching the
            // gate/up halves of the `gate_up` output buffer (see split_gate_up).
            let mut gate_up_proj_shard = Vec::with_capacity(2 * gate_up_len);
            gate_up_proj_shard
                .extend_from_slice(&gate_proj[gate_up_off..gate_up_off + gate_up_len]);
            gate_up_proj_shard.extend_from_slice(&up_proj[gate_up_off..gate_up_off + gate_up_len]);

            let gate_up_proj = TensorView::load(
                gpu.main_stream(),
                &gate_up_proj_shard,
                [2 * intermediate_size, hidden_size],
            )?;

            let mut down_proj_shard = Vec::with_capacity(hidden_size * intermediate_size);
            for row in 0..hidden_size {
                let row_start = row * full_intermediate + shard_start;
                down_proj_shard
                    .extend_from_slice(&down_proj[row_start..row_start + intermediate_size]);
            }

            let down_proj_tens = TensorView::load(
                gpu.main_stream(),
                &down_proj_shard,
                [hidden_size, intermediate_size],
            )?;

            Ok(MlpShard {
                gate_up_proj,
                down_proj: down_proj_tens,
                gate_up: gpu.tensors.get_tensor(gate_up_desc),
                temp_hs: gpu.tensors.get_tensor(temp_hs_desc),
            })
        })?;

        let mut gate_up_proj_shards = Vec::with_capacity(tp);
        let mut down_proj_shards = Vec::with_capacity(tp);
        let mut gate_up = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);

        for shard in shards {
            gate_up_proj_shards.push(shard.gate_up_proj);
            down_proj_shards.push(shard.down_proj);
            gate_up.push(shard.gate_up);
            temp_hs.push(shard.temp_hs);
        }

        Ok(MlpPhase {
            layer_idx: s.layer_idx,
            tensor_subpath: s.tensor_subpath,
            gate_up_proj: gate_up_proj_shards,
            down_proj: down_proj_shards,

            tp_shards: s.tp_shards,

            intermediate_size: s.intermediate_size,
            defer_reduce: s.defer_reduce,
            fused_peer: s.fused_peer,

            silu: s.silu,

            gate_up,
            temp_hs,
        })
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for MlpPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        Ok(Box::new((*self).load_concrete::<A>(bundle, gpu)?))
    }
}

impl<C: GpuDTypeSupport> MlpPhase<C> {
    fn split_gate_up(&self, shard: usize) -> (TensorView<C>, TensorView<C>) {
        self.gate_up[shard].split_at_col(self.intermediate_size)
    }

    /// Run one TP shard of the MLP on `stream`. Callers that want the shared
    /// expert to overlap the routed experts (see `KimiMoePhase`) pass a
    /// non-default work stream; the regular MLP path passes `work_streams[0]`.
    pub(crate) fn run_shard(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch_sz: usize,
        add_to_hidden_state: bool,
        stream: &Stream,
    ) -> Result<()> {
        self.run_shard_on(
            shard,
            ctx,
            batch_sz,
            add_to_hidden_state,
            stream,
            &ctx.tensors.hidden_state,
        )
    }

    /// [`Self::run_shard`] with an explicit residual target (`hidden_state_b`
    /// on the fused peer allreduce+RMSNorm path's FFN parity).
    pub(crate) fn run_shard_on(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch_sz: usize,
        add_to_hidden_state: bool,
        stream: &Stream,
        residual: &TensorView<C>,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let transform = self.tensor_subpath;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=mlp path={transform} rank={shard} stage=mlp_shard"
        ));

        let (gate, up) = self.split_gate_up(shard);

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=mlp path={transform} rank={shard} stage=gate_up_proj"
            ));
            ctx.kernels.matmul(
                &self.gate_up[shard],
                &self.temp_hs[shard],
                &self.gate_up_proj[shard],
                batch_sz,
                stream,
            )?;
        }

        {
            let _range = nvtx_range(format_args!(
                "layer={layer} transform=mlp path={transform} rank={shard} stage=silu"
            ));
            self.mlp_activation(stream, &ctx.kernels, &gate, &up, batch_sz)?;
        }

        let _range = nvtx_range(format_args!(
            "layer={layer} transform=mlp path={transform} rank={shard} stage=down_proj"
        ));
        if add_to_hidden_state {
            ctx.kernels
                .matmul_add(residual, &gate, &self.down_proj[shard], batch_sz, stream)?;
        } else {
            ctx.kernels
                .matmul(residual, &gate, &self.down_proj[shard], batch_sz, stream)?;
        }

        Ok(())
    }

    fn mlp_activation(
        &self,
        stream: &Stream,
        kernels: &CudaKernels,
        gate: &TensorView<C>,
        up: &TensorView<C>,
        batch_sz: usize,
    ) -> Result<()> {
        unsafe { self.silu.launch(kernels, stream, gate, up, batch_sz) }
    }

    pub(crate) fn fused_peer(&self) -> bool {
        self.fused_peer
    }

    pub(crate) fn temp_hs_at(&self, shard: usize) -> &TensorView<C> {
        &self.temp_hs[shard]
    }

    pub(crate) fn replace_gate_up_proj(&mut self, gate_up_proj: Vec<TensorView<C>>) {
        assert_eq!(gate_up_proj.len(), self.tp_shards);
        for weight in &gate_up_proj {
            assert_eq!(weight.shape()[0], 2 * self.intermediate_size);
        }
        self.gate_up_proj = gate_up_proj;
    }

    /// Shared-expert tail when the gate_up projection ran fused with another
    /// GEMM (Kimi MoE decode: [gate_up | router] as one matmul): `gate`/`up`
    /// are strided views of the fused output. Same silu + down-proj sequence
    /// as `run_shard_on`, minus the gate_up matmul.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_shard_tail_on(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch_sz: usize,
        add_to_hidden_state: bool,
        stream: &Stream,
        residual: &TensorView<C>,
        gate: &TensorView<C>,
        up: &TensorView<C>,
    ) -> Result<()> {
        self.mlp_activation(stream, &ctx.kernels, gate, up, batch_sz)?;
        if add_to_hidden_state {
            ctx.kernels
                .matmul_add(residual, gate, &self.down_proj[shard], batch_sz, stream)?;
        } else {
            ctx.kernels
                .matmul(residual, gate, &self.down_proj[shard], batch_sz, stream)?;
        }
        Ok(())
    }
}

impl<C: GpuDTypeSupport> Transform<C> for MlpPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let transform = self.tensor_subpath;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=mlp path={transform} stage=forward"
        ));
        match ctx {
            CudaContextSet::Single(ctx) => {
                self.run_shard(0, ctx, batch.size, true, &ctx.work_streams[0])
            }
            set @ CudaContextSet::Parallel {
                contexts,
                ncclcomms,
                ..
            } => {
                assert_eq!(
                    contexts.len(),
                    self.tp_shards,
                    "tensor parallel shard count mismatch"
                );
                assert_eq!(
                    self.down_proj.len(),
                    self.tp_shards,
                    "down_proj shard count mismatch"
                );

                // temp_hs is already replicated on all ranks: post_attn RMSNorm runs
                // identically on each rank (hidden_state was all_reduced after attention).
                // No broadcast needed.

                // When `defer_reduce` is set (shared expert under TP-experts),
                // each rank only writes its partial into hidden_state and the
                // caller (MoePhase) folds the routed-expert partial in and does
                // a single all-reduce, avoiding a second dense all-reduce.
                if self.defer_reduce {
                    // Kimi shared expert: on the fused peer allreduce+RMSNorm
                    // path the partial goes to the parity-B residual.
                    let fused = self.fused_peer
                        && super::peer_ar_rms::fused_peer_ar_for_batch(set, batch).is_some();
                    for (shard, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        if fused {
                            self.run_shard_on(
                                shard,
                                ctx,
                                batch.size,
                                shard == 0,
                                &ctx.work_streams[0],
                                &ctx.tensors.hidden_state_b,
                            )?;
                        } else {
                            self.run_shard(
                                shard,
                                ctx,
                                batch.size,
                                shard == 0,
                                &ctx.work_streams[0],
                            )?;
                        }
                    }

                    return Ok(());
                }

                // Fused peer allreduce+RMSNorm (Kimi dense layer): write the
                // down-proj partial into the parity-B residual; the next
                // layer's input norm performs the cross-rank reduction.
                if self.fused_peer
                    && super::peer_ar_rms::fused_peer_ar_for_batch(set, batch).is_some()
                {
                    for (shard, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        self.run_shard_on(
                            shard,
                            ctx,
                            batch.size,
                            shard == 0,
                            &ctx.work_streams[0],
                            &ctx.tensors.hidden_state_b,
                        )?;
                    }
                    return Ok(());
                }

                let peer_ar = (batch.size <= 256 && peer_allreduce_enabled())
                    .then(|| {
                        set.peer_allreduce(
                            256,
                            contexts[0].tensors.hidden_state.stride()[0],
                            || {
                                contexts
                                    .iter()
                                    .map(|c| c.tensors.hidden_state.device_ptr())
                                    .collect()
                            },
                        )
                    })
                    .flatten();

                for (shard, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;

                    self.run_shard(shard, ctx, batch.size, shard == 0, &ctx.work_streams[0])?;

                    let _range = nvtx_range(format_args!(
                        "layer={layer} transform=mlp path={transform} rank={shard} stage=all_reduce"
                    ));
                    let hidden_state = ctx.tensors.hidden_state.slice(..batch.size);
                    if let Some(peer) = peer_ar {
                        unsafe {
                            peer_allreduce_launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &peer.per_rank[shard],
                                &hidden_state,
                                shard,
                                contexts.len(),
                                batch.size,
                            )?;
                        }
                    }
                }

                if peer_ar.is_none() {
                    let _range = nvtx_range(format_args!(
                        "layer={layer} transform=mlp path={transform} stage=all_reduce"
                    ));
                    let ranks = contexts.iter().zip(ncclcomms.iter()).map(|(ctx, comm)| {
                        (
                            comm,
                            ctx.tensors.hidden_state.slice(..batch.size),
                            ctx.main_stream(),
                        )
                    });
                    if self.fused_peer
                        && crate::arch::kimi_fp8_cache_enabled()
                        && !batch.tp8_large_decode_all_reduce(self.tp_shards)
                    {
                        NcclComm::reduce_sum_broadcast(ranks, 0)?;
                    } else {
                        NcclComm::all_reduce_sum_in_place(ranks)?;
                    }
                }

                Ok(())
            }
        }
    }
}
