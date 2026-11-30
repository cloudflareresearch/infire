pub(crate) mod cpu_output;
pub(crate) mod embeddings;
pub(crate) mod experts;
pub(crate) mod kimi_k2_layer;
pub(crate) mod kimi_mla_attention;
pub(crate) mod kimi_moe;
pub(crate) mod llama3_layer;
pub(crate) mod llama4_layer;
pub(crate) mod merge_params;
pub(crate) mod mlp;
pub(crate) mod moe;
pub(crate) mod output;
pub(crate) mod peer_ar_rms;
pub(crate) mod peer_reduce_rms;
pub(crate) mod rmsnorm;
pub(crate) mod sample;
pub(crate) mod self_attention;

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use infire_model_bundle::{DType, ModelBundle};

use cuda_jit::{DevicePtr, NcclComm};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::peer_allreduce::{peer_allreduce_enabled, peer_allreduce_launch};
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, Shape, TensorView};

#[derive(Debug, Clone)]
pub struct TensorDescriptor {
    pub name: &'static str,
    pub dtype: DType,
    pub shape: Shape,
}

impl<S: Into<Shape>> From<(&'static str, DType, S)> for TensorDescriptor {
    fn from(value: (&'static str, DType, S)) -> Self {
        Self::new(value.0, value.1, value.2)
    }
}

impl Hash for TensorDescriptor {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl PartialEq for TensorDescriptor {
    fn eq(&self, other: &Self) -> bool {
        if self.name != other.name {
            return false;
        }

        // Equality is keyed on `name` (consistent with `Hash`). Two descriptors
        // sharing a name MUST agree on dtype and shape; a mismatch is a
        // programming error we want to catch loudly at runtime rather than
        // silently treat as (in)equality.
        assert_eq!(
            self.dtype, other.dtype,
            "Tensors with same name and different types {}",
            self.name
        );

        assert_eq!(
            self.shape, other.shape,
            "Tensors with same name and different shapes {}",
            self.name
        );

        true
    }
}

impl Eq for TensorDescriptor {}

impl TensorDescriptor {
    pub fn new<S: Into<Shape>>(name: &'static str, dtype: DType, shape: S) -> Self {
        Self {
            name,
            dtype,
            shape: shape.into(),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.shape.len() * self.dtype.byte_size()
    }
}

pub trait TransformLoaderInfo<C: GpuDTypeSupport>: Send + Sync {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher>;

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor>;
}

pub trait TransformLoader<C: GpuDTypeSupport, A: CudaLoader>:
    TransformLoaderInfo<C> + Send + Sync
{
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>>;
}

pub fn load_phase<C: GpuDTypeSupport, A: CudaLoader>(
    loader: impl TransformLoader<C, A>,
    bundle: &ModelBundle,
    gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
) -> Result<Box<dyn Transform<C>>> {
    Box::new(loader).load(bundle, gpu)
}

pub trait Transform<C: GpuDTypeSupport>: Send {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()>;

    /// Normalize deferred model-body residuals before sparse sampled rows are
    /// gathered. True means the persistent parity-A rows are already normed.
    fn prepare_sampled_output(
        &mut self,
        _ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        _batch: BatchInfo,
    ) -> Result<bool> {
        Ok(false)
    }

    fn finish_output(
        &mut self,
        _ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        _batch: BatchInfo,
        _dst: &mut [u32],
    ) -> Result<bool> {
        Ok(false)
    }

    fn set_penalty_token_histories(&mut self, _histories: &[Option<Vec<u32>>]) {}
}

/// Shared attention-phase epilogue: run each TP shard's attention body, apply
/// the (row-parallel) `o_proj` onto the residual `hidden_state` (rank 0 keeps
/// the residual via `matmul_add`, the others overwrite with their partial),
/// then cross-rank reduce. When `skip_reduce_for_fused_rms` is set, the
/// NCCL all-reduce is skipped and each rank instead signals `ready_for_hs_in`
/// so the following fused peer-reduce+RMSNorm (post_attn) does the sum.
///
/// `body` runs one shard's attention and returns that shard's attention-output
/// tensor (`[batch_size, heads*v_head]`). Shared by `self_attention` (Llama)
/// and `kimi_mla_attention` (Kimi MLA), which differ only in the attention
/// body and the output scratch tensor.
/// `peer_fused` (runtime, Kimi decode path): the following fused
/// allreduce+RMSNorm performs the cross-rank reduction, so this site only
/// writes the partials into parity-A `hidden_state` and skips the AR.
/// `use_fixed_root` selects size-invariant BF16 reduction for Kimi FP8
/// prompt/mixed fallbacks; ordinary attention and large complete decode use
/// one NCCL all-reduce.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_output_project_reduce<C: GpuDTypeSupport>(
    ctx_set: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
    tp_shards: usize,
    skip_reduce_for_fused_rms: bool,
    peer_fused: bool,
    batch_size: usize,
    use_fixed_root: bool,
    o_proj: &[TensorView<C>],
    mut body: impl FnMut(
        usize,
        &CudaContext<CudaComputeTensors<C>, CudaKernels>,
    ) -> Result<TensorView<C>>,
) -> Result<()> {
    match ctx_set {
        CudaContextSet::Single(ctx) => {
            let attn_out = body(0, ctx)?;
            ctx.kernels.matmul_add(
                &ctx.tensors.hidden_state,
                &attn_out,
                &o_proj[0],
                batch_size,
                ctx.main_stream(),
            )?;
            Ok(())
        }
        CudaContextSet::Parallel {
            contexts,
            ncclcomms,
            peer_ar,
            ..
        } => {
            assert_eq!(
                contexts.len(),
                tp_shards,
                "tensor parallel shard count mismatch"
            );
            assert_eq!(o_proj.len(), tp_shards, "o_proj shard count mismatch");

            // Device-side peer allreduce for small (decode) batches, NCCL
            // otherwise. Mirrors the MoE site. Unused when the fused
            // allreduce+RMSNorm consumer reduces instead (peer_fused).
            let peer = (!skip_reduce_for_fused_rms
                && !peer_fused
                && batch_size <= 256
                && peer_allreduce_enabled())
            .then(|| {
                let width = contexts[0].tensors.hidden_state.stride()[0];
                peer_ar
                    .get_or_init(|| {
                        crate::cuda::kernels::peer_allreduce::PeerAllreduce::build(
                            contexts,
                            &contexts
                                .iter()
                                .map(|c| c.tensors.hidden_state.device_ptr())
                                .collect::<Vec<_>>(),
                            256,
                            width,
                        )
                        .ok()
                        .flatten()
                    })
                    .as_ref()
            })
            .flatten();

            for (rank, ctx) in contexts.iter().enumerate() {
                ctx.set_current()?;
                let attn_out = body(rank, ctx)?;
                if rank == 0 {
                    ctx.kernels.matmul_add(
                        &ctx.tensors.hidden_state,
                        &attn_out,
                        &o_proj[rank],
                        batch_size,
                        ctx.main_stream(),
                    )?;
                } else {
                    ctx.kernels.matmul(
                        &ctx.tensors.hidden_state,
                        &attn_out,
                        &o_proj[rank],
                        batch_size,
                        ctx.main_stream(),
                    )?;
                }

                let hidden_state = ctx.tensors.hidden_state.slice(..batch_size);
                if skip_reduce_for_fused_rms {
                    ctx.main_stream().record_event(&ctx.ready_for_hs_in)?;
                } else if peer_fused {
                    // The fused allreduce+RMSNorm consumer (post-attention
                    // norm) reduces the parity-A partials.
                } else if let Some(p) = peer {
                    unsafe {
                        peer_allreduce_launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &p.per_rank[rank],
                            &hidden_state,
                            rank,
                            contexts.len(),
                            batch_size,
                        )?;
                    }
                }
            }

            if !skip_reduce_for_fused_rms && !peer_fused && peer.is_none() {
                let ranks = contexts.iter().zip(ncclcomms.iter()).map(|(ctx, comm)| {
                    (
                        comm,
                        ctx.tensors.hidden_state.slice(..batch_size),
                        ctx.main_stream(),
                    )
                });
                if use_fixed_root {
                    NcclComm::reduce_sum_broadcast(ranks, 0)?;
                } else {
                    NcclComm::all_reduce_sum_in_place(ranks)?;
                }
            }

            Ok(())
        }
    }
}
