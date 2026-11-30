//! Peer allreduce + RMSNorm for the decode path (TP > 1). Small eligible
//! batches use the fused one-shot push variant, larger batches use two-shot
//! pull followed by RMSNorm, and one-round pull remains the fused fallback.
//! Fused variants write the reduced residual into the other parity buffer and
//! the normed output into `temp_hs`.
//!
//! Double-buffered residual protocol (per forward):
//! - attention partials accumulate into parity A (`hidden_state`);
//!   the post-attention norm reduces A -> residual B + `temp_hs`;
//! - the FFN partials accumulate into parity B (`hidden_state_b`);
//!   the NEXT layer's input norm (or the output norm) reduces B -> residual
//!   A + `temp_hs`.
//!
//! Peer inputs are never written in place; collectives alternate parity
//! buffers across the forward pass. A large mixed FP8 batch retains this peer
//! protocol for an eligible continuation prefix and reduces its prompt suffix
//! in place with NCCL before copying it to the opposite residual parity.
//!
//! Falls back to a plain rmsnorm (with the AR done unfused at the producing
//! site) whenever the fused state is unavailable or neither the batch nor its
//! eligible FP8 continuation prefix fits the peer-collective row cap.

use std::collections::HashSet;

use cuda_jit::NcclComm;
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::peer_allreduce::{
    PEER_AR_2SP_MIN_ROWS, PEER_AR_RMS_MAX_ROWS, PeerArRms, peer_allreduce_enabled,
    peer_allreduce_rms_2sp_launch, peer_allreduce_rms_launch, peer_allreduce_rms_push_launch,
};
use crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};
use crate::cuda::{BatchInfo, MlaSplitProfile};

/// The fused allreduce+RMSNorm barrier state when the runtime conditions
/// hold (TP > 1, batch within the peer row cap, peer collectives on), else
/// None. Shared predicate for every site that branches on the fused path so
/// a forward never mixes modes.
pub(crate) fn fused_peer_ar_side<C: GpuDTypeSupport>(
    set: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
    rows: usize,
) -> Option<&PeerArRms> {
    if rows == 0 || rows > PEER_AR_RMS_MAX_ROWS || !peer_allreduce_enabled() {
        return None;
    }
    set.peer_ar_rms(
        || {
            set.iter()
                .map(|c| {
                    use cuda_jit::DevicePtr;
                    c.tensors.hidden_state.device_ptr()
                })
                .collect()
        },
        || {
            set.iter()
                .map(|c| {
                    use cuda_jit::DevicePtr;
                    c.tensors.hidden_state_b.device_ptr()
                })
                .collect()
        },
    )
}

/// A grouped-eligible FP8 continuation prefix keeps decode reduction arithmetic
/// when a large prompt suffix shares the submission. Match group2's eight-row
/// minimum so smaller native fallbacks retain their established NCCL arithmetic.
/// The existing peer row cap and non-Fixed split-profile fallbacks remain intact.
pub(crate) fn mixed_fp8_peer_rows(enabled: bool, batch: BatchInfo) -> Option<usize> {
    let prefix = batch.max_attn.min(batch.size);
    (enabled
        && batch.mla_split_profile == MlaSplitProfile::Fixed
        && batch.size > PEER_AR_RMS_MAX_ROWS
        && (8..=PEER_AR_RMS_MAX_ROWS).contains(&prefix))
    .then_some(prefix)
}

/// All Kimi producers and norm consumers use this same parity predicate.
/// Mixed FP8 forwards defer both segments: peer reduction consumes the prefix,
/// while the norm consumer reduces the prompt suffix with unchanged NCCL math.
pub(crate) fn fused_peer_ar_for_batch<C: GpuDTypeSupport>(
    set: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
    batch: BatchInfo,
) -> Option<&PeerArRms> {
    let rows =
        mixed_fp8_peer_rows(crate::arch::kimi_fp8_cache_enabled(), batch).unwrap_or(batch.size);
    fused_peer_ar_side(set, rows)
}

/// The push-based allreduce+RMSNorm state under the same runtime eligibility
/// conditions as `fused_peer_ar_side`.
pub(crate) fn fused_peer_ar_push_side<C: GpuDTypeSupport>(
    set: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
    rows: usize,
    width: usize,
) -> Option<&crate::cuda::kernels::peer_allreduce::PeerArRmsPush> {
    if rows == 0 || rows > PEER_AR_RMS_MAX_ROWS || !peer_allreduce_enabled() {
        return None;
    }
    set.peer_ar_rms_push(width)
}

pub struct FusedPeerArRmsBuilder<C: GpuDTypeSupport> {
    weight_tensor_name: String,
    hidden_size: usize,
    eps: f32,
    canonical_fp8_continuations: bool,
    /// Read the parity-B partials (post-FFN collective); false reads parity A
    /// (post-attention collective).
    input_b: bool,

    rmsnorm: RMSNormKernelLauncher<C>,
    temp_hs: TensorDescriptor,
}

struct FusedPeerArRms<C: GpuDTypeSupport> {
    weights: Vec<TensorView<C>>,
    temp_hs: Vec<TensorView<C>>,
    rmsnorm: RMSNormKernelLauncher<C>,
    input_b: bool,
    eps: f32,
    canonical_fp8_continuations: bool,
}

impl<C: GpuDTypeSupport> FusedPeerArRmsBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        weight_tensor_name: String,
        input_b: bool,
    ) -> Self {
        Self {
            weight_tensor_name,
            hidden_size: cfg.hidden_size,
            eps: cfg.rms_norm_eps,
            canonical_fp8_continuations: cfg.kimik2_specific.is_some()
                && crate::arch::kimi_fp8_cache_enabled(),
            input_b,
            rmsnorm: RMSNormKernelLauncher::new(cfg.hidden_size, cfg.rms_norm_eps),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, cfg.hidden_size]),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for FusedPeerArRmsBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::from([&self.rmsnorm as &dyn KernelLauncher])
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        HashSet::from([&self.temp_hs])
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for FusedPeerArRmsBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let weight_tensor =
            A::get_prefixed_tensor(bundle, &s.weight_tensor_name, &[s.hidden_size])?;
        let weight_data: &[C] = weight_tensor.data()?;
        let hidden_size = s.hidden_size;
        let temp_hs_desc = &s.temp_hs;

        struct NormShard<C: GpuDTypeSupport> {
            weights: TensorView<C>,
            temp_hs: TensorView<C>,
        }

        let shards = gpu.try_par_map(|_, g| {
            Ok(NormShard {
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

        Ok(Box::new(FusedPeerArRms {
            weights,
            temp_hs,
            rmsnorm: s.rmsnorm,
            input_b: s.input_b,
            eps: s.eps,
            canonical_fp8_continuations: s.canonical_fp8_continuations,
        }))
    }
}

impl<C: GpuDTypeSupport> FusedPeerArRms<C> {
    fn plain(
        &self,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        rank: usize,
        rows: usize,
    ) -> Result<()> {
        unsafe {
            self.rmsnorm.launch(
                &ctx.kernels,
                ctx.main_stream(),
                &self.temp_hs[rank],
                &ctx.tensors.hidden_state,
                &self.weights[rank],
                rows,
            )
        }
    }
}

/// Reduce a peer prefix and an optional NCCL suffix into the opposite residual
/// parity, then normalize both. The suffix retains fixed-root BF16 reduction
/// and standalone RMSNorm; only the prefix consumes the existing decode state.
/// Output preparation can place the final norm in the residual after copying
/// the peer prefix's separate norm scratch, before sampled rows are gathered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_and_norm_peer_prefix<C: GpuDTypeSupport>(
    set: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
    rows: usize,
    peer_rows: usize,
    input_b: bool,
    weights: &[TensorView<C>],
    normed: &[TensorView<C>],
    rmsnorm: &RMSNormKernelLauncher<C>,
    eps: f32,
    prefer_2sp: bool,
    norm_in_residual: bool,
) -> Result<bool> {
    let CudaContextSet::Parallel {
        contexts,
        ncclcomms,
        ..
    } = set
    else {
        return Ok(false);
    };
    let Some(pair) = fused_peer_ar_side(set, peer_rows) else {
        return Ok(false);
    };
    if peer_rows > rows
        || weights.len() != contexts.len()
        || normed.len() != contexts.len()
        || ncclcomms.len() != contexts.len()
        || weights.is_empty()
        || weights.iter().any(|w| w.shape().dim() != 1)
    {
        return Err(crate::InfireError::InvalidExecutionConfig(format!(
            "invalid peer-prefix geometry: rows={rows}, prefix={peer_rows}, ranks={}, weights={}, normed={}",
            contexts.len(),
            weights.len(),
            normed.len()
        )));
    }
    let hidden_size = weights[0].shape()[0];
    let matrix_fits = |view: &TensorView<C>, required_rows| {
        view.shape().dim() == 2
            && view.shape()[0] >= required_rows
            && view.shape()[1] == hidden_size
            && view.stride()[0] == hidden_size
            && view.stride()[1] == 1
    };
    let normed_rows = if norm_in_residual { peer_rows } else { rows };
    if hidden_size == 0
        || contexts.iter().enumerate().any(|(rank, ctx)| {
            weights[rank].shape()[0] != hidden_size
                || weights[rank].stride()[0] != 1
                || !matrix_fits(&ctx.tensors.hidden_state, rows)
                || !matrix_fits(&ctx.tensors.hidden_state_b, rows)
                || !matrix_fits(&normed[rank], normed_rows)
        })
    {
        return Err(crate::InfireError::InvalidExecutionConfig(format!(
            "peer-prefix tensors must cover {rows} residual rows and {normed_rows} normed rows of width {hidden_size}"
        )));
    }
    let use_2sp = prefer_2sp && peer_rows >= PEER_AR_2SP_MIN_ROWS;
    let pushed = if use_2sp {
        None
    } else {
        fused_peer_ar_push_side(set, peer_rows, hidden_size)
    };
    let twosp = use_2sp.then(|| set.peer_ar_2sp()).flatten();

    if peer_rows < rows {
        // Enqueue every suffix collective before any spinning peer kernel.
        // Both parities are valid producer inputs; the opposite parity receives
        // the reduced suffix just as it receives the peer-reduced prefix.
        NcclComm::reduce_sum_broadcast(
            contexts.iter().zip(ncclcomms.iter()).map(|(ctx, comm)| {
                let input = if input_b {
                    &ctx.tensors.hidden_state_b
                } else {
                    &ctx.tensors.hidden_state
                };
                (comm, input.slice(peer_rows..rows), ctx.main_stream())
            }),
            0,
        )?;
    }

    // Launch ALL ranks before local copies, normalization, or a first cuBLASLt
    // call can synchronize a device while another rank has not yet launched.
    for (rank, ctx) in contexts.iter().enumerate() {
        ctx.set_current()?;
        let input = if input_b {
            &ctx.tensors.hidden_state_b
        } else {
            &ctx.tensors.hidden_state
        };
        let residual = if input_b {
            &ctx.tensors.hidden_state
        } else {
            &ctx.tensors.hidden_state_b
        };
        let prefix_residual = residual.slice(..peer_rows);
        let prefix_normed = normed[rank].slice(..peer_rows);
        if let Some(pair2) = twosp {
            let (sync_in, out_ptrs) = if input_b {
                (&pair.b[rank], &pair.a[rank].data_ptrs)
            } else {
                (&pair.a[rank], &pair.b[rank].data_ptrs)
            };
            let sync2 = if input_b {
                &pair2.b[rank]
            } else {
                &pair2.a[rank]
            };
            unsafe {
                peer_allreduce_rms_2sp_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    sync_in,
                    out_ptrs,
                    sync2,
                    &prefix_residual,
                    rank,
                    contexts.len(),
                    peer_rows,
                )?;
            }
        } else if let Some(push_pair) = pushed {
            let sync = if input_b {
                &push_pair.b[rank]
            } else {
                &push_pair.a[rank]
            };
            unsafe {
                peer_allreduce_rms_push_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    sync,
                    input,
                    &prefix_residual,
                    &prefix_normed,
                    &weights[rank],
                    rank,
                    contexts.len(),
                    peer_rows,
                    eps,
                )?;
            }
        } else {
            let sync = if input_b {
                &pair.b[rank]
            } else {
                &pair.a[rank]
            };
            unsafe {
                peer_allreduce_rms_launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    sync,
                    &prefix_residual,
                    &prefix_normed,
                    &weights[rank],
                    rank,
                    contexts.len(),
                    peer_rows,
                    eps,
                )?;
            }
        }
    }

    for (rank, ctx) in contexts.iter().enumerate() {
        ctx.set_current()?;
        let input = if input_b {
            &ctx.tensors.hidden_state_b
        } else {
            &ctx.tensors.hidden_state
        };
        let residual = if input_b {
            &ctx.tensors.hidden_state
        } else {
            &ctx.tensors.hidden_state_b
        };
        if twosp.is_some() {
            unsafe {
                rmsnorm.launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &normed[rank].slice(..peer_rows),
                    &residual.slice(..peer_rows),
                    &weights[rank],
                    peer_rows,
                )?;
            }
        }
        if norm_in_residual {
            normed[rank]
                .slice(..peer_rows)
                .copy_to(&residual.slice(..peer_rows), ctx.main_stream())?;
        }
        if peer_rows < rows {
            let suffix_residual = residual.slice(peer_rows..rows);
            input
                .slice(peer_rows..rows)
                .copy_to(&suffix_residual, ctx.main_stream())?;
            let suffix_normed = if norm_in_residual {
                residual.slice(peer_rows..rows)
            } else {
                normed[rank].slice(peer_rows..rows)
            };
            unsafe {
                rmsnorm.launch(
                    &ctx.kernels,
                    ctx.main_stream(),
                    &suffix_normed,
                    &suffix_residual,
                    &weights[rank],
                    rows - peer_rows,
                )?;
            }
        }
    }
    Ok(true)
}

impl<C: GpuDTypeSupport> Transform<C> for FusedPeerArRms<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let peer_rows =
            mixed_fp8_peer_rows(self.canonical_fp8_continuations, batch).unwrap_or(batch.size);
        if reduce_and_norm_peer_prefix(
            ctx,
            batch.size,
            peer_rows,
            self.input_b,
            &self.weights,
            &self.temp_hs,
            &self.rmsnorm,
            self.eps,
            true,
            false,
        )? {
            return Ok(());
        }
        for (rank, ctx) in ctx.iter().enumerate() {
            ctx.set_current()?;
            self.plain(ctx, rank, batch.size)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;

    #[test]
    #[ignore = "requires eight peer-mapped GPUs; run explicitly with --ignored --test-threads 1"]
    fn fp8_mixed_prefix_reduction_preserves_decode_bits_and_prompt_suffix() {
        if !peer_allreduce_enabled() {
            eprintln!("fp8_mixed_prefix_reduction: skipped (peer allreduce disabled)");
            return;
        }
        const TP: usize = 8;
        const WIDTH: usize = 7168;
        const SUFFIX: usize = 512;
        const MAX_ROWS: usize = PEER_AR_RMS_MAX_ROWS + SUFFIX + 3;
        let guard = bf16::from_bits(0x3f31);
        let eps = 1e-5;
        let rmsnorm = RMSNormKernelLauncher::<bf16>::new(WIDTH, eps);
        let normed_desc = TensorDescriptor::new(
            "temp_hs",
            infire_model_bundle::DType::Bfloat16,
            [MAX_ROWS, WIDTH],
        );
        let compiler = KernelCompiler::new([&rmsnorm as &dyn KernelLauncher])
            .compile()
            .unwrap();
        let mut cfg = crate::test::llama_3_mock_cfg();
        cfg.hidden_size = WIDTH;
        cfg.max_position_embeddings = 128;
        cfg.num_hidden_layers = 1;
        let empty = CudaContextSet::new(
            (0..TP)
                .map(|rank| CudaContext::new(rank).unwrap())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
        .unwrap();
        assert!(empty.peer_collectives(), "test requires peer-mapped GPUs");
        let mut contexts = Vec::new();
        let mut weights = Vec::new();
        let mut normed = Vec::new();
        let mut suffix_reference = Vec::new();
        let mut suffix_normed = Vec::new();
        let weight_host = (0..WIDTH)
            .map(|col| bf16::from_f32(0.5 + (col % 13) as f32 / 16.0))
            .collect::<Vec<_>>();
        for ctx in empty {
            ctx.set_current().unwrap();
            let tensors = CudaComputeTensors::<bf16>::new(
                &ctx,
                &cfg,
                MAX_ROWS,
                256,
                1,
                8,
                false,
                4,
                false,
                HashSet::from([&normed_desc]),
                None,
                false,
            )
            .unwrap();
            weights.push(TensorView::load(ctx.main_stream(), &weight_host, [WIDTH]).unwrap());
            normed.push(tensors.get_tensor(&normed_desc));
            suffix_reference.push(TensorView::calloc(ctx.main_stream(), [SUFFIX, WIDTH]).unwrap());
            suffix_normed.push(TensorView::calloc(ctx.main_stream(), [SUFFIX, WIDTH]).unwrap());
            let kernels = compiler.load_onto_device(ctx.device()).unwrap();
            contexts.push(ctx.with_tensors(tensors).with_kernels(kernels));
        }
        let set = CudaContextSet::new(contexts.into_boxed_slice()).unwrap();
        let CudaContextSet::Parallel {
            contexts,
            ncclcomms,
            ..
        } = &set
        else {
            unreachable!()
        };
        let expect_invalid =
            |rows, prefix, weight_views: &[TensorView<bf16>], normed_views: &[TensorView<bf16>]| {
                let result = reduce_and_norm_peer_prefix(
                    &set,
                    rows,
                    prefix,
                    false,
                    weight_views,
                    normed_views,
                    &rmsnorm,
                    eps,
                    true,
                    false,
                );
                assert!(matches!(
                    result,
                    Err(crate::InfireError::InvalidExecutionConfig(_))
                ));
            };
        expect_invalid(7, 8, &weights, &normed);
        expect_invalid(usize::MAX, 8, &weights, &normed);
        expect_invalid(8, 8, &weights[..TP - 1], &normed);
        expect_invalid(8, 8, &weights, &normed[..TP - 1]);
        expect_invalid(8, 8, &[], &normed);
        let scalar_weights = weights.iter().map(|w| w.get(0)).collect::<Vec<_>>();
        expect_invalid(8, 8, &scalar_weights, &normed);
        let short_normed = normed.iter().map(|v| v.slice(..7)).collect::<Vec<_>>();
        expect_invalid(8, 8, &weights, &short_normed);
        assert!(
            !reduce_and_norm_peer_prefix(&set, 0, 0, false, &[], &[], &rmsnorm, eps, true, false,)
                .unwrap()
        );
        let poison = vec![guard; MAX_ROWS * WIDTH];
        let prefixes = [
            (1, None),
            (2, None),
            (7, None),
            (8, Some(8)),
            (15, Some(15)),
            (16, Some(16)),
            (47, Some(47)),
            (48, Some(48)),
            (64, Some(64)),
            (128, Some(128)),
            (255, Some(255)),
            (256, Some(256)),
        ];
        let mut cases = 0;
        for input_b in [false, true] {
            for norm_in_residual in [false, true] {
                for (prefix, mixed_prefix) in prefixes {
                    let mixed = BatchInfo {
                        size: prefix + SUFFIX,
                        max_attn: prefix,
                        ..Default::default()
                    };
                    assert_eq!(mixed_fp8_peer_rows(true, mixed), mixed_prefix);
                    assert_eq!(mixed_fp8_peer_rows(false, mixed), None);
                    assert_eq!(
                        mixed_fp8_peer_rows(
                            true,
                            BatchInfo {
                                max_attn: 257,
                                ..mixed
                            }
                        ),
                        None
                    );
                    assert_eq!(
                        mixed_fp8_peer_rows(
                            true,
                            BatchInfo {
                                mla_split_profile: MlaSplitProfile::Adaptive,
                                ..mixed
                            }
                        ),
                        None
                    );
                    let inputs = (0..TP)
                        .map(|rank| {
                            let mut values = poison.clone();
                            for row in 0..prefix {
                                for col in 0..WIDTH {
                                    let value =
                                        ((row * 31 + col * 17 + rank * 23) % 97) as i32 - 48;
                                    values[row * WIDTH + col] =
                                        bf16::from_f32(value as f32 / 32.0 + rank as f32 / 512.0);
                                }
                            }
                            for row in 0..SUFFIX {
                                for col in 0..WIDTH {
                                    values[(prefix + row) * WIDTH + col] = bf16::from_f32(
                                        (rank + 1) as f32 / 64.0
                                            + (row % 5) as f32 / 32.0
                                            + (col % 7) as f32 / 128.0,
                                    );
                                }
                            }
                            values
                        })
                        .collect::<Vec<_>>();
                    let expected_prefix = (0..prefix * WIDTH)
                        .map(|index| {
                            bf16::from_f32(inputs.iter().map(|v| v[index].to_f32()).sum::<f32>())
                                .to_bits()
                        })
                        .collect::<Vec<_>>();
                    for (rank, ctx) in contexts.iter().enumerate() {
                        ctx.set_current().unwrap();
                        suffix_reference[rank]
                            .view::<bf16, _>([SUFFIX * WIDTH])
                            .write(
                                ctx.main_stream(),
                                &inputs[rank][prefix * WIDTH..(prefix + SUFFIX) * WIDTH],
                            )
                            .unwrap();
                    }
                    NcclComm::reduce_sum_broadcast(
                        contexts.iter().zip(ncclcomms.iter()).enumerate().map(
                            |(rank, (ctx, comm))| {
                                (
                                    comm,
                                    suffix_reference[rank].slice(..SUFFIX),
                                    ctx.main_stream(),
                                )
                            },
                        ),
                        0,
                    )
                    .unwrap();
                    for (rank, ctx) in contexts.iter().enumerate() {
                        ctx.set_current().unwrap();
                        unsafe {
                            rmsnorm
                                .launch(
                                    &ctx.kernels,
                                    ctx.main_stream(),
                                    &suffix_normed[rank],
                                    &suffix_reference[rank],
                                    &weights[rank],
                                    SUFFIX,
                                )
                                .unwrap();
                        }
                    }
                    let mut pure_norm = Vec::new();
                    for rows in [prefix, prefix + SUFFIX] {
                        for (rank, ctx) in contexts.iter().enumerate() {
                            ctx.set_current().unwrap();
                            let input = if input_b {
                                &ctx.tensors.hidden_state_b
                            } else {
                                &ctx.tensors.hidden_state
                            };
                            let residual = if input_b {
                                &ctx.tensors.hidden_state
                            } else {
                                &ctx.tensors.hidden_state_b
                            };
                            input
                                .view::<bf16, _>([MAX_ROWS * WIDTH])
                                .write(ctx.main_stream(), &inputs[rank])
                                .unwrap();
                            residual
                                .view::<bf16, _>([MAX_ROWS * WIDTH])
                                .write(ctx.main_stream(), &poison)
                                .unwrap();
                            normed[rank]
                                .view::<bf16, _>([MAX_ROWS * WIDTH])
                                .write(ctx.main_stream(), &poison)
                                .unwrap();
                        }
                        assert!(
                            reduce_and_norm_peer_prefix(
                                &set,
                                rows,
                                prefix,
                                input_b,
                                &weights,
                                &normed,
                                &rmsnorm,
                                eps,
                                !norm_in_residual,
                                norm_in_residual,
                            )
                            .unwrap()
                        );
                        for (rank, ctx) in contexts.iter().enumerate() {
                            ctx.set_current().unwrap();
                            let input = if input_b {
                                &ctx.tensors.hidden_state_b
                            } else {
                                &ctx.tensors.hidden_state
                            };
                            let residual = if input_b {
                                &ctx.tensors.hidden_state
                            } else {
                                &ctx.tensors.hidden_state_b
                            };
                            let got_input = input.to_page_locked_vec(ctx.main_stream()).unwrap();
                            let got_residual =
                                residual.to_page_locked_vec(ctx.main_stream()).unwrap();
                            let got_norm =
                                normed[rank].to_page_locked_vec(ctx.main_stream()).unwrap();
                            let reference_suffix = suffix_reference[rank]
                                .to_page_locked_vec(ctx.main_stream())
                                .unwrap();
                            let reference_norm = suffix_normed[rank]
                                .to_page_locked_vec(ctx.main_stream())
                                .unwrap();
                            ctx.main_stream().sync().unwrap();
                            let prefix_norm = got_norm[..prefix * WIDTH]
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>();
                            if rows == prefix {
                                pure_norm.push(prefix_norm.clone());
                            } else {
                                assert_eq!(
                                    prefix_norm, pure_norm[rank],
                                    "prefix={prefix} rank={rank} parity_b={input_b} output={norm_in_residual}"
                                );
                            }
                            assert_eq!(
                                got_input[..prefix * WIDTH]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                inputs[rank][..prefix * WIDTH]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            assert_eq!(
                                got_residual[..prefix * WIDTH]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                if norm_in_residual {
                                    prefix_norm.clone()
                                } else {
                                    expected_prefix.clone()
                                }
                            );
                            if rows > prefix {
                                assert_eq!(
                                    got_input[prefix * WIDTH..rows * WIDTH]
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>(),
                                    reference_suffix
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>()
                                );
                                let expected_residual = if norm_in_residual {
                                    &reference_norm
                                } else {
                                    &reference_suffix
                                };
                                assert_eq!(
                                    got_residual[prefix * WIDTH..rows * WIDTH]
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>(),
                                    expected_residual
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>()
                                );
                                if !norm_in_residual {
                                    assert_eq!(
                                        got_norm[prefix * WIDTH..rows * WIDTH]
                                            .iter()
                                            .map(|v| v.to_bits())
                                            .collect::<Vec<_>>(),
                                        reference_norm
                                            .iter()
                                            .map(|v| v.to_bits())
                                            .collect::<Vec<_>>()
                                    );
                                }
                            }
                            assert!(
                                got_residual[rows * WIDTH..]
                                    .iter()
                                    .all(|v| v.to_bits() == guard.to_bits())
                            );
                            let norm_extent = if norm_in_residual { prefix } else { rows };
                            assert!(
                                got_norm[norm_extent * WIDTH..]
                                    .iter()
                                    .all(|v| v.to_bits() == guard.to_bits())
                            );
                            assert_eq!(
                                got_input[rows * WIDTH..]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                inputs[rank][rows * WIDTH..]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            assert!(got_norm[..prefix * WIDTH].iter().all(|v| v.is_finite()));
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 48);
        println!(
            "fp8_peer_prefix_geometry tp=8 hidden=7168 cases={cases} prefix_bits_equal=true prompt_suffix_bits_equal=true parity_ab=true input_and_output_guards=true output_norm_before_compaction=true eligibility_min_rows=8 native_fallback_small_prefix=true"
        );
    }
}
