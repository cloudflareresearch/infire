use std::collections::HashSet;

use cuda_jit::{DevicePtr, NcclComm};
use infire_model_bundle::{ModelBundle, ModelConfig};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::rmsnorm::RMSNormKernelLauncher;
use crate::cuda::kernels::sample::SampleTopKKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::sample::DistributedSampleTensors;
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};

struct OutputPhase<C: GpuDTypeSupport> {
    norm_weights: Vec<TensorView<C>>,
    temp_hs: Vec<TensorView<C>>,

    lm_head: Vec<TensorView<C>>,
    logits: Vec<TensorView<C>>,

    rms_norm: RMSNormKernelLauncher<C>,
    eps: f32,
    canonical_fp8_continuations: bool,

    // PP>1: hidden_state only on rank 0 from pipeline copy, needs broadcast
    needs_hidden_state_broadcast: bool,

    // TP>1: distributed sampler stage 1 (per-rank top-K extraction + gather).
    topk: Option<SampleTopKKernelLauncher<C>>,
    cand_logits: Vec<TensorView<C>>,
    cand_indices: Vec<TensorView<u32>>,
    cand_logits_gathered: Vec<TensorView<C>>,
    cand_indices_gathered: Vec<TensorView<u32>>,
}

pub struct OutputPhaseBuilder<C: GpuDTypeSupport> {
    rms_norm: RMSNormKernelLauncher<C>,
    hidden_size: usize,
    eps: f32,
    canonical_fp8_continuations: bool,

    tp_shards: usize,
    tp_logits_cols: usize,
    pipeline_parallelism: usize,

    logits: TensorDescriptor,
    temp_hs: TensorDescriptor,

    topk: Option<SampleTopKKernelLauncher<C>>,
    cand: Option<DistributedSampleTensors>,
}

impl<C: GpuDTypeSupport> OutputPhaseBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_sample_slots: usize,
        tp_shards: usize,
        pipeline_parallelism: usize,
    ) -> Self {
        let tp_shards = tp_shards.max(1);
        let tp_logits_cols = cfg.vocab_size.div_ceil(tp_shards);

        let (topk, cand) = if tp_shards > 1 {
            let cand =
                DistributedSampleTensors::new::<C>(max_sample_slots, tp_shards, tp_logits_cols);
            let topk = SampleTopKKernelLauncher::new(cfg.vocab_size, tp_logits_cols, cand.top_k);
            (Some(topk), Some(cand))
        } else {
            (None, None)
        };

        Self {
            rms_norm: RMSNormKernelLauncher::new(cfg.hidden_size, cfg.rms_norm_eps),
            hidden_size: cfg.hidden_size,
            eps: cfg.rms_norm_eps,
            canonical_fp8_continuations: cfg.kimik2_specific.is_some()
                && crate::arch::kimi_fp8_cache_enabled(),
            tp_shards,
            tp_logits_cols,
            pipeline_parallelism,
            logits: TensorDescriptor::new(
                "logits",
                C::DTYPE,
                [max_sample_slots, tp_logits_cols * tp_shards],
            ),
            // Dedicated scratch for the fused allreduce+RMSNorm normed output
            // (the shared `temp_hs` arena is sized by max_batch_size, not
            // max_tasks, and descriptor shapes must agree per name).
            temp_hs: TensorDescriptor::new(
                "output_norm_hs",
                C::DTYPE,
                [max_sample_slots, cfg.hidden_size],
            ),
            topk,
            cand,
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for OutputPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = HashSet::from([&self.rms_norm as &dyn KernelLauncher]);
        if let Some(topk) = &self.topk {
            kernels.insert(topk as &dyn KernelLauncher);
        }
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = HashSet::from([&self.logits, &self.temp_hs]);
        if let Some(cand) = &self.cand {
            tensors.extend(cand.descriptors());
        }
        tensors
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for OutputPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let cfg = bundle.config();

        let tp = gpu.len();
        assert_eq!(tp, self.tp_shards, "tensor parallel shard count mismatch");

        let norm_tensor = A::get_prefixed_tensor(bundle, "norm.weight", &[self.hidden_size])?;
        let norm_data: Vec<C> = norm_tensor.data::<C>()?.to_vec();

        let col_per_shard = self.tp_logits_cols;

        let lm_head_tensor = bundle
            .get_checked_tensor(A::lm_head_tensor(cfg), &[cfg.vocab_size, cfg.hidden_size])?;

        let mut norm_weights = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);
        let mut lm_head = Vec::with_capacity(tp);
        let mut logits = Vec::with_capacity(tp);
        let mut cand_logits = Vec::with_capacity(tp);
        let mut cand_indices = Vec::with_capacity(tp);
        let mut cand_logits_gathered = Vec::with_capacity(tp);
        let mut cand_indices_gathered = Vec::with_capacity(tp);
        for (shard, g) in gpu.iter().enumerate() {
            g.set_current()?;

            norm_weights.push(TensorView::load(
                g.main_stream(),
                &norm_data,
                [self.hidden_size],
            )?);

            let col_offset = shard * col_per_shard;
            let shard_cols = cfg.vocab_size.saturating_sub(col_offset).min(col_per_shard);

            let shard_data = &lm_head_tensor.data()?
                [col_offset * cfg.hidden_size..(col_offset + shard_cols) * cfg.hidden_size];

            lm_head.push(TensorView::load(
                g.main_stream(),
                shard_data,
                [shard_cols, cfg.hidden_size],
            )?);

            logits.push(g.tensors.get_tensor(&self.logits));
            temp_hs.push(g.tensors.get_tensor(&self.temp_hs));

            if let Some(cand) = &self.cand {
                cand_logits.push(g.tensors.get_tensor(&cand.cand_logits));
                cand_indices.push(g.tensors.get_tensor(&cand.cand_indices));
                cand_logits_gathered.push(g.tensors.get_tensor(&cand.cand_logits_gathered));
                cand_indices_gathered.push(g.tensors.get_tensor(&cand.cand_indices_gathered));
            }
        }

        Ok(Box::new(OutputPhase {
            norm_weights,
            temp_hs,
            lm_head,
            logits,
            rms_norm: self.rms_norm,
            eps: self.eps,
            canonical_fp8_continuations: self.canonical_fp8_continuations,
            needs_hidden_state_broadcast: self.pipeline_parallelism > 1,
            topk: self.topk,
            cand_logits,
            cand_indices,
            cand_logits_gathered,
            cand_indices_gathered,
        }))
    }
}

impl<C: GpuDTypeSupport> Transform<C> for OutputPhase<C> {
    fn prepare_sampled_output(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<bool> {
        let Some(peer_rows) =
            super::peer_ar_rms::mixed_fp8_peer_rows(self.canonical_fp8_continuations, batch)
        else {
            return Ok(false);
        };
        // The final FFN left both segments in parity B. Normalize on the
        // persistent rows before sparse compaction changes their addresses.
        // Existing output scratch covers the peer prefix; the prompt suffix
        // normalizes in parity A, so no new model-sized allocation is needed.
        super::peer_ar_rms::reduce_and_norm_peer_prefix(
            ctx,
            batch.size,
            peer_rows,
            true,
            &self.norm_weights,
            &self.temp_hs,
            &self.rms_norm,
            self.eps,
            false,
            true,
        )
    }

    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        match ctx {
            CudaContextSet::Single(ctx) => {
                let hidden_state = if batch.compact_sampled_rows {
                    &ctx.tensors.compact_hidden_state
                } else {
                    &ctx.tensors.hidden_state
                };
                unsafe {
                    self.rms_norm.launch(
                        &ctx.kernels,
                        ctx.main_stream(),
                        hidden_state,
                        hidden_state,
                        &self.norm_weights[0],
                        batch.max_sample,
                    )?;
                }

                ctx.kernels.matmul(
                    &self.logits[0],
                    hidden_state,
                    &self.lm_head[0],
                    batch.max_sample,
                    ctx.main_stream(),
                )?;

                return Ok(());
            }
            CudaContextSet::Parallel {
                contexts,
                ncclcomms,
                ..
            } => {
                let tp_shards = contexts.len();
                let tp_logits_cols = self.logits[0].shape()[1].div_ceil(tp_shards);

                // For PP>1, hidden_state is only on rank 0 (from pipeline
                // copy). Broadcast before RMSNorm. For TP-only (PP=1),
                // hidden_state is already replicated.
                if self.needs_hidden_state_broadcast {
                    NcclComm::group_start()?;

                    for (ctx, comm) in contexts.iter().zip(ncclcomms.iter()) {
                        let hidden_state = if batch.compact_sampled_rows {
                            ctx.tensors.compact_hidden_state.slice(..batch.max_sample)
                        } else {
                            ctx.tensors.hidden_state.slice(..batch.max_sample)
                        };
                        ctx.set_current()?;
                        comm.broadcast(&hidden_state, 0, ctx.main_stream())?;
                    }

                    NcclComm::group_end()?;
                }

                let topk = self
                    .topk
                    .as_ref()
                    .expect("distributed sampler must be configured for TP>1");

                // Preserve the model body's residual mode before its rows were
                // restricted to sampling. A large prefill has already reduced
                // parity A; its small LM-head batch must not reactivate the
                // deferred parity-B path and read stale residuals.
                let source_rows = batch.output_source_rows.max(batch.size);
                // Sparse deferred residuals have their own copies of both
                // parities. The fused peer tables address persistent buffers,
                // so only this case reduces compact parity B with NCCL.
                let compact_peer_residual = !batch.output_pre_normalized
                    && batch.compact_sampled_rows
                    && super::peer_ar_rms::fused_peer_ar_side(ctx, source_rows).is_some();
                if compact_peer_residual {
                    let ranks = contexts.iter().zip(ncclcomms.iter()).map(|(ctx, comm)| {
                        (
                            comm,
                            ctx.tensors.compact_hidden_state_b.slice(..batch.max_sample),
                            ctx.main_stream(),
                        )
                    });
                    if self.canonical_fp8_continuations {
                        NcclComm::reduce_sum_broadcast(ranks, 0)?;
                    } else {
                        NcclComm::all_reduce_sum_in_place(ranks)?;
                    }
                }

                // Fused peer allreduce+RMSNorm (dense decode path): the final
                // norm folds the last FFN collective -- reduce parity B, write
                // the residual to parity A and feed the normed rows to LM head.
                // Identity-dense sampling keeps this existing fast path.
                let hidden_size = self.norm_weights[0].shape()[0];
                let pushed = (!batch.output_pre_normalized && !batch.compact_sampled_rows)
                    .then(|| {
                        super::peer_ar_rms::fused_peer_ar_push_side(ctx, source_rows, hidden_size)
                    })
                    .flatten()
                    .filter(|_| batch.size <= self.temp_hs[0].shape()[0]);
                let fused = if !batch.output_pre_normalized
                    && pushed.is_none()
                    && !batch.compact_sampled_rows
                {
                    super::peer_ar_rms::fused_peer_ar_side(ctx, source_rows)
                        .filter(|_| batch.size <= self.temp_hs[0].shape()[0])
                } else {
                    None
                };
                // The fused collective spins on-device until every rank's
                // kernel is running: launch ALL ranks' collective kernels
                // FIRST, before any other per-rank work (a blocking host call
                // -- e.g. cuBLASLt's first-call workspace cudaMalloc, which
                // device-synchronizes -- after only some ranks' launches would
                // deadlock against the spinning kernel).
                if let Some(push_pair) = pushed {
                    for (shard, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        unsafe {
                            crate::cuda::kernels::peer_allreduce::peer_allreduce_rms_push_launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &push_pair.b[shard],
                                &ctx.tensors.hidden_state_b,
                                &ctx.tensors.hidden_state,
                                &self.temp_hs[shard],
                                &self.norm_weights[shard],
                                shard,
                                tp_shards,
                                batch.size,
                                self.eps,
                            )?;
                        }
                    }
                } else if let Some(pair) = fused {
                    for (shard, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        unsafe {
                            crate::cuda::kernels::peer_allreduce::peer_allreduce_rms_launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &pair.b[shard],
                                &ctx.tensors.hidden_state,
                                &self.temp_hs[shard],
                                &self.norm_weights[shard],
                                shard,
                                tp_shards,
                                batch.size,
                                self.eps,
                            )?;
                        }
                    }
                }

                // Per-rank: RMSNorm + LM-head shard matmul, then extract this
                // rank's local top-K candidates (no full-logits gather).
                for (shard, (ctx, lm_head)) in contexts.iter().zip(self.lm_head.iter()).enumerate()
                {
                    ctx.set_current()?;

                    let normed = if batch.output_pre_normalized {
                        if batch.compact_sampled_rows {
                            ctx.tensors.compact_hidden_state.slice(..batch.max_sample)
                        } else {
                            ctx.tensors.hidden_state.slice(..batch.max_sample)
                        }
                    } else if compact_peer_residual {
                        unsafe {
                            self.rms_norm.launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &ctx.tensors.compact_hidden_state,
                                &ctx.tensors.compact_hidden_state_b,
                                &self.norm_weights[shard],
                                batch.max_sample,
                            )?;
                        }
                        ctx.tensors.compact_hidden_state.slice(..batch.max_sample)
                    } else if pushed.is_some() || fused.is_some() {
                        self.temp_hs[shard].slice(..batch.max_sample)
                    } else {
                        let hidden_state = if batch.compact_sampled_rows {
                            &ctx.tensors.compact_hidden_state
                        } else {
                            &ctx.tensors.hidden_state
                        };
                        unsafe {
                            self.rms_norm.launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                hidden_state,
                                hidden_state,
                                &self.norm_weights[shard],
                                batch.max_sample,
                            )?;
                        }
                        hidden_state.slice(..batch.max_sample)
                    };

                    let shard_cols = lm_head.shape()[0];
                    let col_offset = shard * tp_logits_cols;

                    // Shard's full padded logits region [max_sample, cols]; the
                    // matmul fills the first `shard_cols`, the rest is masked by
                    // stage 1 via `valid_cols`.
                    let logits_full = self.logits[shard]
                        .slice(..batch.max_sample)
                        .view::<C, _>([tp_shards, batch.max_sample, tp_logits_cols])
                        .get(shard);
                    let (logits_shard, _) = logits_full.split_at_col(shard_cols);

                    ctx.kernels.matmul(
                        &logits_shard,
                        &normed,
                        lm_head,
                        batch.max_sample,
                        ctx.main_stream(),
                    )?;

                    let params = if batch.compact_sampled_rows {
                        &ctx.tensors.compact_params
                    } else {
                        &ctx.tensors.params[batch.batch_slot]
                    };
                    unsafe {
                        topk.launch(
                            &ctx.kernels,
                            ctx.main_stream(),
                            &self.cand_logits[shard],
                            &self.cand_indices[shard],
                            &logits_full,
                            params,
                            &ctx.tensors.frequencies,
                            col_offset,
                            shard_cols,
                            batch.max_sample,
                        )?;
                    }
                }

                // Gather the small per-rank candidate lists onto rank 0. The
                // gathered buffers are laid out [TP, max_sample, top_k].
                let gathered_rows = tp_shards * batch.max_sample;

                // Device-side gather when peers are available (no NCCL in the
                // decode graph): every rank writes its candidate slice into
                // the root's gathered buffers.
                let peer = crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled()
                    .then(|| {
                        ctx.peer_gather(
                            self.cand_logits_gathered[0].device_ptr(),
                            self.cand_indices_gathered[0].device_ptr(),
                        )
                    })
                    .flatten();

                if let Some(gather) = peer {
                    let top_k = self.cand_indices[0].stride()[0];
                    let log_words =
                        self.cand_logits[0].stride()[0] * size_of::<C>() / size_of::<u32>();
                    for (shard, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        let send_logits = self.cand_logits[shard]
                            .slice(..batch.max_sample)
                            .view::<u32, _>([batch.max_sample, log_words]);
                        let send_indices = self.cand_indices[shard].slice(..batch.max_sample);
                        unsafe {
                            gather.launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &send_logits,
                                &send_indices,
                                shard,
                                batch.max_sample,
                                top_k,
                                log_words,
                            )?;
                        }
                    }
                } else {
                    NcclComm::group_start()?;

                    for (shard, (ctx, comm)) in contexts.iter().zip(ncclcomms.iter()).enumerate() {
                        ctx.set_current()?;

                        let send_logits = self.cand_logits[shard].slice(..batch.max_sample);
                        let recv_logits = self.cand_logits_gathered[shard].slice(..gathered_rows);
                        comm.gather(&send_logits, &recv_logits, 0, ctx.main_stream())?;

                        let send_indices = self.cand_indices[shard].slice(..batch.max_sample);
                        let recv_indices = self.cand_indices_gathered[shard].slice(..gathered_rows);
                        comm.gather(&send_indices, &recv_indices, 0, ctx.main_stream())?;
                    }

                    NcclComm::group_end()?;
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;
    use infire_model_bundle::{ActivationType, DType, ModelType};

    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::copy_sampled_output_rows_to_scratch;
    use crate::cuda::kernels::gemv::GemvDecodeKernelLauncher;
    use crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled;
    use crate::cuda::kernels::sample::SampleMergedKernelLauncher;
    use crate::cuda::kernels::{KernelCompiler, PromptParams};

    #[test]
    fn sampled_output_preserves_producer_residual_mode() {
        if !peer_allreduce_enabled() {
            eprintln!(
                "sampled_output_preserves_producer_residual_mode: skipped (peer allreduce disabled)"
            );
            return;
        }
        let cfg = ModelConfig {
            model_type: ModelType::Llama,
            attention_dropout: 0.0,
            bos_token_id: 1,
            eos_token_id: vec![2],
            head_dim: Some(64),
            hidden_act: ActivationType::Silu,
            hidden_size: 64,
            initializer_range: 0.02,
            intermediate_size: 128,
            max_position_embeddings: 128,
            mlp_bias: None,
            num_attention_heads: 1,
            num_hidden_layers: 1,
            num_key_value_heads: 1,
            rms_norm_eps: 1e-5,
            rope_scaling: None,
            rope_theta: 10000.0,
            torch_dtype: DType::Bfloat16,
            use_cache: true,
            vocab_size: 256,
            llama3_specific: None,
            llama4_specific: None,
            kimik2_specific: None,
        };
        let tp = 2;
        let max_rows = 4096;
        let max_sampled = 64;
        let builder = OutputPhaseBuilder::<bf16>::new(&cfg, max_sampled, tp, 1);
        let cand = builder.cand.as_ref().unwrap();
        let merged = SampleMergedKernelLauncher::<bf16>::new(tp, cand.top_k);
        let gemv = GemvDecodeKernelLauncher::new();
        let mut required = builder.required_kernels();
        required.insert(&merged);
        required.insert(&gemv);
        let compiler = KernelCompiler::new(required).compile().unwrap();
        // Enable peer mappings before allocating the arena/parity buffers.
        let empty = CudaContextSet::new(
            (0..tp)
                .map(|rank| CudaContext::new(rank).unwrap())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
        .unwrap();
        assert!(empty.peer_collectives(), "test requires peer-mapped GPUs");
        let mut contexts = Vec::new();
        let mut norm_weights = Vec::new();
        let mut temp_hs = Vec::new();
        let mut lm_head = Vec::new();
        let mut logits = Vec::new();
        let mut cand_logits = Vec::new();
        let mut cand_indices = Vec::new();
        let mut cand_logits_gathered = Vec::new();
        let mut cand_indices_gathered = Vec::new();
        for (rank, ctx) in empty.into_iter().enumerate() {
            ctx.set_current().unwrap();
            let tensors = CudaComputeTensors::new(
                &ctx,
                &cfg,
                max_rows,
                max_sampled,
                1,
                8,
                false,
                4,
                false,
                HashSet::new(),
                Some(builder.required_compute_tensors()),
                false,
            )
            .unwrap();
            norm_weights.push(
                TensorView::load(
                    ctx.main_stream(),
                    &(0..cfg.hidden_size)
                        .map(|col| bf16::from_f32(1.0 + (col % 5) as f32 / 16.0))
                        .collect::<Vec<_>>(),
                    [cfg.hidden_size],
                )
                .unwrap(),
            );
            // Exactly global token 5 has a positive LM-head row. A valid
            // residual must select it; reading the poisoned inactive parity
            // yields NaN logits and the erroneous greedy token zero.
            let mut weights = vec![bf16::ZERO; builder.tp_logits_cols * cfg.hidden_size];
            if rank == 0 {
                weights[5 * cfg.hidden_size..6 * cfg.hidden_size].fill(bf16::ONE);
            }
            lm_head.push(
                TensorView::load(
                    ctx.main_stream(),
                    &weights,
                    [builder.tp_logits_cols, cfg.hidden_size],
                )
                .unwrap(),
            );
            temp_hs.push(tensors.get_tensor(&builder.temp_hs));
            logits.push(tensors.get_tensor(&builder.logits));
            cand_logits.push(tensors.get_tensor(&cand.cand_logits));
            cand_indices.push(tensors.get_tensor(&cand.cand_indices));
            cand_logits_gathered.push(tensors.get_tensor(&cand.cand_logits_gathered));
            cand_indices_gathered.push(tensors.get_tensor(&cand.cand_indices_gathered));
            let kernels = compiler.load_onto_device(ctx.device()).unwrap();
            contexts.push(ctx.with_tensors(tensors).with_kernels(kernels));
        }
        let ctx = CudaContextSet::new(contexts.into_boxed_slice()).unwrap();
        let mut output = OutputPhase {
            norm_weights,
            temp_hs,
            lm_head,
            logits,
            rms_norm: builder.rms_norm,
            eps: builder.eps,
            canonical_fp8_continuations: false,
            needs_hidden_state_broadcast: false,
            topk: builder.topk,
            cand_logits,
            cand_indices,
            cand_logits_gathered,
            cand_indices_gathered,
        };
        let dense_slots: Vec<u32> = (0..64).collect();
        let mixed_slots: Vec<u32> = (0..17).collect();
        for (model_rows, prefix, canonical, mixed_peer, slots) in [
            (4096, 0, false, false, &[0][..]),
            (4096, 0, false, false, &[0, 32, 255, 1024][..]),
            (257, 0, false, false, &[0][..]),
            (257, 0, false, false, &[0, 16, 256][..]),
            (256, 0, false, false, &[0][..]),
            (256, 0, false, false, &[0, 32, 128, 255][..]),
            (64, 64, false, false, dense_slots.as_slice()),
            (4096, 1, true, false, &[0][..]),
            (4096, 2, true, false, &[0, 32, 255, 1024][..]),
            (257, 7, true, false, &[0, 16, 256][..]),
            (520, 8, true, true, mixed_slots.as_slice()),
            (576, 64, true, true, dense_slots.as_slice()),
        ] {
            output.canonical_fp8_continuations = canonical;
            let model_batch = BatchInfo {
                size: model_rows,
                max_attn: prefix,
                max_sample: *slots.last().unwrap() as usize + 1,
                sample_count: slots.len(),
                ..Default::default()
            };
            let mut batch = model_batch.sampled_output_view();
            // Poison the inactive producer parity from the independent case
            // contract, including native prefixes 1/2/7 and the grouped edge 8.
            let deferred = model_rows <= 256 || mixed_peer;
            let good = vec![bf16::ONE; model_rows * cfg.hidden_size];
            let poison = vec![bf16::NAN; model_rows * cfg.hidden_size];
            let params = vec![
                PromptParams {
                    temperature: 0.0,
                    top_k: u32::MAX,
                    repetition_penalty: 1.0,
                    ..Default::default()
                };
                model_rows
            ];
            for ctx in &ctx {
                ctx.set_current().unwrap();
                ctx.tensors
                    .hidden_state
                    .slice(..model_rows)
                    .view::<bf16, _>([model_rows * cfg.hidden_size])
                    .write(ctx.main_stream(), if deferred { &poison } else { &good })
                    .unwrap();
                ctx.tensors
                    .hidden_state_b
                    .slice(..model_rows)
                    .view::<bf16, _>([model_rows * cfg.hidden_size])
                    .write(ctx.main_stream(), if deferred { &good } else { &poison })
                    .unwrap();
                ctx.tensors.params[0]
                    .slice(..model_rows)
                    .write(ctx.main_stream(), &params)
                    .unwrap();
            }
            batch.output_pre_normalized = output.prepare_sampled_output(&ctx, model_batch).unwrap();
            assert_eq!(batch.output_pre_normalized, mixed_peer);
            if batch.compact_sampled_rows {
                for ctx in &ctx {
                    ctx.set_current().unwrap();
                    copy_sampled_output_rows_to_scratch(
                        &ctx.tensors.hidden_state,
                        &ctx.tensors.hidden_state_b,
                        &ctx.tensors.params[0],
                        &ctx.tensors.compact_hidden_state,
                        &ctx.tensors.compact_hidden_state_b,
                        &ctx.tensors.compact_params,
                        slots,
                        ctx.main_stream(),
                    )
                    .unwrap();
                }
            }
            output.forward(&ctx, batch).unwrap();
            let root = &ctx[0];
            root.set_current().unwrap();
            if batch.output_pre_normalized {
                let values = if batch.compact_sampled_rows {
                    &root.tensors.compact_hidden_state
                } else {
                    &root.tensors.hidden_state
                };
                let got = values
                    .slice(..batch.max_sample)
                    .to_page_locked_vec(root.main_stream())
                    .unwrap();
                root.main_stream().sync().unwrap();
                assert!(
                    got.iter().enumerate().all(|(index, value)| {
                        value.to_bits()
                            == bf16::from_f32(1.0 + ((index % cfg.hidden_size) % 5) as f32 / 16.0)
                                .to_bits()
                    }),
                    "prepared output was normalized a second time"
                );
            }
            unsafe {
                merged
                    .launch(
                        &root.kernels,
                        root.main_stream(),
                        &root.tensors.tokens,
                        &output.cand_logits_gathered[0],
                        &output.cand_indices_gathered[0],
                        if batch.compact_sampled_rows {
                            &root.tensors.compact_params
                        } else {
                            &root.tensors.params[0]
                        },
                        batch.max_sample,
                    )
                    .unwrap();
            }
            let got = root
                .tensors
                .tokens
                .slice(..slots.len())
                .to_page_locked_vec(root.main_stream())
                .unwrap();
            for ctx in &ctx {
                ctx.set_current().unwrap();
                ctx.main_stream().sync().unwrap();
            }
            assert_eq!(
                got.as_slice(),
                vec![5u32; slots.len()].as_slice(),
                "producer rows={model_rows}, sampled slots={slots:?}, compact={}",
                batch.compact_sampled_rows
            );
        }
    }
}
