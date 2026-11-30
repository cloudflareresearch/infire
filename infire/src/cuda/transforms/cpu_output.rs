use std::cmp::Ordering;
use std::collections::HashSet;
use std::marker::PhantomData;
use std::thread;

use cuda_jit::{CudaPageLockedAlloc, CudaPageLockedVec};
use half::bf16;
use infire_model_bundle::{DType, ModelBundle, ModelConfig, Tensor};

use crate::Result;
use crate::cuda::BatchInfo;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::CudaContextSet;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::GpuDTypeSupport;
use crate::cuda::transforms::{Transform, TransformLoader, TransformLoaderInfo};

const MIN_TEMP: f32 = 1e-2;

#[derive(Clone, Copy, Default)]
struct Candidate {
    logit: f32,
    token: u32,
}

struct SendTensor(Tensor);

unsafe impl Send for SendTensor {}
unsafe impl Sync for SendTensor {}

struct PendingCpuOutput<C: GpuDTypeSupport> {
    n: usize,
    params: CudaPageLockedVec<PromptParams>,
    sample_rows: Vec<usize>,
    hidden: CudaPageLockedVec<C>,
    penalty_token_histories: Vec<Option<Vec<u32>>>,
}

struct CpuOutputPhase<C: GpuDTypeSupport> {
    norm_weights: Vec<f32>,
    lm_head: SendTensor,
    hidden_size: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    workers: usize,
    params: Vec<PromptParams>,
    tokens: Vec<u32>,
    normed: Vec<f32>,
    logits: Vec<Candidate>,
    frequency_counts: Vec<u32>,
    seen_tokens: Vec<u32>,
    penalty_token_histories: Vec<Option<Vec<u32>>>,
    read_hidden_state_out: bool,
    pending: Option<PendingCpuOutput<C>>,
    _p: PhantomData<C>,
}

pub struct CpuOutputPhaseBuilder<C: GpuDTypeSupport> {
    hidden_size: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    read_hidden_state_out: bool,
    _p: PhantomData<C>,
}

impl<C: GpuDTypeSupport> CpuOutputPhaseBuilder<C> {
    pub fn new(cfg: &ModelConfig, _max_tasks: usize, read_hidden_state_out: bool) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            read_hidden_state_out,
            _p: PhantomData,
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for CpuOutputPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        HashSet::new()
    }

    fn required_compute_tensors(&self) -> HashSet<&crate::cuda::transforms::TensorDescriptor> {
        HashSet::new()
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for CpuOutputPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        _gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let norm_tensor = A::get_prefixed_tensor(bundle, "norm.weight", &[self.hidden_size])?;
        let norm_weights = norm_tensor
            .data::<C>()?
            .iter()
            .map(|&v| to_f32(v))
            .collect();
        let lm_head = bundle.get_checked_tensor(
            A::lm_head_tensor(bundle.config()),
            &[self.vocab_size, self.hidden_size],
        )?;
        let workers = std::env::var("INFIRE_CPU_OUTPUT_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            });

        Ok(Box::new(CpuOutputPhase {
            norm_weights,
            lm_head: SendTensor(lm_head),
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            rms_norm_eps: self.rms_norm_eps,
            workers,
            params: Vec::new(),
            tokens: Vec::new(),
            normed: vec![0.0; self.hidden_size],
            logits: Vec::new(),
            frequency_counts: Vec::new(),
            seen_tokens: Vec::new(),
            penalty_token_histories: Vec::new(),
            read_hidden_state_out: self.read_hidden_state_out,
            pending: None,
            _p: PhantomData,
        }))
    }
}

impl<C: GpuDTypeSupport> CpuOutputPhase<C> {
    fn fill_normed(&mut self, hidden: &[C]) {
        let mut sumsq = 0.0f32;
        for &v in hidden {
            let v = to_f32(v);
            sumsq += v * v;
        }
        let scale = (sumsq / self.hidden_size as f32 + self.rms_norm_eps)
            .sqrt()
            .recip();
        for (out, (&v, &w)) in self
            .normed
            .iter_mut()
            .zip(hidden.iter().zip(self.norm_weights.iter()))
        {
            *out = to_f32(v) * scale * w;
        }
    }

    fn sample_row(&mut self, lm_head: &[C], param: PromptParams, freq: Option<&[u32]>) -> u32 {
        let top_k = (param.top_k as usize).min(self.vocab_size);
        if param.temperature == 0.0 || top_k < 2 {
            return argmax::<C>(
                lm_head,
                &self.normed,
                self.hidden_size,
                self.vocab_size,
                self.workers,
                param,
                None,
            )
            .token;
        }

        self.logits.resize(self.vocab_size, Candidate::default());
        project_all::<C>(
            lm_head,
            &self.normed,
            &mut self.logits,
            self.hidden_size,
            self.workers,
            param,
            freq,
        );
        self.logits
            .sort_unstable_by(|a, b| cmp_candidate_desc(*a, *b));

        let temperature = param.temperature.max(MIN_TEMP);
        let max_logit = self.logits[0].logit / temperature;
        let mut prob_sum = 0.0f32;
        for c in &mut self.logits[..top_k] {
            c.logit = (c.logit / temperature - max_logit).exp();
            prob_sum += c.logit;
        }

        let thresh = param.rand * param.top_p;
        let mut cumulative = 0.0f32;
        let mut selected = 0usize;
        for (i, c) in self.logits[..top_k].iter().enumerate() {
            cumulative += c.logit / prob_sum;
            if cumulative < thresh {
                selected = i;
            }
        }
        self.logits[selected].token
    }
}

impl<C: GpuDTypeSupport> Transform<C> for CpuOutputPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let n = batch.max_sample;
        if n == 0 {
            return Ok(());
        }

        assert!(self.pending.is_none(), "CPU output finalized out of order");

        let ctx0 = &ctx[0];
        ctx0.set_current()?;
        let stream = ctx0.output_stream();

        let mut params = CudaPageLockedVec::with_capacity_in(n, CudaPageLockedAlloc);
        unsafe { params.set_len(n) };
        ctx0.tensors.params[batch.batch_slot]
            .slice(..n)
            .read(stream, &mut params)?;
        stream.sync()?;

        let sample_rows = params
            .iter()
            .enumerate()
            .filter_map(|(row, param)| (!param.skip_sampling).then_some(row))
            .collect::<Vec<_>>();

        stream.wait_event(&ctx0.hs_out_ready)?;
        let mut hidden = CudaPageLockedVec::with_capacity_in(
            sample_rows.len() * self.hidden_size,
            CudaPageLockedAlloc,
        );
        unsafe { hidden.set_len(sample_rows.len() * self.hidden_size) };
        let hidden_source = if self.read_hidden_state_out {
            &ctx0.tensors.hidden_state_out
        } else {
            &ctx0.tensors.hidden_state
        };
        let mut copied_rows = 0;
        let mut span_start_idx = 0;
        while span_start_idx < sample_rows.len() {
            let row_start = sample_rows[span_start_idx];
            let mut span_end_idx = span_start_idx + 1;
            while span_end_idx < sample_rows.len()
                && sample_rows[span_end_idx] == sample_rows[span_end_idx - 1] + 1
            {
                span_end_idx += 1;
            }

            let row_end = sample_rows[span_end_idx - 1] + 1;
            let rows = row_end - row_start;
            hidden_source
                .slice(row_start..row_end)
                .view::<C, _>([rows * self.hidden_size])
                .read(
                    stream,
                    &mut hidden
                        [copied_rows * self.hidden_size..(copied_rows + rows) * self.hidden_size],
                )?;
            copied_rows += rows;
            span_start_idx = span_end_idx;
        }
        stream.record_event(&ctx0.ready_for_hs_out)?;

        self.pending = Some(PendingCpuOutput {
            n,
            params,
            sample_rows,
            hidden,
            penalty_token_histories: self.penalty_token_histories.clone(),
        });

        Ok(())
    }

    fn finish_output(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
        dst: &mut [u32],
    ) -> Result<bool> {
        let Some(pending) = self.pending.take() else {
            return Ok(false);
        };

        let ctx0 = &ctx[0];
        ctx0.set_current()?;
        ctx0.output_stream().sync()?;

        let lm_head_tensor = self.lm_head.0.clone();
        let lm_head = lm_head_tensor.data::<C>()?;

        self.tokens.clear();
        self.tokens.resize(pending.n, 0);
        self.params.resize(pending.n, PromptParams::default());
        self.params.copy_from_slice(&pending.params);

        for (sample_idx, &row) in pending.sample_rows.iter().enumerate() {
            let param = self.params[row];
            self.fill_normed(
                &pending.hidden[sample_idx * self.hidden_size..(sample_idx + 1) * self.hidden_size],
            );

            let token = if param.use_penalties {
                self.frequency_counts.resize(self.vocab_size, 0);
                self.seen_tokens.clear();
                if let Some(history) = pending
                    .penalty_token_histories
                    .get(row)
                    .and_then(|v| v.as_ref())
                {
                    for &token in history {
                        let token = token as usize;
                        if token >= self.vocab_size {
                            continue;
                        }
                        if self.frequency_counts[token] == 0 {
                            self.seen_tokens.push(token as u32);
                        }
                        self.frequency_counts[token] += 1;
                    }
                }
                let freq = self.frequency_counts.clone();
                let token = self.sample_row(lm_head, param, Some(&freq));
                for &token in &self.seen_tokens {
                    self.frequency_counts[token as usize] = 0;
                }
                token
            } else {
                self.sample_row(lm_head, param, None)
            };
            self.tokens[row] = token;
            self.params[row].token = token;
        }

        dst[..pending.n].copy_from_slice(&self.tokens[..pending.n]);
        ctx0.tensors.params[batch.batch_slot]
            .slice(..pending.n)
            .write(ctx0.output_stream(), &self.params)?;
        ctx0.output_stream().sync()?;

        Ok(true)
    }

    fn set_penalty_token_histories(&mut self, histories: &[Option<Vec<u32>>]) {
        self.penalty_token_histories.clear();
        self.penalty_token_histories.extend_from_slice(histories);
    }
}

fn argmax<C: GpuDTypeSupport>(
    lm_head: &[C],
    normed: &[f32],
    hidden_size: usize,
    vocab_size: usize,
    workers: usize,
    param: PromptParams,
    freq: Option<&[u32]>,
) -> Candidate {
    let workers = workers.min(vocab_size).max(1);
    let chunk = vocab_size.div_ceil(workers);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for start in (0..vocab_size).step_by(chunk) {
            let end = (start + chunk).min(vocab_size);
            handles.push(scope.spawn(move || {
                let mut best = Candidate {
                    logit: f32::NEG_INFINITY,
                    token: start as u32,
                };
                for token in start..end {
                    let logit =
                        project_logit::<C>(lm_head, normed, hidden_size, token, param, freq);
                    let candidate = Candidate {
                        logit,
                        token: token as u32,
                    };
                    if cmp_candidate_desc(candidate, best).is_lt() {
                        best = candidate;
                    }
                }
                best
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .reduce(|best, candidate| {
                if cmp_candidate_desc(candidate, best).is_lt() {
                    candidate
                } else {
                    best
                }
            })
            .unwrap()
    })
}

fn project_all<C: GpuDTypeSupport>(
    lm_head: &[C],
    normed: &[f32],
    logits: &mut [Candidate],
    hidden_size: usize,
    workers: usize,
    param: PromptParams,
    freq: Option<&[u32]>,
) {
    let workers = workers.min(logits.len()).max(1);
    let chunk = logits.len().div_ceil(workers);

    thread::scope(|scope| {
        for (chunk_idx, out) in logits.chunks_mut(chunk).enumerate() {
            let start = chunk_idx * chunk;
            scope.spawn(move || {
                for (offset, candidate) in out.iter_mut().enumerate() {
                    let token = start + offset;
                    *candidate = Candidate {
                        logit: project_logit::<C>(lm_head, normed, hidden_size, token, param, freq),
                        token: token as u32,
                    };
                }
            });
        }
    });
}

fn project_logit<C: GpuDTypeSupport>(
    lm_head: &[C],
    normed: &[f32],
    hidden_size: usize,
    token: usize,
    param: PromptParams,
    freq: Option<&[u32]>,
) -> f32 {
    let weight = &lm_head[token * hidden_size..(token + 1) * hidden_size];
    let mut logit = 0.0f32;
    for (&h, &w) in normed.iter().zip(weight.iter()) {
        logit += h * to_f32(w);
    }
    logit = quantize::<C>(logit);

    if let Some(freq) = freq {
        let count = freq[token];
        if count != 0 {
            if logit <= 0.0 {
                logit *= param.repetition_penalty;
            } else {
                logit /= param.repetition_penalty;
            }
            logit = quantize::<C>(
                logit - count as f32 * param.frequency_penalty - param.presence_penalty,
            );
        }
    }

    logit
}

fn cmp_candidate_desc(a: Candidate, b: Candidate) -> Ordering {
    b.logit
        .total_cmp(&a.logit)
        .then_with(|| a.token.cmp(&b.token))
}

fn quantize<C: GpuDTypeSupport>(v: f32) -> f32 {
    match C::DTYPE {
        DType::Bfloat16 => bf16::from_f32(v).to_f32(),
        DType::Float32 => v,
        _ => unreachable!("unsupported CPU output dtype"),
    }
}

fn to_f32<C: GpuDTypeSupport>(v: C) -> f32 {
    match C::DTYPE {
        DType::Bfloat16 => {
            debug_assert_eq!(size_of::<C>(), size_of::<bf16>());
            unsafe { std::ptr::read_unaligned((&v as *const C).cast::<bf16>()) }.to_f32()
        }
        DType::Float32 => {
            debug_assert_eq!(size_of::<C>(), size_of::<f32>());
            unsafe { std::ptr::read_unaligned((&v as *const C).cast::<f32>()) }
        }
        _ => unreachable!("unsupported CPU output dtype"),
    }
}
