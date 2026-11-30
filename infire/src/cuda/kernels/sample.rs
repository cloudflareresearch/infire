use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

#[derive(Clone)]
pub struct SampleKernelLauncher<C> {
    cluster_size: usize,
    smem_size: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> SampleKernelLauncher<C> {
    pub fn new(vocab_size: usize, tp_logits_cols: usize) -> Self {
        let cluster_size = if vocab_size > 128 * 1024 { 16 } else { 8 };

        let smem_size = ((size_of::<C>() + size_of::<u32>()) * vocab_size // Space for sorted logits and indices
            + size_of::<u32>() * 64 * 1024) // Space for counting sort buckets (16 bit buckets = 64k)
            / cluster_size; // All of those are divided amongs the cluster members

        let kernel_name = format!(
            "sample<{},{cluster_size},{vocab_size},{tp_logits_cols}>",
            C::INFIRE_TYPE,
        );

        Self {
            cluster_size,
            smem_size,

            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        tokens_out: &TensorView<u32>,
        logits: &TensorView<C>,
        params: &TensorView<PromptParams>,
        frequencies: &TensorView<u32>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(kernels, &self.kernel_name, args:(tokens_out, logits, params, frequencies))
            .grid_x(self.cluster_size)
            .grid_y(batch_sz)
            .block_x(1024)
            .smem(self.smem_size)
            .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for SampleKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem_size)
    }

    fn cluster_size(&self) -> Option<usize> {
        Some(self.cluster_size)
    }
}

/// Number of distributed-sample cluster blocks for a given column count.
fn sample_cluster_size(cols: usize) -> usize {
    if cols > 128 * 1024 { 16 } else { 8 }
}

/// Number of top-K candidates each tensor-parallel rank contributes to the
/// distributed sampler. Bounded so the top-K fits within the first cluster
/// slice of the shard sort, kept a multiple of 16, and overridable via
/// `INFIRE_SAMPLE_TOPK`. Both the output (stage 1) and sample (stage 2) phases
/// must agree on this value.
pub fn distributed_sample_top_k(shard_cols: usize) -> usize {
    let max_k = shard_cols / sample_cluster_size(shard_cols);

    let requested = std::env::var("INFIRE_SAMPLE_TOPK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);

    let k = requested.clamp(16, max_k.max(16));
    (k / 16) * 16
}

/// Distributed sampling stage 1: per tensor-parallel rank, sort this rank's
/// vocabulary shard and emit the local top-K `(logit, GLOBAL token id)`
/// candidates.
#[derive(Clone)]
pub struct SampleTopKKernelLauncher<C> {
    cluster_size: usize,
    smem_size: usize,
    full_vocab: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> SampleTopKKernelLauncher<C> {
    pub fn new(full_vocab: usize, shard_cols: usize, top_k: usize) -> Self {
        let cluster_size = sample_cluster_size(shard_cols);

        assert_eq!(
            shard_cols % cluster_size,
            0,
            "distributed sampler shard columns ({shard_cols}) must be divisible by the cluster size ({cluster_size})"
        );
        assert!(
            top_k <= shard_cols / cluster_size,
            "distributed sampler top-K ({top_k}) must fit within the first cluster slice ({})",
            shard_cols / cluster_size
        );

        let smem_size = ((size_of::<C>() + size_of::<u32>()) * shard_cols
            + size_of::<u32>() * 64 * 1024)
            / cluster_size;

        let kernel_name = format!(
            "sample_topk<{},{cluster_size},{shard_cols},{top_k}>",
            C::INFIRE_TYPE,
        );

        Self {
            cluster_size,
            smem_size,
            full_vocab,
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        cand_logits: &TensorView<C>,
        cand_indices: &TensorView<u32>,
        logits_shard: &TensorView<C>,
        params: &TensorView<PromptParams>,
        frequencies: &TensorView<u32>,
        rank_offset: usize,
        valid_cols: usize,
        batch_sz: usize,
    ) -> Result<()> {
        let rank_offset = rank_offset as u32;
        let valid_cols = valid_cols as u32;
        let full_vocab = self.full_vocab as u32;

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                cand_logits,
                cand_indices,
                logits_shard,
                params,
                frequencies,
                &rank_offset,
                &valid_cols,
                &full_vocab
            )
        )
        .grid_x(self.cluster_size)
        .grid_y(batch_sz)
        .block_x(1024)
        .smem(self.smem_size)
        .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for SampleTopKKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem_size)
    }

    fn cluster_size(&self) -> Option<usize> {
        Some(self.cluster_size)
    }
}

/// Distributed sampling stage 2 (rank 0): finalize sampling over the gathered
/// per-rank candidate lists laid out `[TP, batch, top_k_per_rank]`.
#[derive(Clone)]
pub struct SampleMergedKernelLauncher<C> {
    cluster_size: usize,
    smem_size: usize,

    kernel_name: String,

    _d: PhantomData<C>,
}

impl<C: GpuDTypeSupport> SampleMergedKernelLauncher<C> {
    pub fn new(tp_shards: usize, top_k_per_rank: usize) -> Self {
        let merged_n = tp_shards * top_k_per_rank;
        let cluster_size = sample_cluster_size(merged_n);

        assert_eq!(
            merged_n % cluster_size,
            0,
            "merged candidate count ({merged_n}) must be divisible by the cluster size ({cluster_size})"
        );

        let smem_size = ((size_of::<C>() + size_of::<u32>()) * merged_n
            + size_of::<u32>() * 64 * 1024)
            / cluster_size;

        let kernel_name = format!(
            "sample_merged<{},{cluster_size},{merged_n},{top_k_per_rank}>",
            C::INFIRE_TYPE,
        );

        Self {
            cluster_size,
            smem_size,
            kernel_name,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        tokens_out: &TensorView<u32>,
        cand_logits: &TensorView<C>,
        cand_indices: &TensorView<u32>,
        params: &TensorView<PromptParams>,
        batch_sz: usize,
    ) -> Result<()> {
        gpu!(
            kernels,
            &self.kernel_name,
            args:(tokens_out, cand_logits, cand_indices, params)
        )
        .grid_x(self.cluster_size)
        .grid_y(batch_sz)
        .block_x(1024)
        .smem(self.smem_size)
        .call_in(stream)?;

        Ok(())
    }
}

impl<C: 'static + Sync + Send> KernelLauncher for SampleMergedKernelLauncher<C> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem_size)
    }

    fn cluster_size(&self) -> Option<usize> {
        Some(self.cluster_size)
    }
}

#[derive(Clone)]
pub struct ScatterSampledTokensKernelLauncher {
    kernel_name: String,
}

impl ScatterSampledTokensKernelLauncher {
    pub fn new() -> Self {
        Self {
            kernel_name: "scatter_sampled_tokens".to_string(),
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        params: &TensorView<PromptParams>,
        tokens: &TensorView<u32>,
        sampled_tokens: &TensorView<u32>,
        sample_slots: &TensorView<u32>,
        sample_count: usize,
    ) -> Result<()> {
        if sample_count == 0 {
            return Ok(());
        }

        gpu!(
            kernels,
            &self.kernel_name,
            args:(params, tokens, sampled_tokens, sample_slots, &sample_count)
        )
        .grid_x(sample_count.div_ceil(256))
        .block_x(256)
        .call_in(stream)?;

        Ok(())
    }
}

impl KernelLauncher for ScatterSampledTokensKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
pub mod test {
    use std::collections::HashSet;

    use cuda_jit::test_utils::compare_vecs_relative;
    use cuda_jit::{Device, compile_program, gpu};
    use half::bf16;

    use crate::TOKENS_PER_PAGE;
    use crate::cuda::kernels::merge_params::MergeParamsKernelLauncher;
    use crate::cuda::kernels::sample::{SampleKernelLauncher, ScatterSampledTokensKernelLauncher};
    use crate::cuda::kernels::test::{load_inference_module, rand_vec};
    use crate::cuda::kernels::{KernelCompiler, KernelLauncher, PromptParams};
    use crate::cuda::tensor::TensorView;
    use crate::cuda::{SampleSlotMap, copy_sampled_output_rows_to_scratch};

    #[test]
    fn sort() {
        fn test() {
            let device = Device::get(0).unwrap();
            let stream = device.new_stream().unwrap();

            for vocab_size in [128256, 202048] {
                let conf = SampleKernelLauncher::<bf16>::new(vocab_size, vocab_size);

                let cluster_size = conf.cluster_size;
                let smem = conf.smem_size;

                let kern = load_inference_module(
                    format!("test_sort<bf16, {cluster_size}, {vocab_size}>"),
                    "test_sort",
                    &device,
                );

                let func = kern.get("test_sort").unwrap();

                func.set_max_smem(smem).unwrap();
                func.set_non_portable_cluster_size(true).unwrap();

                let logits = rand_vec(vocab_size);

                let mut logits_cuda = TensorView::load(&stream, &logits, [vocab_size]).unwrap();

                let mut sorted_indices = TensorView::<u32>::calloc(&stream, [vocab_size]).unwrap();

                gpu!(kern.test_sort(&mut logits_cuda, &mut sorted_indices))
                    .smem(smem)
                    .grid_x(cluster_size)
                    .block_x_max_1024()
                    .call_in(&stream)
                    .unwrap();

                stream.sync().unwrap();

                let sorted_logits = logits_cuda.to_page_locked_vec(&stream).unwrap();
                let sorted_indices = sorted_indices.to_page_locked_vec(&stream).unwrap();

                // Make sure the result is really sorted
                for w in sorted_logits.windows(2) {
                    assert!(w[0] >= w[1]);
                }

                let mut indices_present = HashSet::new();

                // Make sure all indices match
                for (i, &idx) in sorted_indices.iter().enumerate() {
                    indices_present.insert(idx);
                    assert_eq!(sorted_logits[i], logits[idx as usize]);
                }

                // Make sure all indices are present
                assert_eq!(indices_present.len(), vocab_size);
            }
        }

        test()
    }

    #[test]
    fn prefix_sum() {
        fn test() {
            for vocab_size in [128256, 202048] {
                let device = Device::get(0).unwrap();
                let stream = device.new_stream().unwrap();

                let conf = SampleKernelLauncher::<bf16>::new(vocab_size, vocab_size);

                let cluster_size = conf.cluster_size;
                let smem = conf.smem_size;

                let kern = load_inference_module(
                    format!("test_prefix_sum<bf16, {cluster_size}, {vocab_size}>"),
                    "test_prefix_sum",
                    &device,
                );

                let func = kern.get("test_prefix_sum").unwrap();

                func.set_max_smem(smem).unwrap();
                func.set_non_portable_cluster_size(true).unwrap();

                let mut logits = rand_vec(vocab_size);
                // Make positive
                logits
                    .iter_mut()
                    .for_each(|e| *e = bf16::from_f32(e.to_f32().abs()));

                let mut ref_res = Vec::new();
                let mut sum = 0f32;

                let mut logits_cuda = TensorView::load(&stream, &logits, [vocab_size]).unwrap();

                gpu!(kern.test_prefix_sum(&mut logits_cuda))
                    .smem(smem)
                    .grid_x(cluster_size)
                    .block_x_max_1024()
                    .call_in(&stream)
                    .unwrap();

                for &l in &logits {
                    sum += l.to_f32();
                    ref_res.push(bf16::from_f32(sum));
                }

                stream.sync().unwrap();

                let prefixes = logits_cuda.to_page_locked_vec(&stream).unwrap();

                compare_vecs_relative(&ref_res[..], &prefixes[..]);
            }
        }

        test()
    }

    fn assert_prompt_params_eq(actual: PromptParams, expected: PromptParams, label: &str) {
        assert_eq!(actual.token, expected.token, "{label}: token");
        assert_eq!(actual.position, expected.position, "{label}: position");
        assert_eq!(actual.page, expected.page, "{label}: page");
        assert_eq!(
            actual.top_p.to_bits(),
            expected.top_p.to_bits(),
            "{label}: top_p"
        );
        assert_eq!(
            actual.temperature.to_bits(),
            expected.temperature.to_bits(),
            "{label}: temperature"
        );
        assert_eq!(actual.top_k, expected.top_k, "{label}: top_k");
        assert_eq!(
            actual.presence_penalty.to_bits(),
            expected.presence_penalty.to_bits(),
            "{label}: presence_penalty"
        );
        assert_eq!(
            actual.repetition_penalty.to_bits(),
            expected.repetition_penalty.to_bits(),
            "{label}: repetition_penalty"
        );
        assert_eq!(
            actual.frequency_penalty.to_bits(),
            expected.frequency_penalty.to_bits(),
            "{label}: frequency_penalty"
        );
        assert_eq!(
            actual.rand.to_bits(),
            expected.rand.to_bits(),
            "{label}: rand"
        );
        assert_eq!(actual.slot, expected.slot, "{label}: slot");
        assert_eq!(
            actual.cache_slot, expected.cache_slot,
            "{label}: cache_slot"
        );
        assert_eq!(
            actual.new_prompt, expected.new_prompt,
            "{label}: new_prompt"
        );
        assert_eq!(
            actual.skip_sampling, expected.skip_sampling,
            "{label}: skip_sampling"
        );
        assert_eq!(
            actual.use_penalties, expected.use_penalties,
            "{label}: use_penalties"
        );
        assert_eq!(
            actual.explicit_host_continuation, expected.explicit_host_continuation,
            "{label}: explicit_host_continuation"
        );
    }

    fn sampled_param(row: usize) -> PromptParams {
        let cache_slots = [3, 0, 2, 1];
        let mut param = PromptParams {
            token: 100 + row as u32,
            position: 11 * (row as u32 + 1),
            page: row as i32 - 2,
            top_p: 0.2 + row as f32 * 0.1,
            temperature: 0.5 + row as f32,
            top_k: 8 + row as u32,
            presence_penalty: 0.25 + row as f32,
            repetition_penalty: 1.0 + row as f32 * 0.125,
            frequency_penalty: 0.5 + row as f32,
            rand: 0.1 + row as f32 * 0.2,
            slot: 20 + row as u16,
            cache_slot: cache_slots[row],
            new_prompt: row.is_multiple_of(2),
            skip_sampling: row == 1,
            use_penalties: false,
            explicit_host_continuation: false,
        };

        match row {
            0 => {
                param.temperature = 0.0;
                param.top_k = 16;
            }
            2 => {
                param.top_p = 1.0;
                param.temperature = 1.0;
                param.top_k = 2;
                param.rand = 0.0;
                param.presence_penalty = 1.0;
                param.repetition_penalty = 1.0;
                param.frequency_penalty = 6.0;
                param.use_penalties = true;
            }
            3 => {
                param.temperature = 2.0;
                param.top_k = 1;
            }
            _ => {}
        }
        param
    }

    fn expected_sample(row: usize) -> u32 {
        match row {
            0 => 1,
            2 => 6,
            3 => 7,
            _ => unreachable!("row is not sampled"),
        }
    }

    fn run_sparse_sample_case(
        device: &Device,
        kernels: &crate::cuda::kernels::CudaKernels,
        sample: &SampleKernelLauncher<bf16>,
        scatter: &ScatterSampledTokensKernelLauncher,
        merge: &MergeParamsKernelLauncher,
        sample_slots: &[u32],
    ) {
        const ROWS: usize = 4;
        const HIDDEN: usize = 8;
        const VOCAB: usize = 16;

        let stream = device.new_stream().unwrap();
        let params_host = (0..ROWS).map(sampled_param).collect::<Vec<_>>();
        let params = TensorView::load(&stream, &params_host, [ROWS]).unwrap();

        let hidden_host = (0..ROWS * HIDDEN)
            .map(|i| bf16::from_bits((0x1000 + i) as u16))
            .collect::<Vec<_>>();
        let hidden_b_host = (0..ROWS * HIDDEN)
            .map(|i| bf16::from_bits((0x2000 + i) as u16))
            .collect::<Vec<_>>();
        let hidden = TensorView::load(&stream, &hidden_host, [ROWS, HIDDEN]).unwrap();
        let hidden_b = TensorView::load(&stream, &hidden_b_host, [ROWS, HIDDEN]).unwrap();
        let compact_hidden =
            TensorView::<bf16>::calloc(&stream, [sample_slots.len(), HIDDEN]).unwrap();
        let compact_hidden_b =
            TensorView::<bf16>::calloc(&stream, [sample_slots.len(), HIDDEN]).unwrap();
        let compact_params =
            TensorView::<PromptParams>::calloc(&stream, [sample_slots.len()]).unwrap();

        copy_sampled_output_rows_to_scratch(
            &hidden,
            &hidden_b,
            &params,
            &compact_hidden,
            &compact_hidden_b,
            &compact_params,
            sample_slots,
            &stream,
        )
        .unwrap();

        let mut logits_host = vec![bf16::from_f32(-8.0); sample_slots.len() * VOCAB];
        for (dense_row, &source_row) in sample_slots.iter().enumerate() {
            let logits = &mut logits_host[dense_row * VOCAB..(dense_row + 1) * VOCAB];
            match source_row as usize {
                0 => {
                    logits[1] = bf16::from_f32(12.0);
                    logits[2] = bf16::from_f32(4.0);
                }
                2 => {
                    // cache_slot=2 must select this frequency row. Its count
                    // pushes token 5 below token 6 before deterministic top-k.
                    logits[5] = bf16::from_f32(10.0);
                    logits[6] = bf16::from_f32(9.0);
                }
                3 => logits[7] = bf16::from_f32(11.0),
                _ => unreachable!("row is not sampled"),
            }
        }
        let logits = TensorView::load(&stream, &logits_host, [sample_slots.len(), VOCAB]).unwrap();
        let mut frequencies_host = vec![0u32; ROWS * VOCAB];
        frequencies_host[2 * VOCAB + 5] = 1;
        let frequencies = TensorView::load(&stream, &frequencies_host, [ROWS, VOCAB]).unwrap();
        let compact_tokens = TensorView::<u32>::calloc(&stream, [sample_slots.len()]).unwrap();
        let tokens_host = vec![900, 901, 902, 903];
        let tokens = TensorView::load(&stream, &tokens_host, [ROWS]).unwrap();
        let sample_slots_device =
            TensorView::load(&stream, sample_slots, [sample_slots.len()]).unwrap();

        unsafe {
            sample
                .launch(
                    kernels,
                    &stream,
                    &compact_tokens,
                    &logits,
                    &compact_params,
                    &frequencies,
                    sample_slots.len(),
                )
                .unwrap();
            scatter
                .launch(
                    kernels,
                    &stream,
                    &params,
                    &tokens,
                    &compact_tokens,
                    &sample_slots_device,
                    sample_slots.len(),
                )
                .unwrap();
        }
        stream.sync().unwrap();

        let hidden_after = hidden.to_page_locked_vec(&stream).unwrap();
        let hidden_b_after = hidden_b.to_page_locked_vec(&stream).unwrap();
        assert_eq!(
            hidden_after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            hidden_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            hidden_b_after
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            hidden_b_host
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        let compact_hidden_after = compact_hidden.to_page_locked_vec(&stream).unwrap();
        let compact_hidden_b_after = compact_hidden_b.to_page_locked_vec(&stream).unwrap();
        let expected_hidden = sample_slots
            .iter()
            .flat_map(|&row| hidden_host[row as usize * HIDDEN..(row as usize + 1) * HIDDEN].iter())
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let expected_hidden_b = sample_slots
            .iter()
            .flat_map(|&row| {
                hidden_b_host[row as usize * HIDDEN..(row as usize + 1) * HIDDEN].iter()
            })
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            compact_hidden_after
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_hidden
        );
        assert_eq!(
            compact_hidden_b_after
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_hidden_b
        );

        let params_after = params.to_page_locked_vec(&stream).unwrap();
        let compact_params_after = compact_params.to_page_locked_vec(&stream).unwrap();
        let tokens_after = tokens.to_page_locked_vec(&stream).unwrap();
        let compact_tokens_after = compact_tokens.to_page_locked_vec(&stream).unwrap();
        let mut expected_params = params_host.clone();
        let mut expected_tokens = tokens_host;
        for (dense_row, &source_row) in sample_slots.iter().enumerate() {
            let sampled = expected_sample(source_row as usize);
            assert_eq!(compact_tokens_after[dense_row], sampled);
            expected_params[source_row as usize].token = sampled;
            expected_tokens[source_row as usize] = sampled;

            let mut expected_compact = params_host[source_row as usize];
            expected_compact.token = sampled;
            assert_prompt_params_eq(
                compact_params_after[dense_row],
                expected_compact,
                &format!("compact row {dense_row}"),
            );
        }
        assert_eq!(&*tokens_after, expected_tokens.as_slice());
        for row in 0..ROWS {
            assert_prompt_params_eq(
                params_after[row],
                expected_params[row],
                &format!("persistent row {row}"),
            );
        }

        // A following Continue must inherit every persistent setting from the
        // original row, including cache_slot, while observing the new token.
        let params_in_host = sample_slots
            .iter()
            .enumerate()
            .map(|(row, &source_row)| PromptParams {
                slot: source_row as u16,
                rand: 0.125 * (row + 1) as f32,
                page: -1,
                new_prompt: false,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let params_in = TensorView::load(&stream, &params_in_host, [sample_slots.len()]).unwrap();
        let next_params =
            TensorView::<PromptParams>::calloc(&stream, [sample_slots.len()]).unwrap();
        let alloc_map = TensorView::<u32>::calloc(&stream, [ROWS, 2]).unwrap();
        unsafe {
            merge
                .launch(
                    kernels,
                    &stream,
                    &next_params,
                    &params,
                    &params_in,
                    &alloc_map,
                    sample_slots.len(),
                    false,
                )
                .unwrap();
        }
        stream.sync().unwrap();

        let next_params = next_params.to_page_locked_vec(&stream).unwrap();
        let persistent_after_continue = params.to_page_locked_vec(&stream).unwrap();
        for (row, &source_row) in sample_slots.iter().enumerate() {
            let mut expected = expected_params[source_row as usize];
            expected.position += 1;
            expected.rand = params_in_host[row].rand;
            assert_prompt_params_eq(next_params[row], expected, &format!("Continue row {row}"));
        }
        for row in 0..ROWS {
            assert_prompt_params_eq(
                persistent_after_continue[row],
                expected_params[row],
                &format!("persistent row {row} after Continue"),
            );
        }
    }

    #[test]
    fn sparse_sampled_rows_use_nonoverlapping_scratch_and_preserve_continue_state() {
        let device = Device::get(0).unwrap();
        let sample = SampleKernelLauncher::<bf16>::new(16, 16);
        let scatter = ScatterSampledTokensKernelLauncher::new();
        let merge = MergeParamsKernelLauncher::new(2 * TOKENS_PER_PAGE);
        let launchers: [&dyn KernelLauncher; 3] = [&sample, &scatter, &merge];
        let kernels = KernelCompiler::new(launchers)
            .compile()
            .unwrap()
            .load_onto_device(&device)
            .unwrap();

        run_sparse_sample_case(&device, &kernels, &sample, &scatter, &merge, &[0, 2, 3]);
        // An in-place gather races here: dst 0 overwrites source row 0 before
        // dst 1 reads it. Dedicated scratch must preserve the permutation.
        run_sparse_sample_case(&device, &kernels, &sample, &scatter, &merge, &[2, 0, 3]);
    }

    #[test]
    fn pp2_sample_slot_upload_keeps_host_source_alive_and_orders_circular_reuse() {
        const ROWS: usize = 4;
        const WAIT_TIMEOUT_CYCLES: u64 = 4_000_000_000;
        const DELAY_CYCLES: u64 = 500_000_000;

        let device = Device::get(0).unwrap();
        let main = device.new_stream().unwrap();
        let control = device.new_stream().unwrap();
        let scatter = ScatterSampledTokensKernelLauncher::new();
        let kernels = KernelCompiler::new([&scatter as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&device)
            .unwrap();

        // Gate A keeps the first HtoD pending long enough to exercise host
        // source ownership. Gate B sits after the upload-completion event and
        // before the retiring scatter: waiting only on the upload event must
        // return while that unrelated later main-stream work is still queued.
        let gate_program = compile_program(
            cr#"
extern "C" __global__ void wait_for_release(
    unsigned int *gate, unsigned int *timed_out,
    unsigned long long max_cycles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  unsigned long long start = clock64();
  while (atomicAdd(gate, 0u) == 0u) {
    if (clock64() - start >= max_cycles) {
      *timed_out = 1u;
      return;
    }
    __nanosleep(1000);
  }
}

extern "C" __global__ void delayed_release(
    unsigned int *gate, unsigned long long delay_cycles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  unsigned long long start = clock64();
  while (clock64() - start < delay_cycles) __nanosleep(1000);
  atomicExch(gate, 1u);
}

extern "C" __global__ void release(unsigned int *gate) {
  if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(gate, 1u);
}
"#,
            &[],
            |builder| {
                builder
                    .lower_symbol("wait_for_release", "wait_for_release")
                    .lower_symbol("delayed_release", "delayed_release")
                    .lower_symbol("release", "release")
            },
        )
        .unwrap();
        let gate_module = device.load_program(&gate_program).unwrap();

        let params_host = (0..ROWS).map(sampled_param).collect::<Vec<_>>();
        let params = TensorView::load(&main, &params_host, [ROWS]).unwrap();
        let tokens_host = vec![900, 901, 902, 903];
        let tokens = TensorView::load(&main, &tokens_host, [ROWS]).unwrap();
        let old_samples = TensorView::load(&main, &[700, 702], [2]).unwrap();
        let next_samples = TensorView::load(&main, &[800, 801, 803], [3]).unwrap();
        let device_map = TensorView::<u32>::calloc(&main, [ROWS]).unwrap();
        let gate_a = TensorView::<u32>::calloc(&main, [1]).unwrap();
        let gate_b = TensorView::<u32>::calloc(&main, [1]).unwrap();
        let timed_out_a = TensorView::<u32>::calloc(&main, [1]).unwrap();
        let timed_out_b = TensorView::<u32>::calloc(&main, [1]).unwrap();

        let upload_events = vec![vec![device.new_event().unwrap()].into_boxed_slice()];
        let mut slot = SampleSlotMap::new(ROWS, upload_events);
        assert_eq!(slot.values.len(), ROWS);
        slot.replace([0, 2]).unwrap();

        gpu!(gate_module.wait_for_release(&gate_a, &timed_out_a, &WAIT_TIMEOUT_CYCLES))
            .grid_x(1)
            .block_x(1)
            .call_in(&main)
            .unwrap();
        slot.upload(0, 0, &device_map, &main).unwrap();
        gpu!(gate_module.wait_for_release(&gate_b, &timed_out_b, &WAIT_TIMEOUT_CYCLES))
            .grid_x(1)
            .block_x(1)
            .call_in(&main)
            .unwrap();
        unsafe {
            scatter
                .launch(
                    &kernels,
                    &main,
                    &params,
                    &tokens,
                    &old_samples,
                    &device_map,
                    2,
                )
                .unwrap();
        }

        gpu!(gate_module.delayed_release(&gate_a, &DELAY_CYCLES))
            .grid_x(1)
            .block_x(1)
            .call_in(&control)
            .unwrap();

        // This is the PP2 circular-slot reuse point. It must wait for gate A
        // and the old HtoD, preserving [0,2] as that copy's immutable source,
        // but it must not wait for gate B/the queued old scatter.
        slot.replace([0, 1, 3]).unwrap();
        assert_eq!(slot.logical_map(), &[0, 1, 3]);
        slot.upload(0, 0, &device_map, &main).unwrap();
        unsafe {
            scatter
                .launch(
                    &kernels,
                    &main,
                    &params,
                    &tokens,
                    &next_samples,
                    &device_map,
                    3,
                )
                .unwrap();
        }

        gpu!(gate_module.release(&gate_b))
            .grid_x(1)
            .block_x(1)
            .call_in(&control)
            .unwrap();
        main.sync().unwrap();
        control.sync().unwrap();

        assert_eq!(&*timed_out_a.to_page_locked_vec(&main).unwrap(), &[0]);
        assert_eq!(&*timed_out_b.to_page_locked_vec(&main).unwrap(), &[0]);
        assert_eq!(
            &device_map.to_page_locked_vec(&main).unwrap()[..3],
            &[0, 1, 3]
        );
        assert_eq!(
            &*tokens.to_page_locked_vec(&main).unwrap(),
            &[800, 801, 702, 803]
        );

        let params_after = params.to_page_locked_vec(&main).unwrap();
        for (row, expected_token) in [800, 801, 702, 803].into_iter().enumerate() {
            let mut expected = params_host[row];
            expected.token = expected_token;
            assert_prompt_params_eq(
                params_after[row],
                expected,
                &format!("persistent row {row}"),
            );
        }

        // A zero-sample reuse still retires any previous host-copy ownership,
        // leaves an empty stable logical map, and enqueues no zero-byte HtoD.
        slot.replace(std::iter::empty()).unwrap();
        assert!(slot.logical_map().is_empty());
        slot.upload(0, 0, &device_map, &main).unwrap();
    }
}
