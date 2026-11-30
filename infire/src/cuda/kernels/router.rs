use std::marker::PhantomData;

use cuda_jit::{Stream, gpu};

use crate::Result;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};

pub struct RouterKernelLauncher<T> {
    kernel_name: String,

    num_experts: usize,

    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> RouterKernelLauncher<T> {
    pub fn new(num_experts: usize) -> Self {
        let kernel_name = format!("router<{num_experts}>");

        Self {
            kernel_name,
            num_experts,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        expert_count: &TensorView<u32>,
        expert_offsets: &TensorView<u32>,
        routing_scores: &TensorView<T>,
        batch_sz: usize,
    ) -> Result<()> {
        let batch_size = batch_sz as u32;
        let score_stride = routing_scores.stride()[0];

        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                expert_selection,
                expert_scale,
                expert_count,
                expert_offsets,
                routing_scores,
                &batch_size,
                &score_stride
            )
        )
        .grid_y(self.grid_y(batch_sz))
        .block_x(self.block_x())
        .call_in(stream)?;

        Ok(())
    }

    /// One warp handles one token; a block of `WARPS_PER_BLOCK` warps aggregates
    /// its per-expert histogram in shared memory before touching the global
    /// counters. Must be a multiple of 32 and >= `num_experts`.
    fn block_x(&self) -> usize {
        const WARPS_PER_BLOCK: usize = 8;
        (WARPS_PER_BLOCK * 32).max(self.num_experts.next_multiple_of(32))
    }

    /// Enough blocks to cover the batch one warp per token, capped so the global
    /// atomic flush stays bounded (each block does at most one atomic per expert
    /// for the count and one for the offset). Blocks grid-stride over the rest.
    fn grid_y(&self, batch_sz: usize) -> usize {
        const MAX_BLOCKS: usize = 264;
        let warps = self.block_x() / 32;
        batch_sz.div_ceil(warps).clamp(1, MAX_BLOCKS)
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for RouterKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

/// Sigmoid top-k router (Kimi-K2 / DeepSeek-V3): per token, score all experts
/// with `sigmoid(logit) + bias`, take the top-k, normalize the selected sigmoid
/// probabilities over the top-k and scale by `routed_scaling_factor`.
pub struct SigmoidTopkRouterCountKernelLauncher<T> {
    kernel_name: String,

    num_experts: usize,
    top_k: usize,

    _d: PhantomData<T>,
}

pub struct ExpertCountPrefixSumKernelLauncher {
    kernel_name: String,
    num_experts: usize,
}

pub struct ExpertCountPrefixMapKernelLauncher {
    kernel_name: String,
    compact_chunks: bool,
}

pub struct ExpertSortMap32KernelLauncher {
    kernel_name: String,
    num_experts: usize,
}

fn sigmoid_topk_block_x(num_experts: usize) -> usize {
    num_experts.min(128).div_ceil(32).max(1) * 32
}

fn sigmoid_topk_smem_size(num_experts: usize, top_k: usize) -> usize {
    sigmoid_topk_block_x(num_experts) * top_k * (2 * size_of::<f32>() + size_of::<u32>())
}

impl<T> SigmoidTopkRouterCountKernelLauncher<T> {
    fn block_x(&self) -> usize {
        sigmoid_topk_block_x(self.num_experts)
    }

    fn smem_size(&self) -> usize {
        sigmoid_topk_smem_size(self.num_experts, self.top_k)
    }
}

impl<T: GpuDTypeSupport> SigmoidTopkRouterCountKernelLauncher<T> {
    pub fn new(num_experts: usize, top_k: usize) -> Self {
        let kernel_name = format!("router_sigmoid_topk<{num_experts},{top_k}>");

        Self {
            kernel_name,
            num_experts,
            top_k,
            _d: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        expert_count: &TensorView<u32>,
        routing_scores: &TensorView<T>,
        routing_bias: &TensorView<f32>,
        routing_scale: f32,
        batch_sz: usize,
    ) -> Result<()> {
        let score_stride = routing_scores.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                expert_selection,
                expert_scale,
                expert_count,
                routing_scores,
                routing_bias,
                &routing_scale,
                &score_stride
            )
        )
        .grid_x(batch_sz)
        .block_x(self.block_x())
        .smem(self.smem_size())
        .call_in(stream)?;

        Ok(())
    }
}

pub struct ExpertCountClearKernelLauncher {
    kernel_name: String,
    num_experts: usize,
}

impl ExpertCountClearKernelLauncher {
    pub fn new(num_experts: usize) -> Self {
        Self {
            kernel_name: format!("clear_expert_count<{num_experts}>"),
            num_experts,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_count: &TensorView<u32>,
    ) -> Result<()> {
        gpu!(kernels, &self.kernel_name, args:(expert_count))
            .block_x(self.num_experts.next_multiple_of(32))
            .call_in(stream)?;

        Ok(())
    }
}

impl KernelLauncher for ExpertCountClearKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

impl ExpertCountPrefixMapKernelLauncher {
    pub fn new(num_experts: usize, top_k: usize) -> Self {
        Self {
            kernel_name: format!("expert_count_prefix_map<{num_experts},{top_k}>"),
            compact_chunks: false,
        }
    }

    /// Emit packed 16-row tasks instead of the inverse per-row expert map.
    /// Source rows and routed-pair targets retain their existing interpretation.
    pub fn new_compact_chunks(num_experts: usize, top_k: usize) -> Self {
        assert!((1..=512).contains(&num_experts));
        assert!(top_k > 0);
        Self {
            kernel_name: format!("expert_count_prefix_map<{num_experts},{top_k},true>"),
            compact_chunks: true,
        }
    }

    /// Build a fresh histogram and compact map from raw router selections.
    /// Unlike the other constructors, `expert_count` is an output of this node.
    pub fn new_compact_chunks_from_selection(num_experts: usize, top_k: usize) -> Self {
        let mut value = Self::new_compact_chunks(num_experts, top_k);
        value.kernel_name = format!("expert_compact_selection_map<{num_experts},{top_k}>");
        value
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_offsets: &TensorView<u32>,
        expert_count: &TensorView<u32>,
        expert_selection: &TensorView<u32>,
        row_experts: &TensorView<u32>,
        row_sources: &TensorView<u32>,
        routed: usize,
    ) -> Result<()> {
        if self.compact_chunks {
            assert!((1..=65_535).contains(&routed));
            assert!(expert_selection.shape()[0] >= routed);
            assert!(row_experts.shape()[0] >= routed);
            assert!(row_sources.shape()[0] >= routed);
        }
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                expert_offsets,
                expert_count,
                expert_selection,
                row_experts,
                row_sources,
                &routed
            )
        )
        .block_x(512)
        .call_in(stream)?;
        Ok(())
    }
}

impl KernelLauncher for ExpertCountPrefixMapKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

impl ExpertSortMap32KernelLauncher {
    pub fn new(num_experts: usize, top_k: usize) -> Self {
        assert!(num_experts.is_multiple_of(32) && (32..=1024).contains(&num_experts));
        assert!(top_k > 0);
        Self {
            kernel_name: format!("expert_sort_map_32<{num_experts},{top_k}>"),
            num_experts,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_count: &TensorView<u32>,
        expert_offsets: &TensorView<u32>,
        expert_selection: &TensorView<u32>,
        row_experts: &TensorView<u32>,
        row_sources: &TensorView<u32>,
        routed: usize,
    ) -> Result<()> {
        assert!((1..=32).contains(&routed));
        assert!(expert_count.shape()[0] >= self.num_experts);
        assert!(expert_offsets.shape()[0] >= self.num_experts);
        assert!(expert_selection.shape()[0] >= routed);
        assert!(row_experts.shape()[0] >= routed);
        assert!(row_sources.shape()[0] >= routed);
        gpu!(
            kernels,
            &self.kernel_name,
            args:(expert_count, expert_offsets, expert_selection, row_experts, row_sources, &routed)
        )
        .block_x(self.num_experts.next_multiple_of(32))
        .call_in(stream)?;
        Ok(())
    }
}

impl KernelLauncher for ExpertSortMap32KernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

impl ExpertCountPrefixSumKernelLauncher {
    pub fn new(num_experts: usize) -> Self {
        Self {
            kernel_name: format!("expert_count_prefix_sum<{num_experts}>"),
            num_experts,
        }
    }

    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_offsets: &TensorView<u32>,
        expert_count: &TensorView<u32>,
    ) -> Result<()> {
        gpu!(kernels, &self.kernel_name, args:(expert_offsets, expert_count))
            .block_x(self.num_experts.next_multiple_of(32))
            .call_in(stream)?;

        Ok(())
    }
}

/// Warp-per-row decode router (`router_sigmoid_topk_warp`): no histogram,
/// one warp per row. Bit-identical selection to the block-wide kernel at
/// ~5x lower latency for decode batches.
pub struct SigmoidTopkRouterWarpKernelLauncher<T> {
    kernel_name: String,
    _d: PhantomData<T>,
}

impl<T: GpuDTypeSupport> SigmoidTopkRouterWarpKernelLauncher<T> {
    pub fn new(num_experts: usize, top_k: usize) -> Self {
        let kernel_name = format!("router_sigmoid_topk_warp<{num_experts},{top_k}>");
        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    /// Histogram variant: also bumps per-expert counts (the grouped decode
    /// path; expert_count_prefix_sum then produces the begin offsets).
    pub fn with_histogram(num_experts: usize, top_k: usize) -> Self {
        let kernel_name = format!("router_sigmoid_topk_warp<{num_experts},{top_k},true>");
        Self {
            kernel_name,
            _d: PhantomData,
        }
    }

    /// HISTOGRAM=true launch: takes the expert_count histogram.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_with_counts(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        expert_count: &TensorView<u32>,
        routing_scores: &TensorView<T>,
        routing_bias: &TensorView<f32>,
        routing_scale: f32,
        batch_sz: usize,
    ) -> Result<()> {
        const WARPS_PER_BLOCK: usize = 8;
        let score_stride = routing_scores.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                expert_selection,
                expert_scale,
                routing_scores,
                routing_bias,
                &routing_scale,
                &batch_sz,
                expert_count,
                &score_stride
            )
        )
        .grid_x(batch_sz.div_ceil(WARPS_PER_BLOCK))
        .block_x(WARPS_PER_BLOCK * 32)
        .call_in(stream)?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        kernels: &CudaKernels,
        stream: &Stream,
        expert_selection: &TensorView<u32>,
        expert_scale: &TensorView<f32>,
        routing_scores: &TensorView<T>,
        routing_bias: &TensorView<f32>,
        routing_scale: f32,
        batch_sz: usize,
    ) -> Result<()> {
        const WARPS_PER_BLOCK: usize = 8;
        let score_stride = routing_scores.stride()[0];
        gpu!(
            kernels,
            &self.kernel_name,
            args:(
                expert_selection,
                expert_scale,
                routing_scores,
                routing_bias,
                &routing_scale,
                &batch_sz,
                expert_selection, // unused (HISTOGRAM=false)
                &score_stride
            )
        )
        .grid_x(batch_sz.div_ceil(WARPS_PER_BLOCK))
        .block_x(WARPS_PER_BLOCK * 32)
        .call_in(stream)?;

        Ok(())
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for SigmoidTopkRouterWarpKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

impl<T: 'static + Sync + Send> KernelLauncher for SigmoidTopkRouterCountKernelLauncher<T> {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn smem(&self) -> Option<usize> {
        Some(self.smem_size())
    }
}

impl KernelLauncher for ExpertCountPrefixSumKernelLauncher {
    fn name(&self) -> &str {
        &self.kernel_name
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cuda::context::CudaContext;
    use crate::cuda::kernels::KernelCompiler;

    struct CompactRouteOutputs {
        selection: TensorView<u32>,
        scale: TensorView<f32>,
        counts: TensorView<u32>,
        ends: TensorView<u32>,
        tasks: TensorView<u32>,
        sources: TensorView<u32>,
    }

    impl CompactRouteOutputs {
        fn poisoned(stream: &Stream) -> Self {
            let rows = 32 * 8;
            Self {
                selection: TensorView::load(stream, &vec![0xdeadc0de; rows], [rows]).unwrap(),
                scale: TensorView::load(stream, &vec![f32::NAN; rows], [rows]).unwrap(),
                counts: TensorView::load(stream, &[0xdeadc0de; 384], [384]).unwrap(),
                ends: TensorView::load(stream, &[0xdeadc0de; 384], [384]).unwrap(),
                tasks: TensorView::load(stream, &vec![0xdeadc0de; rows], [rows]).unwrap(),
                sources: TensorView::load(stream, &vec![0xdeadc0de; rows], [rows]).unwrap(),
            }
        }
    }

    fn check_compact_routing(timing: bool) {
        const EXPERTS: usize = 384;
        const TOP_K: usize = 8;
        const SCORE_STRIDE: usize = EXPERTS + 16;
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let clear = ExpertCountClearKernelLauncher::new(EXPERTS);
        let router =
            SigmoidTopkRouterWarpKernelLauncher::<half::bf16>::with_histogram(EXPERTS, TOP_K);
        let plain_router = SigmoidTopkRouterWarpKernelLauncher::<half::bf16>::new(EXPERTS, TOP_K);
        let selection_map =
            ExpertCountPrefixMapKernelLauncher::new_compact_chunks_from_selection(EXPERTS, TOP_K);
        let prefix = ExpertCountPrefixMapKernelLauncher::new_compact_chunks(EXPERTS, TOP_K);
        let kernels = KernelCompiler::new([
            &clear as &dyn KernelLauncher,
            &router,
            &prefix,
            &plain_router,
            &selection_map,
        ])
        .compile()
        .unwrap()
        .load_onto_device(&ctx)
        .unwrap();
        let score_storage = TensorView::<half::bf16>::calloc(s, [32, SCORE_STRIDE]).unwrap();
        let scores = score_storage.split_at_col(16).1;
        let bias = TensorView::<f32>::calloc(s, [EXPERTS]).unwrap();
        let outputs = (0..2)
            .map(|_| CompactRouteOutputs::poisoned(s))
            .collect::<Vec<_>>();
        // Reuse poisoned metadata through sparse/dense and shrinking/growing
        // cohorts; a strided score slice exercises fused shared/router logits.
        let batches = if timing {
            vec![16, 32]
        } else {
            vec![32, 16, 17, 1, 31, 8, 32]
        };
        for bs in batches {
            let routed = bs * TOP_K;
            for family in ["repeated", "spread", "ties", "last"] {
                let values = (0..32 * SCORE_STRIDE)
                    .map(|i| {
                        let row = i / SCORE_STRIDE;
                        let col = i % SCORE_STRIDE;
                        if col < 16 {
                            return half::bf16::NAN;
                        }
                        let expert = col - 16;
                        let logit = match family {
                            "ties" => 0.0,
                            "last" if expert >= EXPERTS - TOP_K => {
                                10.0 + (expert - (EXPERTS - TOP_K)) as f32 / 16.0
                            }
                            "last" => -10.0,
                            "repeated" => ((expert * 97 % 251) as f32 - 125.0) / 32.0,
                            _ => ((row * 317 + expert * 97) % 251) as f32 / 32.0 - 3.90625,
                        };
                        half::bf16::from_f32(logit)
                    })
                    .collect::<Vec<_>>();
                let biases = (0..EXPERTS)
                    .map(|expert| {
                        if matches!(family, "ties" | "last") {
                            0.0
                        } else {
                            (expert % 13) as f32 / 128.0
                        }
                    })
                    .collect::<Vec<_>>();
                score_storage
                    .view::<half::bf16, _>([values.len()])
                    .write(s, &values)
                    .unwrap();
                bias.write(s, &biases).unwrap();
                let route = |index: usize| unsafe {
                    let out = &outputs[index];
                    clear.launch(&kernels, s, &out.counts).unwrap();
                    router
                        .launch_with_counts(
                            &kernels,
                            s,
                            &out.selection,
                            &out.scale,
                            &out.counts,
                            &scores,
                            &bias,
                            2.5,
                            bs,
                        )
                        .unwrap();
                };
                route(0);
                let original = outputs[0].selection.to_page_locked_vec(s).unwrap();
                let reference_scale = outputs[0].scale.to_page_locked_vec(s).unwrap();
                let original = original[..routed].to_vec();
                let reference_bits = reference_scale[..routed]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>();
                if family == "ties" {
                    assert!(
                        original
                            .iter()
                            .enumerate()
                            .all(|(pair, &expert)| { expert == (pair % TOP_K) as u32 })
                    );
                    assert!(
                        reference_bits
                            .iter()
                            .all(|&bits| bits == 0.3125f32.to_bits())
                    );
                }
                let mut counts = vec![0u32; EXPERTS];
                for &expert in &original {
                    assert!((expert as usize) < EXPERTS);
                    counts[expert as usize] += 1;
                }
                let mut ends = Vec::new();
                let mut row_experts = Vec::new();
                let mut tasks = Vec::new();
                for (expert, &count) in counts.iter().enumerate() {
                    let begin = row_experts.len();
                    for chunk in (0..count as usize).step_by(16) {
                        let rows = (count as usize - chunk).min(16);
                        tasks.push(
                            (begin + chunk) as u32
                                | (expert as u32) << 16
                                | ((rows - 1) as u32) << 28,
                        );
                    }
                    row_experts.extend(std::iter::repeat_n(expert as u32, count as usize));
                    ends.push(row_experts.len() as u32);
                }
                assert_eq!(row_experts.len(), routed);
                tasks.resize(routed, u32::MAX);
                let launch = |index: usize| unsafe {
                    let out = &outputs[index];
                    if index == 0 {
                        route(index);
                        prefix
                            .launch(
                                &kernels,
                                s,
                                &out.ends,
                                &out.counts,
                                &out.selection,
                                &out.tasks,
                                &out.sources,
                                routed,
                            )
                            .unwrap();
                    } else {
                        plain_router
                            .launch(
                                &kernels,
                                s,
                                &out.selection,
                                &out.scale,
                                &scores,
                                &bias,
                                2.5,
                                bs,
                            )
                            .unwrap();
                        selection_map
                            .launch(
                                &kernels,
                                s,
                                &out.ends,
                                &out.counts,
                                &out.selection,
                                &out.tasks,
                                &out.sources,
                                routed,
                            )
                            .unwrap();
                    }
                };
                let verify = |index: usize| {
                    let out = &outputs[index];
                    assert_eq!(&out.counts.to_page_locked_vec(s).unwrap()[..], &counts);
                    assert_eq!(&out.ends.to_page_locked_vec(s).unwrap()[..], &ends);
                    assert_eq!(&out.tasks.to_page_locked_vec(s).unwrap()[..routed], &tasks);
                    let selection = out.selection.to_page_locked_vec(s).unwrap();
                    let sources = out.sources.to_page_locked_vec(s).unwrap();
                    let scale = out.scale.to_page_locked_vec(s).unwrap();
                    let actual_bits = scale[..routed]
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>();
                    assert_eq!(
                        actual_bits, reference_bits,
                        "bs={bs} family={family} config={index}"
                    );
                    let mut targets = selection[..routed].to_vec();
                    targets.sort_unstable();
                    assert_eq!(targets, (0..routed as u32).collect::<Vec<_>>());
                    for pair in 0..routed {
                        let target = selection[pair] as usize;
                        assert_eq!(row_experts[target], original[pair]);
                        assert_eq!(sources[target], (pair / TOP_K) as u32);
                    }
                };
                let mut graphs = Vec::new();
                for index in 0..outputs.len() {
                    launch(index);
                    verify(index);
                    if timing {
                        s.begin_capture().unwrap();
                        launch(index);
                        graphs.push(s.end_capture().unwrap().instantiate().unwrap());
                    }
                }
                if timing {
                    for run in 0..5 {
                        for offset in 0..graphs.len() {
                            let index = (offset + run) % graphs.len();
                            for _ in 0..10 {
                                graphs[index].launch(s).unwrap();
                            }
                            s.sync().unwrap();
                            let start = ctx.device().new_event_with_timing().unwrap();
                            let end = ctx.device().new_event_with_timing().unwrap();
                            s.record_event(&start).unwrap();
                            for _ in 0..300 {
                                graphs[index].launch(s).unwrap();
                            }
                            s.record_event(&end).unwrap();
                            s.sync().unwrap();
                            let us = end.time_since(&start).unwrap().as_secs_f64() * 1e6 / 300.0;
                            verify(index);
                            println!(
                                "compact_route_timing {{\"bs\":{bs},\"family\":\"{family}\",\"config\":{index},\"run\":{run},\"us\":{us:.6},\"selected_experts_and_weight_bits_equal\":true,\"map_valid\":true}}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sigmoid_topk_compact_routing_equivalence() {
        check_compact_routing(false);
    }

    #[test]
    #[ignore = "Explicit single-GPU compact routing configuration timing"]
    fn compact_routing_configuration_timing() {
        check_compact_routing(true);
    }

    #[test]
    fn expert_count_prefix_map_compact_chunks() {
        const EXPERTS: usize = 384;
        const TOP_K: usize = 8;
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        let launcher = ExpertCountPrefixMapKernelLauncher::new_compact_chunks(EXPERTS, TOP_K);
        let kernels = KernelCompiler::new([&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let distributions = [
            vec![0u32; 2048],
            (0..2048).map(|row| (row % EXPERTS) as u32).collect(),
            (0..EXPERTS)
                .map(|expert| expert as u32)
                .chain(std::iter::repeat_n(0, 2048 - EXPERTS))
                .collect(),
            vec![(EXPERTS - 1) as u32; 520],
            vec![0u32; 512],
            (0..512).map(|row| (row % 8) as u32).collect(),
            (0..512).map(|row| (row % EXPERTS) as u32).collect(),
            (0..EXPERTS)
                .map(|expert| expert as u32)
                .chain((0..128).map(|row| (row % 8) as u32))
                .collect(),
            (0..256).map(|row| (row % EXPERTS) as u32).collect(),
            vec![(EXPERTS - 1) as u32; 512],
        ];
        // Reuse a guarded task buffer across sparse, dense, and shorter maps.
        let marker = 0x1357_2468;
        let task_storage = TensorView::load(s, &vec![marker; 2050], [2050]).unwrap();
        let tasks = task_storage.slice(1..2049);
        for original in distributions {
            let routed = original.len();
            let mut counts = vec![0u32; EXPERTS];
            for &expert in &original {
                counts[expert as usize] += 1;
            }
            let counts_t = TensorView::load(s, &counts, [EXPERTS]).unwrap();
            let offsets = TensorView::<u32>::calloc(s, [EXPERTS]).unwrap();
            let selection = TensorView::load(s, &original, [routed]).unwrap();
            let sources = TensorView::<u32>::calloc(s, [routed]).unwrap();
            unsafe {
                launcher
                    .launch(
                        &kernels, s, &offsets, &counts_t, &selection, &tasks, &sources, routed,
                    )
                    .unwrap();
            }
            let actual_tasks = tasks.to_page_locked_vec(s).unwrap();
            let targets = selection.to_page_locked_vec(s).unwrap();
            let sources = sources.to_page_locked_vec(s).unwrap();
            let ends = offsets.to_page_locked_vec(s).unwrap();
            s.sync().unwrap();
            let capacity = super::super::experts::marlin_chunk_grid_size(EXPERTS, routed);
            let mut covered = vec![None; routed];
            let mut used = 0;
            let mut begin = 0;
            for (expert, &count) in counts.iter().enumerate() {
                assert_eq!(ends[expert], begin as u32 + count);
                for row in (0..count as usize).step_by(16) {
                    let packed = actual_tasks[used];
                    let start = (packed & 0xffff) as usize;
                    let length = (packed >> 28) as usize + 1;
                    assert_eq!((packed >> 16) & 0xfff, expert as u32);
                    assert_eq!(start, begin + row);
                    assert_eq!(length, (count as usize - row).min(16));
                    for entry in &mut covered[start..start + length] {
                        assert!(entry.is_none());
                        *entry = Some(expert as u32);
                    }
                    used += 1;
                }
                begin += count as usize;
            }
            assert!(used <= capacity);
            assert!(
                actual_tasks[used..capacity]
                    .iter()
                    .all(|&task| task == u32::MAX)
            );
            let mut seen = vec![false; routed];
            for (pair, &expert) in original.iter().enumerate() {
                let target = targets[pair] as usize;
                assert!(!seen[target]);
                seen[target] = true;
                assert_eq!(covered[target], Some(expert));
                assert_eq!(sources[target], (pair / TOP_K) as u32);
            }
            assert!(seen.iter().all(|&seen| seen));
            let guarded_tasks = task_storage.to_page_locked_vec(s).unwrap();
            s.sync().unwrap();
            assert_eq!(guarded_tasks[0], marker);
            assert_eq!(guarded_tasks[2049], marker);
        }
    }

    #[test]
    fn expert_sort_map_groups_rows() {
        const NUM_EXPERTS: usize = 384;
        const TOP_K: usize = 8;

        let ctx = CudaContext::new(0).unwrap();
        let launcher = ExpertSortMap32KernelLauncher::new(NUM_EXPERTS, TOP_K);
        let kernels = KernelCompiler::new(vec![&launcher as &dyn KernelLauncher])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
        let s = ctx.main_stream();
        for routed in [16, 24, 32] {
            let selection = (0..routed)
                .map(|pair| {
                    if pair == 0 {
                        (NUM_EXPERTS - 1) as u32
                    } else {
                        ((pair * 17 + pair / 3) % 7) as u32
                    }
                })
                .collect::<Vec<_>>();
            let count = TensorView::load(s, &vec![u32::MAX; NUM_EXPERTS], [NUM_EXPERTS]).unwrap();
            let offsets = TensorView::load(s, &vec![u32::MAX; NUM_EXPERTS], [NUM_EXPERTS]).unwrap();
            let selection_t = TensorView::load(s, &selection, [routed]).unwrap();
            let row_experts = TensorView::<u32>::calloc(s, [routed]).unwrap();
            let row_sources = TensorView::<u32>::calloc(s, [routed]).unwrap();
            unsafe {
                launcher
                    .launch(
                        &kernels,
                        s,
                        &count,
                        &offsets,
                        &selection_t,
                        &row_experts,
                        &row_sources,
                        routed,
                    )
                    .unwrap();
            }

            let mut pairs = selection
                .iter()
                .copied()
                .enumerate()
                .map(|(pair, expert)| (expert, pair))
                .collect::<Vec<_>>();
            pairs.sort_unstable();
            let mut expected_count = vec![0u32; NUM_EXPERTS];
            let mut expected_offsets = vec![0u32; NUM_EXPERTS];
            let mut expected_selection = vec![0u32; routed];
            for (target, &(expert, pair)) in pairs.iter().enumerate() {
                expected_count[expert as usize] += 1;
                expected_offsets[expert as usize] = target as u32 + 1;
                expected_selection[pair] = target as u32;
            }
            let expected_experts = pairs.iter().map(|&(expert, _)| expert).collect::<Vec<_>>();
            let expected_sources = pairs
                .iter()
                .map(|&(_, pair)| (pair / TOP_K) as u32)
                .collect::<Vec<_>>();

            assert_eq!(*count.to_page_locked_vec(s).unwrap(), expected_count);
            assert_eq!(*offsets.to_page_locked_vec(s).unwrap(), expected_offsets);
            assert_eq!(
                *selection_t.to_page_locked_vec(s).unwrap(),
                expected_selection
            );
            assert_eq!(
                *row_experts.to_page_locked_vec(s).unwrap(),
                expected_experts
            );
            assert_eq!(
                *row_sources.to_page_locked_vec(s).unwrap(),
                expected_sources
            );
        }
    }
}
