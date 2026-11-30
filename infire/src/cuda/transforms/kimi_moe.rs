//! Kimi-K2 (DeepSeek-V3) sparse MoE feed-forward.
//!
//! Layout mirrors the Llama-4 [`super::moe`] path (tensor-parallel *experts*:
//! every rank holds ALL experts sliced along the intermediate dim, computes a
//! dense partial, and a single all-reduce folds the shared-expert and routed
//! partials together), but with Kimi specifics:
//!   * routed experts are INT4 `pack-quantized` (group_size 32) -> the int4
//!     WGMMA grouped GEMM ([`ExpertsInt4MatmulWgmmaLauncher`]);
//!   * routing is sigmoid scores + per-expert bias, top-k, weights normalized
//!     over the top-k and scaled by `routed_scaling_factor` (n_group=1, so the
//!     group routing is a no-op);
//!   * the shared expert is a dense bf16 MLP at `moe_intermediate_size`.

use std::{collections::HashSet, ffi::OsStr};

use cuda_jit::{DevicePtr, NcclComm, nvtx_range};
use infire_model_bundle::{
    DType, DTypeSupport, ModelBundle, ModelConfig, MoeScoringFunction, Tensor,
};

use crate::Result;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::experts::{
    ExpertsInt4MarlinDownLauncher, ExpertsInt4MarlinGateSiluLauncher,
    ExpertsInt4MatmulDecodeDirectAddTopkLauncher, ExpertsInt4MatmulDecodeDirectSiluLauncher,
    ExpertsInt4MatmulWgmmaLauncher, marlin_repack_int4_gate_up_into, marlin_repack_int4_row,
};
use crate::cuda::kernels::experts_continuation::{
    ExpertContinuationKernels, ExpertContinuationWorkspace,
};
use crate::cuda::kernels::peer_allreduce::{peer_allreduce_enabled, peer_allreduce_launch};
use crate::cuda::kernels::router::{
    ExpertCountClearKernelLauncher, ExpertCountPrefixMapKernelLauncher,
    ExpertCountPrefixSumKernelLauncher, ExpertSortMap32KernelLauncher,
    SigmoidTopkRouterCountKernelLauncher, SigmoidTopkRouterWarpKernelLauncher,
};
use crate::cuda::kernels::shuffle_for_experts::TopKShuffleKernelLauncher;
use crate::cuda::kernels::silu::SiluKernelLauncher;
use crate::cuda::kernels::unshuffle_for_experts::TopKUnshuffleKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher};
use crate::cuda::loader::CudaLoader;
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::experts::{par_fill_by_expert, par_workers};
use crate::cuda::transforms::mlp::{MlpPhase, MlpPhaseBuilder};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};
use crate::cuda::{BatchInfo, MlaSplitProfile};

/// Reinterpret an `i32` slice (how `weight_packed` is stored on disk) as `u32`
/// (what the int4 kernel / TMA expect). Bit-identical; the dequant only does
/// logical shifts/masks so signedness is irrelevant.
fn as_u32(v: &[i32]) -> &[u32] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u32, v.len()) }
}

pub struct KimiMoeBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    tp_shards: usize,
    n_experts: usize,
    top_k: usize,
    hidden_size: usize,
    moe_intermediate: usize,
    local_intermediate: usize,
    routing_scale: f32,
    canonical_fp8_continuations: bool,

    shared: MlpPhaseBuilder<C>,

    router_direct_warp: SigmoidTopkRouterWarpKernelLauncher<C>,
    // Warp-per-row router with per-expert count histogram for the grouped
    // decode path (bit-identical selection; replaces the block kernel's
    // serial thread-0 merge + prefix atomics, ~10.6 -> ~3us/layer at bs=64).
    router_warp_count: SigmoidTopkRouterWarpKernelLauncher<C>,
    router_count: SigmoidTopkRouterCountKernelLauncher<C>,
    expert_prefix_sum: ExpertCountPrefixSumKernelLauncher,
    expert_prefix_map: ExpertCountPrefixMapKernelLauncher,
    expert_prefix_map_chunks: ExpertCountPrefixMapKernelLauncher,
    expert_prefix_map_selection: ExpertCountPrefixMapKernelLauncher,
    compact_route_map: bool,
    expert_sort_map_32: ExpertSortMap32KernelLauncher,
    expert_count_clear: ExpertCountClearKernelLauncher,
    shuffle: TopKShuffleKernelLauncher<C>,
    unshuffle: TopKUnshuffleKernelLauncher<C>,
    silu: SiluKernelLauncher<C>,
    int4_gate_up: ExpertsInt4MatmulWgmmaLauncher<C>,
    int4_gate_up_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
    int4_down: ExpertsInt4MatmulWgmmaLauncher<C>,
    int4_down_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
    // Shuffle-eliding decode GEMV variants (state gathered from temp_hs /
    // sourced in routed order straight off the router's expert_selection).
    direct_gate_c4: ExpertsInt4MatmulDecodeDirectSiluLauncher<C>,
    direct_down_c4: ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C>,
    continuation_grouped: Option<[ExpertContinuationKernels<C>; 2]>,
    marlin_down: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_rows: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_chunks: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_compact_chunks: Option<[ExpertsInt4MarlinDownLauncher<C>; 3]>,
    marlin_gate_silu: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_gather: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_rows: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_rows32: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_chunks: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_compact_chunks: [ExpertsInt4MarlinGateSiluLauncher<C>; 3],
    marlin_chunk_schedule: bool,

    routing_score: TensorDescriptor,
    expert_selection: TensorDescriptor,
    expert_scale: TensorDescriptor,
    expert_hs: TensorDescriptor,
    expert_gate_up: TensorDescriptor,
    row_expert: TensorDescriptor,
    row_source: TensorDescriptor,
    temp_hs: TensorDescriptor,
    expert_metadata: TensorDescriptor,
    /// Fused [shared-expert gate_up | router logits] GEMM output
    /// ([bs, 2*local_intermediate + n_experts]); used whenever the shared
    /// expert is not side-stream overlapped.
    shared_router_out: TensorDescriptor,
}

impl<C: GpuDTypeSupport> KimiMoeBuilder<C> {
    pub fn new(cfg: &ModelConfig, max_batch_size: usize, layer_idx: usize, tp: usize) -> Self {
        let kimi = cfg.kimik2_specific.expect("Kimi config required");
        assert_eq!(
            kimi.scoring_func,
            MoeScoringFunction::Sigmoid,
            "Kimi MoE only supports sigmoid scoring"
        );
        assert!(
            kimi.norm_topk_prob,
            "Kimi MoE requires normalized top-k probabilities"
        );
        let tp_shards = tp.max(1);

        let n_experts = kimi.n_routed_experts;
        let top_k = kimi.num_experts_per_tok;
        let hidden = cfg.hidden_size;
        let moe_im = kimi.moe_intermediate_size;

        assert_eq!(
            moe_im % tp_shards,
            0,
            "moe_intermediate_size must be divisible by tensor parallel shards"
        );
        let local_intermediate = moe_im / tp_shards;
        let routed_max = max_batch_size * top_k;
        let int4_wgmmas = kimi_int4_wgmmas(n_experts, tp_shards);
        let marlin_gate = ExpertsInt4MarlinGateSiluLauncher::with_config(n_experts, 256, 4, 2, 8);
        let marlin_gate_gather = marlin_gate.clone().with_state_gather();
        let marlin_gate_chunks = marlin_gate
            .clone()
            .with_state_gather()
            .with_chunk_schedule();
        // Preserve the four-stage compact gate outside the eligible FP8 decode
        // ranges. Its two-stage sibling uses less shared memory per CTA.
        let marlin_gate_compact_chunks = [0, 1, 2].map(|variant| {
            let gate = ExpertsInt4MarlinGateSiluLauncher::with_config(
                n_experts,
                if variant == 2 { 512 } else { 256 },
                if variant == 0 { 4 } else { 2 },
                2,
                8,
            )
            .with_state_gather()
            .with_compact_chunk_schedule();
            if variant == 2 {
                gate.with_tma_weights()
            } else {
                gate
            }
        });
        let marlin_gate_rows =
            ExpertsInt4MarlinGateSiluLauncher::with_config(n_experts, 256, 3, 2, 8)
                .with_state_gather()
                .with_row_schedule();
        let marlin_gate_rows32 =
            ExpertsInt4MarlinGateSiluLauncher::with_config(n_experts, 256, 3, 2, 8)
                .with_state_gather()
                .with_row_schedule()
                .with_col_tile(32);
        let marlin_down = (local_intermediate <= 512).then(|| {
            ExpertsInt4MarlinDownLauncher::with_config(n_experts, local_intermediate, 256, 3, 1)
        });
        let marlin_down_rows = marlin_down.clone().map(|down| down.with_row_schedule());
        let marlin_down_chunks = marlin_down.clone().map(|down| down.with_chunk_schedule());
        let marlin_down_compact_chunks = marlin_down_chunks.clone().map(|down| {
            let compact = ExpertsInt4MarlinDownLauncher::with_config(
                n_experts,
                local_intermediate,
                256,
                4,
                1,
            )
            .with_compact_chunk_schedule();
            [
                down.with_compact_chunk_schedule(),
                compact.clone(),
                if local_intermediate == 256 {
                    compact.with_tma_weights()
                } else {
                    compact
                },
            ]
        });
        let marlin_chunk_schedule =
            marlin_chunk_schedule_enabled(std::env::var_os("INFIRE_MOE_MARLIN_CHUNK").as_deref());
        let compact_route_map = tp_shards == 8
            && n_experts == 384
            && top_k == 8
            && std::env::var_os("INFIRE_MOE_COMPACT_ROUTE").as_deref() != Some(OsStr::new("0"));

        // Grouped continuations reuse the native BF16 arithmetic and the existing
        // routed arena. Other geometries retain their established launchers.
        let continuation_grouped = (crate::arch::kimi_fp8_cache_enabled()
            && C::DTYPE == DType::Bfloat16
            && n_experts == 384
            && top_k == 8
            && hidden == 7168
            && moe_im == 2048
            && (tp_shards == 8 || (cfg!(test) && tp_shards == 4)))
            .then(|| {
                [2, 4].map(|rows| ExpertContinuationKernels::new(n_experts, top_k, hidden, rows))
            });

        Self {
            layer_idx,
            tp_shards,
            n_experts,
            top_k,
            hidden_size: hidden,
            moe_intermediate: moe_im,
            local_intermediate,
            routing_scale: kimi.routed_scaling_factor,
            canonical_fp8_continuations: crate::arch::kimi_fp8_cache_enabled(),

            // Shared expert: dense bf16 MLP at moe_intermediate_size. Defers its
            // all-reduce so it can be folded with the routed-expert reduction.
            shared: MlpPhaseBuilder::new_with_intermediate(
                cfg,
                max_batch_size,
                layer_idx,
                "mlp.shared_experts",
                tp_shards,
                true,
                moe_im * kimi.n_shared_experts,
                "shared_gate_up",
            )
            .with_fused_peer(),

            router_direct_warp: SigmoidTopkRouterWarpKernelLauncher::new(n_experts, top_k),
            router_warp_count: SigmoidTopkRouterWarpKernelLauncher::with_histogram(
                n_experts, top_k,
            ),
            router_count: SigmoidTopkRouterCountKernelLauncher::new(n_experts, top_k),
            expert_prefix_sum: ExpertCountPrefixSumKernelLauncher::new(n_experts),
            expert_prefix_map: ExpertCountPrefixMapKernelLauncher::new(n_experts, top_k),
            expert_prefix_map_chunks: ExpertCountPrefixMapKernelLauncher::new_compact_chunks(
                n_experts, top_k,
            ),
            expert_prefix_map_selection:
                ExpertCountPrefixMapKernelLauncher::new_compact_chunks_from_selection(
                    n_experts, top_k,
                ),
            compact_route_map,
            expert_sort_map_32: ExpertSortMap32KernelLauncher::new(n_experts, top_k),
            expert_count_clear: ExpertCountClearKernelLauncher::new(n_experts),
            shuffle: TopKShuffleKernelLauncher::new(hidden, top_k),
            unshuffle: TopKUnshuffleKernelLauncher::new(hidden, top_k),
            silu: SiluKernelLauncher::new(local_intermediate),
            // Prefill grouped GEMM: the kernel is occupancy/latency-bound (single
            // wide tile => 1 block/SM, ~13% occupancy). Dropping the ring depth to
            // 3 shrinks smem under the 114 KB threshold so 2 blocks/SM co-reside,
            // giving a second independent WGMMA warpgroup to hide the dequant
            // stalls. Measures ~1.37x (gate_up) / ~1.62x (down) over the depth-4
            // default on the Kimi-K2 expert shapes (M=16384, N=2048/7168).
            int4_gate_up: int4_wgmmas.gate_up,
            int4_gate_up_large: int4_wgmmas.gate_up_large,
            int4_down: int4_wgmmas.down,
            int4_down_large: int4_wgmmas.down_large,
            direct_gate_c4: ExpertsInt4MatmulDecodeDirectSiluLauncher::new_c4(n_experts, top_k),
            direct_down_c4: ExpertsInt4MatmulDecodeDirectAddTopkLauncher::new(n_experts, top_k),
            continuation_grouped,
            marlin_down,
            marlin_down_rows,
            marlin_down_chunks,
            marlin_down_compact_chunks,
            marlin_gate_silu: marlin_gate,
            marlin_gate_silu_gather: marlin_gate_gather,
            marlin_gate_silu_rows: marlin_gate_rows,
            marlin_gate_silu_rows32: marlin_gate_rows32,
            marlin_gate_silu_chunks: marlin_gate_chunks,
            marlin_gate_silu_compact_chunks: marlin_gate_compact_chunks,
            marlin_chunk_schedule,

            routing_score: TensorDescriptor::new("routing", C::DTYPE, [max_batch_size, n_experts]),
            expert_selection: TensorDescriptor::new("expert_select", u32::DTYPE, [routed_max]),
            expert_scale: TensorDescriptor::new("expert_scale", f32::DTYPE, [routed_max]),
            expert_hs: TensorDescriptor::new("expert_hs", C::DTYPE, [routed_max, hidden]),
            expert_gate_up: TensorDescriptor::new(
                "expert_gate_up",
                C::DTYPE,
                [routed_max, 2 * local_intermediate],
            ),
            row_expert: TensorDescriptor::new("expert_row_expert", u32::DTYPE, [routed_max]),
            row_source: TensorDescriptor::new("expert_row_source", u32::DTYPE, [routed_max]),
            temp_hs: TensorDescriptor::new("temp_hs", C::DTYPE, [max_batch_size, hidden]),
            expert_metadata: TensorDescriptor::new("expert_metadata", u32::DTYPE, [2 * n_experts]),
            shared_router_out: TensorDescriptor::new(
                "shared_router_out",
                C::DTYPE,
                [max_batch_size, 2 * local_intermediate + n_experts],
            ),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for KimiMoeBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut kernels = self.shared.required_kernels();
        kernels.insert(&self.router_direct_warp as &dyn KernelLauncher);
        kernels.insert(&self.router_warp_count as &dyn KernelLauncher);
        kernels.insert(&self.router_count as &dyn KernelLauncher);
        kernels.insert(&self.expert_prefix_sum as &dyn KernelLauncher);
        kernels.insert(&self.expert_prefix_map as &dyn KernelLauncher);
        kernels.insert(&self.expert_prefix_map_chunks as &dyn KernelLauncher);
        if self.compact_route_map {
            kernels.insert(&self.expert_prefix_map_selection as &dyn KernelLauncher);
        }
        kernels.insert(&self.expert_sort_map_32 as &dyn KernelLauncher);
        kernels.insert(&self.expert_count_clear as &dyn KernelLauncher);
        kernels.insert(&self.shuffle as &dyn KernelLauncher);
        kernels.insert(&self.unshuffle as &dyn KernelLauncher);
        kernels.insert(&self.silu as &dyn KernelLauncher);
        kernels.insert(&self.int4_gate_up as &dyn KernelLauncher);
        if let Some(int4_gate_up_large) = &self.int4_gate_up_large {
            kernels.insert(int4_gate_up_large as &dyn KernelLauncher);
        }
        kernels.insert(&self.int4_down as &dyn KernelLauncher);
        if let Some(int4_down_large) = &self.int4_down_large {
            kernels.insert(int4_down_large as &dyn KernelLauncher);
        }
        kernels.insert(&self.direct_gate_c4 as &dyn KernelLauncher);
        kernels.insert(&self.direct_down_c4 as &dyn KernelLauncher);
        if let Some(variants) = &self.continuation_grouped {
            for grouped in variants {
                kernels.extend(grouped.required_kernels());
            }
        }
        if let Some(marlin_down) = &self.marlin_down {
            kernels.insert(marlin_down as &dyn KernelLauncher);
        }
        if let Some(marlin_down_rows) = &self.marlin_down_rows {
            kernels.insert(marlin_down_rows as &dyn KernelLauncher);
        }
        if let Some(marlin_down_chunks) = &self.marlin_down_chunks {
            kernels.insert(marlin_down_chunks as &dyn KernelLauncher);
        }
        kernels.insert(&self.marlin_gate_silu as &dyn KernelLauncher);
        kernels.insert(&self.marlin_gate_silu_gather as &dyn KernelLauncher);
        kernels.insert(&self.marlin_gate_silu_rows as &dyn KernelLauncher);
        kernels.insert(&self.marlin_gate_silu_rows32 as &dyn KernelLauncher);
        kernels.insert(&self.marlin_gate_silu_chunks as &dyn KernelLauncher);
        for gate in &self.marlin_gate_silu_compact_chunks {
            kernels.insert(gate as &dyn KernelLauncher);
        }
        if let Some(downs) = &self.marlin_down_compact_chunks {
            for down in downs {
                kernels.insert(down as &dyn KernelLauncher);
            }
        }
        kernels
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut tensors = self.shared.required_compute_tensors();
        tensors.extend([
            &self.routing_score,
            &self.expert_selection,
            &self.expert_scale,
            &self.expert_hs,
            &self.expert_gate_up,
            &self.row_expert,
            &self.row_source,
            &self.temp_hs,
            &self.expert_metadata,
            &self.shared_router_out,
        ]);
        tensors
    }
}

struct KimiMoePhase<C: GpuDTypeSupport> {
    layer_idx: usize,
    tp_shards: usize,
    n_experts: usize,
    top_k: usize,
    local_intermediate: usize,
    routing_scale: f32,
    canonical_fp8_continuations: bool,

    shared: MlpPhase<C>,

    router_direct_warp: SigmoidTopkRouterWarpKernelLauncher<C>,
    router_warp_count: SigmoidTopkRouterWarpKernelLauncher<C>,
    router_count: SigmoidTopkRouterCountKernelLauncher<C>,
    expert_prefix_sum: ExpertCountPrefixSumKernelLauncher,
    expert_prefix_map: ExpertCountPrefixMapKernelLauncher,
    expert_prefix_map_chunks: ExpertCountPrefixMapKernelLauncher,
    expert_prefix_map_selection: ExpertCountPrefixMapKernelLauncher,
    compact_route_map: bool,
    expert_sort_map_32: ExpertSortMap32KernelLauncher,
    expert_count_clear: ExpertCountClearKernelLauncher,
    shuffle: TopKShuffleKernelLauncher<C>,
    unshuffle: TopKUnshuffleKernelLauncher<C>,
    silu: SiluKernelLauncher<C>,
    int4_gate_up: ExpertsInt4MatmulWgmmaLauncher<C>,
    int4_gate_up_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
    int4_down: ExpertsInt4MatmulWgmmaLauncher<C>,
    int4_down_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
    direct_gate_c4: ExpertsInt4MatmulDecodeDirectSiluLauncher<C>,
    direct_down_c4: ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C>,
    continuation_grouped: Option<[ExpertContinuationKernels<C>; 2]>,
    marlin_down: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_rows: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_chunks: Option<ExpertsInt4MarlinDownLauncher<C>>,
    marlin_down_compact_chunks: Option<[ExpertsInt4MarlinDownLauncher<C>; 3]>,
    marlin_gate_silu: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_gather: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_rows: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_rows32: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_chunks: ExpertsInt4MarlinGateSiluLauncher<C>,
    marlin_gate_silu_compact_chunks: [ExpertsInt4MarlinGateSiluLauncher<C>; 3],
    marlin_chunk_schedule: bool,

    router_weight: Vec<TensorView<C>>,
    router_bias: Vec<TensorView<f32>>,
    gate_up_packed: Vec<TensorView<u32>>,
    gate_up_scale: Vec<TensorView<C>>,
    // NOTE: `*_packed` hold the MARLIN fragment-order layout (converted at
    // load, `marlin_repack_int4_*`): every int4 consumer (prefill WGMMA
    // dequant, decode GEMVs, batched-decode marlin kernels) reads it.
    down_packed: Vec<TensorView<u32>>,
    down_scale: Vec<TensorView<C>>,

    temp_hs: Vec<TensorView<C>>,
    routing_score: Vec<TensorView<C>>,
    expert_selection: Vec<TensorView<u32>>,
    expert_scale: Vec<TensorView<f32>>,
    expert_hs: Vec<TensorView<C>>,
    expert_gate_up: Vec<TensorView<C>>,
    row_expert: Vec<TensorView<u32>>,
    row_source: Vec<TensorView<u32>>,
    expert_count: Vec<TensorView<u32>>,
    expert_offsets: Vec<TensorView<u32>>,

    /// Fused [shared gate (itp) | up (itp) | router (n_experts)] weight
    /// ([2*local_intermediate + n_experts, hidden]) and GEMM output arena.
    shared_router_w: Vec<TensorView<C>>,
    shared_router_out: Vec<TensorView<C>>,
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for KimiMoeBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let tp = gpu.len();
        assert_eq!(tp, s.tp_shards, "tensor parallel shard count mismatch");

        let n_experts = s.n_experts;
        let hidden = s.hidden_size;
        let itp = s.local_intermediate;
        let im = s.moe_intermediate;
        let h8 = hidden / 8;
        let h32 = hidden / 32;
        let im8 = im / 8;
        let im32 = im / 32;
        let i8 = itp / 8;
        let i32_ = itp / 32;

        let prefix = |suffix: &str| format!("layers.{}.mlp.{suffix}", s.layer_idx);

        // Router weight + bias, replicated on every rank (each rank routes its
        // own bit-identical temp_hs locally; routing is deterministic).
        let router_tensor =
            A::get_prefixed_tensor(bundle, prefix("gate.weight"), &[n_experts, hidden])?;
        let router_data: &[C] = router_tensor.data()?;
        let bias_tensor =
            A::get_prefixed_tensor(bundle, prefix("gate.e_score_correction_bias"), &[n_experts])?;
        let bias_data: &[f32] = bias_tensor.data()?;

        // Shared-expert gate/up (host slices) for the fused [gate|up|router]
        // decode weight: one nvjet K=hidden GEMM replaces two (nvjet runs a
        // ~12-13us latency floor per K=7168 kernel at decode shapes regardless
        // of N, so the pair cost ~24us serial; fused ~13.5us).
        let shared_full_im = s.shared.full_intermediate();
        let shared_gate_t = A::get_prefixed_tensor(
            bundle,
            format!("layers.{}.mlp.shared_experts.gate_proj.weight", s.layer_idx),
            &[shared_full_im, hidden],
        )?;
        let shared_up_t = A::get_prefixed_tensor(
            bundle,
            format!("layers.{}.mlp.shared_experts.up_proj.weight", s.layer_idx),
            &[shared_full_im, hidden],
        )?;
        let shared_gate: &[C] = shared_gate_t.data()?;
        let shared_up: &[C] = shared_up_t.data()?;

        // Prefetch every expert's packed weights + scales on this (main) thread
        // (ModelBundle is !Sync), then slice-gather per shard.
        let fetch = |suffix: &str, rows: usize, cols: usize| -> Result<Vec<Tensor>> {
            (0..n_experts)
                .map(|e| {
                    A::get_prefixed_tensor(
                        bundle,
                        format!("layers.{}.mlp.experts.{e}.{suffix}", s.layer_idx),
                        &[rows, cols],
                    )
                })
                .collect()
        };

        let gate_pt = fetch("gate_proj.weight_packed", im, h8)?;
        let up_pt = fetch("up_proj.weight_packed", im, h8)?;
        let down_pt = fetch("down_proj.weight_packed", hidden, im8)?;
        let gate_st = fetch("gate_proj.weight_scale", im, h32)?;
        let up_st = fetch("up_proj.weight_scale", im, h32)?;
        let down_st = fetch("down_proj.weight_scale", hidden, im32)?;

        let gate_p: Vec<&[i32]> = gate_pt
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;
        let up_p: Vec<&[i32]> = up_pt
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;
        let down_p: Vec<&[i32]> = down_pt
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;
        let gate_sc: Vec<&[C]> = gate_st
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;
        let up_sc: Vec<&[C]> = up_st
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;
        let down_sc: Vec<&[C]> = down_st
            .iter()
            .map(|t| t.data().map_err(Into::into))
            .collect::<Result<_>>()?;

        let routing_score_desc = &s.routing_score;
        let shared_router_out_desc = &s.shared_router_out;
        let expert_selection_desc = &s.expert_selection;
        let expert_scale_desc = &s.expert_scale;
        let expert_hs_desc = &s.expert_hs;
        let expert_gate_up_desc = &s.expert_gate_up;
        let row_expert_desc = &s.row_expert;
        let row_source_desc = &s.row_source;
        let temp_hs_desc = &s.temp_hs;
        let expert_metadata_desc = &s.expert_metadata;

        struct Shard<C: GpuDTypeSupport> {
            router_weight: TensorView<C>,
            router_bias: TensorView<f32>,
            gate_up_packed: TensorView<u32>,
            gate_up_scale: TensorView<C>,
            down_packed: TensorView<u32>,
            down_scale: TensorView<C>,
            temp_hs: TensorView<C>,
            routing_score: TensorView<C>,
            expert_selection: TensorView<u32>,
            expert_scale: TensorView<f32>,
            expert_hs: TensorView<C>,
            expert_gate_up: TensorView<C>,
            row_expert: TensorView<u32>,
            row_source: TensorView<u32>,
            expert_count: TensorView<u32>,
            expert_offsets: TensorView<u32>,
            shared_router_w: TensorView<C>,
            shared_router_out: TensorView<C>,
        }

        let shards = gpu.try_par_map(|shard, gpu| {
            let stream = gpu.main_stream();
            let workers = par_workers(tp);

            let router_bias = TensorView::load(stream, bias_data, [n_experts])?;

            // Fused [gate shard | up shard | router] weight ([2*itp + E, h]).
            let mut fused_w = Vec::with_capacity((2 * itp + n_experts) * hidden);
            let goff = shard * itp * hidden;
            fused_w.extend_from_slice(&shared_gate[goff..goff + itp * hidden]);
            fused_w.extend_from_slice(&shared_up[goff..goff + itp * hidden]);
            fused_w.extend_from_slice(router_data);
            let shared_router_w =
                TensorView::load(stream, &fused_w, [2 * itp + n_experts, hidden])?;
            let router_weight = shared_router_w.slice(2 * itp..);

            // gate_up packed [n_experts, 2*itp, h8]: this shard's gate rows then
            // up rows (each the [shard*itp, (shard+1)*itp) intermediate slice).
            // The int4 weights are stored MARLIN-ORDER (fragment-order
            // nibbles within each 32-wide scale group; rows stay contiguous):
            // every int4 consumer (prefill WGMMA dequant, decode GEMVs, the
            // batched-decode marlin kernels) reads this one layout.
            let gu = par_fill_by_expert(n_experts, 2 * itp * h8, workers, |e, c| {
                let lo = shard * itp * h8;
                marlin_repack_int4_gate_up_into(
                    &as_u32(gate_p[e])[lo..lo + itp * h8],
                    &as_u32(up_p[e])[lo..lo + itp * h8],
                    c,
                    itp,
                    hidden,
                );
            });
            let gu_s = par_fill_by_expert(n_experts, 2 * itp * h32, workers, |e, c: &mut [C]| {
                let lo = shard * itp * h32;
                c[..itp * h32].copy_from_slice(&gate_sc[e][lo..lo + itp * h32]);
                c[itp * h32..].copy_from_slice(&up_sc[e][lo..lo + itp * h32]);
            });
            // down packed [n_experts, hidden, i8]: per-row K-slice of
            // [hidden, im8], marlin-repacked (k is local to the shard slice;
            // the scale-group boundary aligns since i8 % 4 == 0).
            let dn = par_fill_by_expert(n_experts, hidden * i8, workers, |e, c| {
                let src = as_u32(down_p[e]);
                for h in 0..hidden {
                    let lo = h * im8 + shard * i8;
                    marlin_repack_int4_row(&src[lo..lo + i8], h, itp, c);
                }
            });
            let dn_s = par_fill_by_expert(n_experts, hidden * i32_, workers, |e, c: &mut [C]| {
                let src = down_sc[e];
                for h in 0..hidden {
                    let lo = h * im32 + shard * i32_;
                    c[h * i32_..(h + 1) * i32_].copy_from_slice(&src[lo..lo + i32_]);
                }
            });

            let gate_up_packed = TensorView::<u32>::load(stream, &gu, [n_experts, 2 * itp, h8])?;
            let gate_up_scale = TensorView::<C>::load(stream, &gu_s, [n_experts, 2 * itp, h32])?;
            let down_packed = TensorView::<u32>::load(stream, &dn, [n_experts, hidden, i8])?;
            let down_scale = TensorView::<C>::load(stream, &dn_s, [n_experts, hidden, i32_])?;
            gpu.sync()?;

            let metadata = gpu.tensors.get_tensor(expert_metadata_desc);
            let (count, offsets) = metadata.split_at_col(n_experts);

            Ok(Shard {
                router_weight,
                router_bias,
                gate_up_packed,
                gate_up_scale,
                down_packed,
                down_scale,
                temp_hs: gpu.tensors.get_tensor(temp_hs_desc),
                routing_score: gpu.tensors.get_tensor(routing_score_desc),
                expert_selection: gpu.tensors.get_tensor(expert_selection_desc),
                expert_scale: gpu.tensors.get_tensor(expert_scale_desc),
                expert_hs: gpu.tensors.get_tensor(expert_hs_desc),
                expert_gate_up: gpu.tensors.get_tensor(expert_gate_up_desc),
                row_expert: gpu.tensors.get_tensor(row_expert_desc),
                row_source: gpu.tensors.get_tensor(row_source_desc),
                expert_count: count,
                expert_offsets: offsets,
                shared_router_w,
                shared_router_out: gpu.tensors.get_tensor(shared_router_out_desc),
            })
        })?;

        let mut router_weight = Vec::with_capacity(tp);
        let mut router_bias = Vec::with_capacity(tp);
        let mut gate_up_packed = Vec::with_capacity(tp);
        let mut gate_up_scale = Vec::with_capacity(tp);
        let mut down_packed = Vec::with_capacity(tp);
        let mut down_scale = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);
        let mut routing_score = Vec::with_capacity(tp);
        let mut expert_selection = Vec::with_capacity(tp);
        let mut expert_scale = Vec::with_capacity(tp);
        let mut expert_hs = Vec::with_capacity(tp);
        let mut expert_gate_up = Vec::with_capacity(tp);
        let mut row_expert = Vec::with_capacity(tp);
        let mut row_source = Vec::with_capacity(tp);
        let mut expert_count = Vec::with_capacity(tp);
        let mut expert_offsets = Vec::with_capacity(tp);
        let mut shared_router_w = Vec::with_capacity(tp);
        let mut shared_router_out = Vec::with_capacity(tp);

        for shard in shards {
            router_weight.push(shard.router_weight);
            router_bias.push(shard.router_bias);
            gate_up_packed.push(shard.gate_up_packed);
            gate_up_scale.push(shard.gate_up_scale);
            down_packed.push(shard.down_packed);
            down_scale.push(shard.down_scale);
            temp_hs.push(shard.temp_hs);
            routing_score.push(shard.routing_score);
            expert_selection.push(shard.expert_selection);
            expert_scale.push(shard.expert_scale);
            expert_hs.push(shard.expert_hs);
            expert_gate_up.push(shard.expert_gate_up);
            row_expert.push(shard.row_expert);
            row_source.push(shard.row_source);
            expert_count.push(shard.expert_count);
            expert_offsets.push(shard.expert_offsets);
            shared_router_w.push(shard.shared_router_w);
            shared_router_out.push(shard.shared_router_out);
        }

        let mut shared = s.shared.load_concrete::<A>(bundle, gpu)?;
        shared.replace_gate_up_proj(shared_router_w.iter().map(|w| w.slice(..2 * itp)).collect());

        Ok(Box::new(KimiMoePhase {
            layer_idx: s.layer_idx,
            tp_shards: s.tp_shards,
            n_experts: s.n_experts,
            top_k: s.top_k,
            local_intermediate: s.local_intermediate,
            routing_scale: s.routing_scale,
            canonical_fp8_continuations: s.canonical_fp8_continuations,

            shared,

            router_direct_warp: s.router_direct_warp,
            router_warp_count: s.router_warp_count,
            router_count: s.router_count,
            expert_prefix_sum: s.expert_prefix_sum,
            expert_prefix_map: s.expert_prefix_map,
            expert_prefix_map_chunks: s.expert_prefix_map_chunks,
            expert_prefix_map_selection: s.expert_prefix_map_selection,
            compact_route_map: s.compact_route_map,
            expert_sort_map_32: s.expert_sort_map_32,
            expert_count_clear: s.expert_count_clear,
            shuffle: s.shuffle,
            unshuffle: s.unshuffle,
            silu: s.silu,
            int4_gate_up: s.int4_gate_up,
            int4_gate_up_large: s.int4_gate_up_large,
            int4_down: s.int4_down,
            int4_down_large: s.int4_down_large,
            marlin_down: s.marlin_down,
            marlin_down_rows: s.marlin_down_rows,
            marlin_down_chunks: s.marlin_down_chunks,
            marlin_down_compact_chunks: s.marlin_down_compact_chunks,
            marlin_gate_silu: s.marlin_gate_silu,
            marlin_gate_silu_gather: s.marlin_gate_silu_gather,
            marlin_gate_silu_rows: s.marlin_gate_silu_rows,
            marlin_gate_silu_rows32: s.marlin_gate_silu_rows32,
            marlin_gate_silu_chunks: s.marlin_gate_silu_chunks,
            marlin_gate_silu_compact_chunks: s.marlin_gate_silu_compact_chunks,
            marlin_chunk_schedule: s.marlin_chunk_schedule,
            direct_gate_c4: s.direct_gate_c4,
            direct_down_c4: s.direct_down_c4,
            continuation_grouped: s.continuation_grouped,

            router_weight,
            router_bias,
            gate_up_packed,
            gate_up_scale,
            down_packed,
            down_scale,

            temp_hs,
            routing_score,
            expert_selection,
            expert_scale,
            expert_hs,
            expert_gate_up,
            row_expert,
            row_source,
            expert_count,
            expert_offsets,

            shared_router_w,
            shared_router_out,
        }))
    }
}

/// Batch-size cutoff for grouped-prefill dispatch. Batches with no generated
/// prefill groups retain the existing Marlin/direct dispatch, including small
/// prefill, sampling, mixed Token/Continue, and all-Continue submissions.
const DECODE_BATCH_THRESHOLD: usize = 16;

/// Routed-row count at which decode switches gate_up to the marlin fused
/// gate_up+silu kernel (tensor cores). The per-row GEMV pair stays below this.
const DECODE_WGMMA_GATE_MIN_ROWS: usize = 16;

/// Chunk scheduling is the production default. Only the exact string `0`
/// restores the previous row/expert-scheduled decode path.
fn marlin_chunk_schedule_enabled(value: Option<&OsStr>) -> bool {
    value != Some(OsStr::new("0"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MarlinGateSchedule {
    Plain,
    Gather,
    Rows,
    Rows32,
    Chunks64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MarlinDownSchedule {
    Experts,
    Rows,
    Chunks,
}

impl MarlinGateSchedule {
    fn down_schedule(self) -> MarlinDownSchedule {
        match self {
            Self::Plain | Self::Gather => MarlinDownSchedule::Experts,
            Self::Rows | Self::Rows32 => MarlinDownSchedule::Rows,
            Self::Chunks64 => MarlinDownSchedule::Chunks,
        }
    }

    fn uses_compact_chunks(self, routed_rows: usize) -> bool {
        // The prefix-map path can emit packed tasks in its existing graph node.
        // The <=32-routed sort-map path still emits an inverse row/expert map.
        self == Self::Chunks64 && routed_rows > 32
    }
}

fn marlin_gate_schedule(
    chunk_schedule: bool,
    no_prefill_groups: bool,
    batch_size: usize,
    routed_rows: usize,
) -> Option<MarlinGateSchedule> {
    if routed_rows < DECODE_WGMMA_GATE_MIN_ROWS {
        None
    } else if !no_prefill_groups {
        Some(MarlinGateSchedule::Plain)
    } else if chunk_schedule && (32..=65_535).contains(&routed_rows) {
        Some(if batch_size <= 64 {
            MarlinGateSchedule::Chunks64
        } else {
            MarlinGateSchedule::Gather
        })
    } else if routed_rows == 16 {
        Some(MarlinGateSchedule::Rows32)
    } else if routed_rows <= 64 {
        Some(MarlinGateSchedule::Rows)
    } else {
        Some(MarlinGateSchedule::Gather)
    }
}

// Keep hot experts' 16-row tiles independently schedulable in the measured
// FP8 TP8 graph regime. Token/mixed submissions, other cache precision and
// topologies, non-Fixed profiles, and the chunk opt-out keep their old policy.
fn fp8_large_decode_chunks(
    fp8_cache: bool,
    chunk_schedule: bool,
    tp_shards: usize,
    top_k: usize,
    batch: BatchInfo,
) -> bool {
    fp8_cache
        && chunk_schedule
        && tp_shards == 8
        && top_k == 8
        && batch.mla_split_profile == MlaSplitProfile::Fixed
        && batch.graph_decode_eligible()
        && batch.max_attn == batch.size
        && (65..=256).contains(&batch.size)
}

// Use TMA gate/down staging for eligible FP8 decode batches 16..=256.
// Existing routing, task schedules, overlap policy and other fallbacks are preserved.
fn fp8_tma_decode_experts(
    fp8_cache: bool,
    chunk_schedule: bool,
    tp_shards: usize,
    top_k: usize,
    batch: BatchInfo,
) -> bool {
    fp8_cache
        && chunk_schedule
        && tp_shards == 8
        && top_k == 8
        && batch.mla_split_profile == MlaSplitProfile::Fixed
        && batch.graph_decode_eligible()
        && batch.max_attn == batch.size
        && (16..=256).contains(&batch.size)
}

#[derive(Clone, Copy)]
struct KimiInt4WgmmaConfig {
    bm: usize,
    stride_n: usize,
    q_size: usize,
    consumers: usize,
}

struct KimiInt4Wgmmas<C: GpuDTypeSupport> {
    gate_up: ExpertsInt4MatmulWgmmaLauncher<C>,
    gate_up_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
    down: ExpertsInt4MatmulWgmmaLauncher<C>,
    down_large: Option<ExpertsInt4MatmulWgmmaLauncher<C>>,
}

fn kimi_int4_config(
    bm: usize,
    stride_n: usize,
    q_size: usize,
    consumers: usize,
) -> KimiInt4WgmmaConfig {
    KimiInt4WgmmaConfig {
        bm,
        stride_n,
        q_size,
        consumers,
    }
}

fn kimi_int4_wgmma<C: GpuDTypeSupport>(
    n_experts: usize,
    config: KimiInt4WgmmaConfig,
) -> ExpertsInt4MatmulWgmmaLauncher<C> {
    ExpertsInt4MatmulWgmmaLauncher::with_consumers(
        n_experts,
        config.bm,
        config.stride_n,
        config.q_size,
        config.consumers,
    )
}

fn kimi_int4_wgmmas<C: GpuDTypeSupport>(n_experts: usize, tp_shards: usize) -> KimiInt4Wgmmas<C> {
    let small = kimi_int4_config(64, 128, 3, 1);
    let gate_up_large = kimi_int4_config(128, 128, 4, 1);
    let down_large = kimi_int4_config(128, 64, 3, 1);

    match tp_shards {
        4 => KimiInt4Wgmmas {
            gate_up: kimi_int4_wgmma(n_experts, gate_up_large),
            gate_up_large: None,
            down: kimi_int4_wgmma(n_experts, down_large),
            down_large: None,
        },
        8 => KimiInt4Wgmmas {
            gate_up: kimi_int4_wgmma(n_experts, small),
            gate_up_large: Some(kimi_int4_wgmma(n_experts, gate_up_large)),
            down: kimi_int4_wgmma(n_experts, small),
            down_large: Some(kimi_int4_wgmma(n_experts, down_large)),
        },
        _ => KimiInt4Wgmmas {
            gate_up: kimi_int4_wgmma(n_experts, small),
            gate_up_large: None,
            down: kimi_int4_wgmma(n_experts, small),
            down_large: None,
        },
    }
}

fn kimi_int4_use_large(batch: BatchInfo) -> bool {
    batch.prefill_groups > 0 && batch.size >= 16_384
}

fn moe_overlap_shared(tp_shards: usize, batch: BatchInfo, marlin_chunk_schedule: bool) -> bool {
    #[cfg(test)]
    if tp_shards == 8 && batch.graph_decode_eligible() {
        match crate::cuda::dispatch_bench::shared_override() {
            1 => return true,
            2 => return false,
            _ => {}
        }
    }
    if tp_shards == 8 && batch.prefill_groups == 0 {
        // The compact chunk path wins with side-stream shared-expert overlap
        // at BS16..64 across FP8/BF16 KV and uniform/asymmetric histories.
        // BS8..15 and BS65+ retain fused shared/router execution. Like routed-MoE
        // dispatch, this depends on the absence of prefill groups, not CUDA graph
        // admission or request data.
        return if marlin_chunk_schedule {
            batch.size < 8 || (16..=64).contains(&batch.size)
        } else {
            // Exact chunk opt-out preserves the original row/expert policy.
            batch.size <= DECODE_BATCH_THRESHOLD
        };
    }
    tp_shards == 4 && batch.prefill_groups > 0 && batch.size > DECODE_BATCH_THRESHOLD
}

fn fp8_continuation_rows(enabled: bool, batch: BatchInfo, top_k: usize) -> usize {
    let rows = batch.max_attn.min(batch.size);
    if enabled
        && batch.mla_split_profile == MlaSplitProfile::Fixed
        && top_k == 8
        && rows <= 65_535 / top_k
    {
        rows
    } else {
        // Keep other precision/split profiles and the original large-grid
        // fallback; this is a dispatch boundary, not a capacity restriction.
        0
    }
}

fn fp8_grouped_continuation(
    enabled: bool,
    tp_shards: usize,
    batch: BatchInfo,
    top_k: usize,
) -> bool {
    // Group2 wins at eight or more supported TP8 continuation rows across the
    // measured short/long histories. Smaller batches retain the native path;
    // other split profiles and the 8192+ fallback keep their existing policy.
    tp_shards == 8 && fp8_continuation_rows(enabled, batch, top_k) >= 8
}

/// Apply singleton-equivalent expert kernels to a continuation prefix.
/// Their per-row INT4 dequant, BF16 gate/up/SiLU/product rounding, and weighted
/// top-k reduction sequence do not depend on unrelated prompt/decode rows.
/// The caller finishes the prompt suffix first, so its routed scratch may be
/// reused here on the same ordered main stream without another allocation.
///
/// # Safety
///
/// The router and expert launchers must match the initialized BF16 input/weight
/// dimensions, top-k routing and native INT4 group32 packed-weight layout.
/// Weight, state and scratch alignment/strides must satisfy those launchers;
/// selection IDs emitted by the router must address the supplied experts.
/// Inputs and weights must not overlap writable routing, gate or residual
/// storage. A grouped workspace may alias `gate_scratch` only through its
/// matching gate view; its other outputs must remain disjoint and have capacity
/// for this prefix. Finish all prompt-suffix uses of routed scratch before this
/// call, and order producers and scratch reuse on `stream` (or explicit events).
/// Every view and workspace must belong to `stream`'s device and remain live
/// until all queued work completes, including when a later enqueue returns an
/// error after earlier launches have succeeded.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_fp8_continuation_experts<C: GpuDTypeSupport>(
    kernels: &CudaKernels,
    stream: &cuda_jit::Stream,
    router: &SigmoidTopkRouterWarpKernelLauncher<C>,
    gate: &ExpertsInt4MatmulDecodeDirectSiluLauncher<C>,
    down: &ExpertsInt4MatmulDecodeDirectAddTopkLauncher<C>,
    state: &TensorView<C>,
    scores: &TensorView<C>,
    bias: &TensorView<f32>,
    routing_scale: f32,
    selection: &TensorView<u32>,
    scales: &TensorView<f32>,
    gate_packed: &TensorView<u32>,
    gate_scale: &TensorView<C>,
    down_packed: &TensorView<u32>,
    down_scale: &TensorView<C>,
    gate_scratch: &TensorView<C>,
    residual: &TensorView<C>,
    rows: usize,
    top_k: usize,
    grouped: Option<(
        &ExpertContinuationKernels<C>,
        &ExpertContinuationWorkspace<C>,
    )>,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let routed = rows.checked_mul(top_k).ok_or_else(|| {
        crate::InfireError::InvalidExecutionConfig("continuation routed rows overflow".into())
    })?;
    if top_k != 8
        || routed > 65_535
        || state.shape().dim() != 2
        || scores.shape().dim() != 2
        || residual.shape().dim() != 2
        || gate_scratch.shape().dim() != 2
        || selection.shape().dim() != 1
        || scales.shape().dim() != 1
        || selection.stride()[0] != 1
        || scales.stride()[0] != 1
        || rows > state.shape()[0]
        || rows > scores.shape()[0]
        || rows > residual.shape()[0]
        || routed > gate_scratch.shape()[0]
        || routed > selection.shape()[0]
        || routed > scales.shape()[0]
        || grouped
            .is_some_and(|(_, workspace)| workspace.gate.device_ptr() != gate_scratch.device_ptr())
    {
        return Err(crate::InfireError::InvalidExecutionConfig(format!(
            "invalid continuation expert prefix geometry: rows={rows}, top_k={top_k}, routed={routed}, state={:?}, scores={:?}, residual={:?}, scratch={:?}",
            state.shape(),
            scores.shape(),
            residual.shape(),
            gate_scratch.shape()
        )));
    }
    let state = state.slice(..rows);
    let scores = scores.slice(..rows);
    let selection = selection.slice(..routed);
    let scales = scales.slice(..routed);
    let gate_scratch = gate_scratch.slice(..routed);
    let residual = residual.slice(..rows);
    unsafe {
        router.launch(
            kernels,
            stream,
            &selection,
            &scales,
            &scores,
            bias,
            routing_scale,
            rows,
        )?;
        if let Some((grouped, workspace)) = grouped {
            return grouped.launch(
                kernels,
                stream,
                &state,
                &selection,
                &scales,
                gate_packed,
                gate_scale,
                down_packed,
                down_scale,
                &residual,
                workspace,
                rows,
            );
        }
        gate.launch(
            kernels,
            stream,
            &gate_scratch,
            &state,
            gate_packed,
            gate_scale,
            &selection,
            routed,
        )?;
        down.launch(
            kernels,
            stream,
            &residual,
            &gate_scratch,
            down_packed,
            down_scale,
            &selection,
            &scales,
            rows,
        )
    }
}

impl<C: GpuDTypeSupport> KimiMoePhase<C> {
    /// Dispatch one grouped INT4 WGMMA for the prefill path.
    #[allow(clippy::too_many_arguments)]
    unsafe fn int4_gemm(
        &self,
        batch: BatchInfo,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        stream: &cuda_jit::Stream,
        r: &TensorView<C>,
        state: &TensorView<C>,
        packed: &TensorView<u32>,
        scale: &TensorView<C>,
        counts: &TensorView<u32>,
        offsets: &TensorView<u32>,
        gate_up: bool,
    ) -> Result<()> {
        unsafe {
            let (int4_matmul, int4_matmul_large) = if gate_up {
                (&self.int4_gate_up, &self.int4_gate_up_large)
            } else {
                (&self.int4_down, &self.int4_down_large)
            };
            let int4_matmul = match int4_matmul_large {
                Some(int4_matmul_large) if kimi_int4_use_large(batch) => int4_matmul_large,
                _ => int4_matmul,
            };
            int4_matmul.launch(
                &ctx.kernels,
                stream,
                r,
                state,
                packed,
                scale,
                counts,
                offsets,
            )
        }
    }

    /// Fused [shared-expert gate_up | router logits] GEMM + the shared
    /// expert's silu/down tail. Replaces `shared.forward` + the router's
    /// standalone logits GEMM when the shared expert is not side-stream
    /// overlapped: nvjet pays a ~12-13us latency floor per K=hidden kernel at
    /// decode shapes regardless of N, so the two tall-skinny GEMMs
    /// ([512|384] x 7168) cost ~24us/layer serial and the fused [896, 7168]
    /// one ~13.5us. The router reads its strided column slice of the fused
    /// output in run_shard.
    fn fused_shared_router(
        &self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let itp = self.local_intermediate;
        match ctx {
            CudaContextSet::Single(ctx) => {
                ctx.kernels.matmul(
                    &self.shared_router_out[0],
                    self.shared.temp_hs_at(0),
                    &self.shared_router_w[0],
                    batch.size,
                    &ctx.work_streams[0],
                )?;
                let (gu, _) = self.shared_router_out[0].split_at_col(2 * itp);
                let (gate, up) = gu.split_at_col(itp);
                self.shared.run_shard_tail_on(
                    0,
                    ctx,
                    batch.size,
                    true,
                    &ctx.work_streams[0],
                    &ctx.tensors.hidden_state,
                    &gate,
                    &up,
                )
            }
            set @ CudaContextSet::Parallel { contexts, .. } => {
                // Mirrors MlpPhase::forward's defer_reduce arm: fused peer
                // allreduce+RMSNorm writes the partial to the parity-B
                // residual, rank 0 keeps the residual add.
                let fused = self.shared.fused_peer()
                    && super::peer_ar_rms::fused_peer_ar_for_batch(set, batch).is_some();
                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;
                    ctx.kernels.matmul(
                        &self.shared_router_out[rank],
                        self.shared.temp_hs_at(rank),
                        &self.shared_router_w[rank],
                        batch.size,
                        &ctx.work_streams[0],
                    )?;
                    let (gu, _) = self.shared_router_out[rank].split_at_col(2 * itp);
                    let (gate, up) = gu.split_at_col(itp);
                    let residual = if fused {
                        &ctx.tensors.hidden_state_b
                    } else {
                        &ctx.tensors.hidden_state
                    };
                    self.shared.run_shard_tail_on(
                        rank,
                        ctx,
                        batch.size,
                        rank == 0,
                        &ctx.work_streams[0],
                        residual,
                        &gate,
                        &up,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Route a full original submission, retaining the shared fork/join and
    /// residual parity. Complete TP8 continuation cohorts and large mixed
    /// submissions with batchable prefixes use full-batch GEMMs. Smaller FP8
    /// Fixed-profile prefixes retain isolated native continuation arithmetic.
    fn run_shard(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
        residual: &TensorView<C>,
    ) -> Result<()> {
        let stream = ctx.main_stream();
        let temp_hs = self.temp_hs[shard].slice(..);
        let selection = self.expert_selection[shard].slice(..);
        let scales = self.expert_scale[shard].slice(..);
        let overlap = moe_overlap_shared(self.tp_shards, batch, self.marlin_chunk_schedule);
        let fused_scores = self.shared_router_out[shard]
            .split_at_col(2 * self.local_intermediate)
            .1;
        let scores = if overlap {
            ctx.kernels.matmul(
                &self.routing_score[shard],
                &temp_hs,
                &self.router_weight[shard],
                batch.size,
                stream,
            )?;
            &self.routing_score[shard]
        } else {
            &fused_scores
        };
        let prefix = fp8_continuation_rows(self.canonical_fp8_continuations, batch, self.top_k);
        let canonical = prefix > 0 && !batch.tp8_batched_continuations(self.tp_shards);
        #[cfg(test)]
        let canonical = match crate::cuda::dispatch_bench::moe_override(batch) {
            0 => canonical,
            9..=11 => prefix > 0,
            _ => false,
        };
        if !canonical {
            return self.run_shard_rows(shard, ctx, batch, residual, scores, 0, batch.size);
        }
        if prefix < batch.size {
            // Same producer kernels selected from the ORIGINAL submission,
            // but only prompt rows participate in its expert grouping. Their
            // scratch and metadata are dead after the ordered weighted add.
            self.run_shard_rows(
                shard,
                ctx,
                batch,
                residual,
                scores,
                prefix,
                batch.size - prefix,
            )?;
        } else {
            if overlap {
                ctx.work_streams.sync(0, 1)?;
            }
        }
        let (gate_scratch, _) = self.expert_gate_up[shard].split_at_col(self.local_intermediate);
        let grouped = self.continuation_grouped.as_ref().and_then(|variants| {
            fp8_grouped_continuation(
                self.canonical_fp8_continuations,
                self.tp_shards,
                batch,
                self.top_k,
            )
            .then_some(&variants[0])
        });
        #[cfg(test)]
        let grouped = self.continuation_grouped.as_ref().and_then(|variants| {
            match crate::cuda::dispatch_bench::moe_override(batch) {
                9 => None,
                10 => Some(&variants[0]),
                11 => Some(&variants[1]),
                _ => grouped,
            }
        });
        // The suffix's metadata/gate/down scratch is dead after its ordered
        // weighted add. Reuse those same descriptors; no new arena allocation.
        let workspace = grouped.map(|_| ExpertContinuationWorkspace {
            counts: self.expert_count[shard].slice(..self.n_experts),
            offsets: self.expert_offsets[shard].slice(..self.n_experts),
            tasks: self.row_expert[shard].slice(..prefix * self.top_k),
            sources: self.row_source[shard].slice(..prefix * self.top_k),
            gate: gate_scratch.slice(..prefix * self.top_k),
            down: self.expert_hs[shard].slice(..prefix * self.top_k),
        });
        unsafe {
            launch_fp8_continuation_experts(
                &ctx.kernels,
                stream,
                &self.router_direct_warp,
                &self.direct_gate_c4,
                &self.direct_down_c4,
                &temp_hs,
                scores,
                &self.router_bias[shard],
                self.routing_scale,
                &selection,
                &scales,
                &self.gate_up_packed[shard],
                &self.gate_up_scale[shard],
                &self.down_packed[shard],
                &self.down_scale[shard],
                &gate_scratch,
                residual,
                prefix,
                self.top_k,
                grouped.zip(workspace.as_ref()),
            )
        }
    }

    /// Original routed path for a prompt-only row range (or the full fallback).
    /// Dispatch decisions still use the original batch, not the sliced extent.
    #[allow(clippy::too_many_arguments)]
    fn run_shard_rows(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
        residual: &TensorView<C>,
        scores: &TensorView<C>,
        start: usize,
        bs: usize,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let routed = bs * self.top_k;
        let dispatch_routed = batch.size * self.top_k;
        let n_experts = self.n_experts;
        let stream = ctx.main_stream();
        let overlap = moe_overlap_shared(self.tp_shards, batch, self.marlin_chunk_schedule);
        let scores = scores.slice(start..start + bs);
        let temp_hs = self.temp_hs[shard].slice(start..start + bs);
        let selection =
            self.expert_selection[shard].slice(start * self.top_k..(start + bs) * self.top_k);
        let scales = self.expert_scale[shard].slice(start * self.top_k..(start + bs) * self.top_k);
        let row_residual = residual.slice(start..start + bs);

        let _range = nvtx_range(format_args!(
            "layer={layer} transform=kimi_moe rank={shard} stage=experts routed={routed}"
        ));

        // Preserve the historical MoE dispatch definition: absence of generated
        // prefill groups selects the decode-optimized kernels even for Token
        // sampling or mixed submissions. CUDA graph eligibility is stricter and
        // is intentionally not consulted here.
        let no_prefill_groups = batch.prefill_groups == 0;
        // Below the WGMMA gate threshold the per-expert grouping is never
        // consumed, so the router skips its count/offset atomics, the metadata
        // clear is elided, and the shuffle copy disappears (the gate GEMV
        // gathers rows straight out of `temp_hs`, the down GEMV sources its rows
        // in routed order).
        let shuffle_free = (no_prefill_groups || batch.size <= DECODE_BATCH_THRESHOLD)
            && dispatch_routed < DECODE_WGMMA_GATE_MIN_ROWS;
        #[cfg(test)]
        let bench_moe = match crate::cuda::dispatch_bench::moe_override(batch) {
            mode @ 0..=8 => mode,
            // Exact-continuation controls retain the ordinary fallback for
            // non-Fixed/single-row batches and unsupported prefix geometry.
            _ => 0,
        };
        #[cfg(test)]
        let shuffle_free = if bench_moe == 0 {
            shuffle_free
        } else {
            bench_moe == 1
        };
        let marlin_gather =
            no_prefill_groups && !shuffle_free && dispatch_routed >= DECODE_WGMMA_GATE_MIN_ROWS;
        #[cfg(test)]
        let marlin_gather = match bench_moe {
            2..=6 => true,
            7 | 8 => false,
            _ => marlin_gather,
        };
        let small_sort_map = marlin_gather && dispatch_routed <= 32;
        #[cfg(test)]
        let small_sort_map = small_sort_map && bench_moe != 6;
        let large_fp8_chunks = fp8_large_decode_chunks(
            self.canonical_fp8_continuations,
            self.marlin_chunk_schedule,
            self.tp_shards,
            self.top_k,
            batch,
        );
        // Compact launcher order: four-stage fallback, two-stage fallback, TMA.
        // Gate and down must use the same eligibility and fallback selection.
        let compact_variant = if fp8_tma_decode_experts(
            self.canonical_fp8_continuations,
            self.marlin_chunk_schedule,
            self.tp_shards,
            self.top_k,
            batch,
        ) {
            2
        } else {
            usize::from(large_fp8_chunks)
        };
        let marlin_gate_schedule = if shuffle_free {
            None
        } else if large_fp8_chunks {
            Some(MarlinGateSchedule::Chunks64)
        } else {
            marlin_gate_schedule(
                self.marlin_chunk_schedule,
                no_prefill_groups,
                batch.size,
                dispatch_routed,
            )
        };
        #[cfg(test)]
        let marlin_gate_schedule = match bench_moe {
            1 => None,
            2 => Some(MarlinGateSchedule::Rows),
            3 => Some(MarlinGateSchedule::Rows32),
            4 => Some(MarlinGateSchedule::Gather),
            5 | 6 => Some(MarlinGateSchedule::Chunks64),
            7 | 8 => Some(MarlinGateSchedule::Plain),
            _ => marlin_gate_schedule,
        };
        let marlin_down_schedule = marlin_gate_schedule.map(MarlinGateSchedule::down_schedule);
        let chunk_scheduled_experts = marlin_down_schedule == Some(MarlinDownSchedule::Chunks);
        let row_scheduled_experts = marlin_down_schedule == Some(MarlinDownSchedule::Rows);
        // Use dense GPU tasks wherever the existing prefix-map node can emit
        // them, retaining the inverse map used by the <=32-routed sort path.
        let compact_chunks = marlin_gate_schedule
            .is_some_and(|schedule| schedule.uses_compact_chunks(dispatch_routed));
        #[cfg(test)]
        let compact_chunks = if bench_moe == 0 {
            compact_chunks
        } else {
            bench_moe == 6
        };

        // Keep the existing parallel warp router at target decode sizes. The
        // following compact-map node builds its own fresh shared histogram.
        let compact_map_from_selection = self.compact_route_map
            && no_prefill_groups
            && marlin_gather
            && compact_chunks
            && (16..=32).contains(&batch.size);
        let count = self.expert_count[shard].slice(0..n_experts);
        let offsets = self.expert_offsets[shard].slice(0..n_experts);

        // Fresh count histogram each forward (only when consumed; offsets are
        // fully overwritten by expert_prefix_sum's scan, no clear needed). A
        // tiny SM-side kernel, not cudaMemsetAsync: captured as a graph
        // MEMSET node, the memset targets the copy engine and stalls the
        // compute engine's next node waiting for that engine's queue --
        // measured 100+us of real per-rank idle in the replayed decode graph,
        // a major (and per-rank-variable) contributor to collective arrival
        // skew. Launching on the SAME stream keeps this on the compute
        // engine, just another node in the stream's dependency chain.
        if !shuffle_free && !small_sort_map && !compact_map_from_selection {
            unsafe {
                self.expert_count_clear
                    .launch(&ctx.kernels, stream, &count)?;
            }
        }

        // Scores were produced once for the original submission. Routing and
        // expert metadata here are local to this row range.
        unsafe {
            if batch.prefill_groups > 0 && batch.size > DECODE_BATCH_THRESHOLD {
                self.router_count.launch(
                    &ctx.kernels,
                    stream,
                    &selection,
                    &scales,
                    &count,
                    &scores,
                    &self.router_bias[shard],
                    self.routing_scale,
                    bs,
                )?;
                self.expert_prefix_sum
                    .launch(&ctx.kernels, stream, &offsets, &count)
            } else if small_sort_map || shuffle_free || compact_map_from_selection {
                self.router_direct_warp.launch(
                    &ctx.kernels,
                    stream,
                    &selection,
                    &scales,
                    &scores,
                    &self.router_bias[shard],
                    self.routing_scale,
                    bs,
                )
            } else {
                self.router_warp_count.launch_with_counts(
                    &ctx.kernels,
                    stream,
                    &selection,
                    &scales,
                    &count,
                    &scores,
                    &self.router_bias[shard],
                    self.routing_scale,
                    bs,
                )?;
                // The fused gather kernel below performs the prefix scan;
                // regular shuffle paths still need begin offsets here.
                if marlin_gather {
                    Ok(())
                } else {
                    self.expert_prefix_sum
                        .launch(&ctx.kernels, stream, &offsets, &count)
                }
            }
        }?;

        // Materialize expert-major rows for WGMMA/prefill, or on the Marlin
        // gathered-decode path only build the grouped-row -> source-token map
        // and let gate_silu gather from compact temp_hs.
        if !shuffle_free {
            unsafe {
                if small_sort_map {
                    self.expert_sort_map_32.launch(
                        &ctx.kernels,
                        stream,
                        &count,
                        &offsets,
                        &selection,
                        &self.row_expert[shard],
                        &self.row_source[shard],
                        routed,
                    )?;
                } else if marlin_gather {
                    let prefix = if compact_map_from_selection {
                        &self.expert_prefix_map_selection
                    } else if compact_chunks {
                        &self.expert_prefix_map_chunks
                    } else {
                        &self.expert_prefix_map
                    };
                    prefix.launch(
                        &ctx.kernels,
                        stream,
                        &offsets,
                        &count,
                        &selection,
                        &self.row_expert[shard],
                        &self.row_source[shard],
                        routed,
                    )?;
                } else {
                    self.shuffle.launch(
                        &ctx.kernels,
                        stream,
                        &self.expert_hs[shard],
                        &selection,
                        &offsets,
                        &temp_hs,
                        &self.row_expert[shard],
                        bs,
                    )?;
                }
            }
        }

        let expert_hs_routed = self.expert_hs[shard].slice(..routed);
        let (expert_gate, expert_up) =
            self.expert_gate_up[shard].split_at_col(self.local_intermediate);

        // Marlin/direct fast paths: batched all-Continue decode uses fused
        // Marlin gate_up+SiLU followed by Marlin down and weighted unshuffle;
        // small batches use the shuffle-free GEMV pair below. Existing dispatch
        // also sends ungrouped Token and mixed submissions through these paths.
        // Larger grouped-prefill expert batches fall through to WGMMA below.
        let use_marlin = batch.prefill_groups == 0 || batch.size <= DECODE_BATCH_THRESHOLD;
        #[cfg(test)]
        let use_marlin = use_marlin && bench_moe != 8;
        if use_marlin {
            let expert_gate_routed = expert_gate.slice(..routed);
            if let Some(marlin_gate_schedule) = marlin_gate_schedule {
                let count = self.expert_count[shard].slice(..n_experts);
                let offsets = self.expert_offsets[shard].slice(..n_experts);
                // Marlin-class decode kernels (load-time fragment-order repack,
                // lop3 dequant, cp.async pipeline) are the default in the
                // batched-decode regime.
                unsafe {
                    match marlin_gate_schedule {
                        MarlinGateSchedule::Chunks64 => {
                            let gate = if compact_chunks {
                                &self.marlin_gate_silu_compact_chunks[compact_variant]
                            } else {
                                &self.marlin_gate_silu_chunks
                            };
                            gate.launch_gather_chunks(
                                &ctx.kernels,
                                stream,
                                &expert_gate_routed,
                                &temp_hs,
                                &self.gate_up_packed[shard],
                                &self.gate_up_scale[shard],
                                &count,
                                &offsets,
                                &self.row_source[shard],
                                &self.row_expert[shard],
                            )?;
                        }
                        MarlinGateSchedule::Rows32 => {
                            self.marlin_gate_silu_rows32.launch_gather_rows(
                                &ctx.kernels,
                                stream,
                                &expert_gate_routed,
                                &temp_hs,
                                &self.gate_up_packed[shard],
                                &self.gate_up_scale[shard],
                                &self.row_source[shard],
                                &self.row_expert[shard],
                            )?;
                        }
                        MarlinGateSchedule::Rows => {
                            self.marlin_gate_silu_rows.launch_gather_rows(
                                &ctx.kernels,
                                stream,
                                &expert_gate_routed,
                                &temp_hs,
                                &self.gate_up_packed[shard],
                                &self.gate_up_scale[shard],
                                &self.row_source[shard],
                                &self.row_expert[shard],
                            )?;
                        }
                        MarlinGateSchedule::Gather => {
                            self.marlin_gate_silu_gather.launch_gather(
                                &ctx.kernels,
                                stream,
                                &expert_gate_routed,
                                &temp_hs,
                                &self.gate_up_packed[shard],
                                &self.gate_up_scale[shard],
                                &count,
                                &offsets,
                                &self.row_source[shard],
                            )?;
                        }
                        MarlinGateSchedule::Plain => {
                            self.marlin_gate_silu.launch(
                                &ctx.kernels,
                                stream,
                                &expert_gate_routed,
                                &expert_hs_routed,
                                &self.gate_up_packed[shard],
                                &self.gate_up_scale[shard],
                                &count,
                                &offsets,
                            )?;
                        }
                    }
                }
                unsafe {
                    if chunk_scheduled_experts {
                        let down = if compact_chunks {
                            self.marlin_down_compact_chunks
                                .as_ref()
                                .map(|downs| &downs[compact_variant])
                        } else {
                            self.marlin_down_chunks.as_ref()
                        };
                        down.expect("batched Kimi decode requires TP>=4 for Marlin down")
                            .launch_chunks(
                                &ctx.kernels,
                                stream,
                                &expert_hs_routed,
                                &expert_gate_routed,
                                &self.down_packed[shard],
                                &self.down_scale[shard],
                                &count,
                                &offsets,
                                &self.row_expert[shard],
                            )?;
                    } else if row_scheduled_experts {
                        self.marlin_down_rows
                            .as_ref()
                            .expect("batched Kimi decode requires TP>=4 for Marlin down")
                            .launch_rows(
                                &ctx.kernels,
                                stream,
                                &expert_hs_routed,
                                &expert_gate_routed,
                                &self.down_packed[shard],
                                &self.down_scale[shard],
                                &self.row_expert[shard],
                            )?;
                    } else {
                        debug_assert_eq!(marlin_down_schedule, Some(MarlinDownSchedule::Experts));
                        self.marlin_down
                            .as_ref()
                            .expect("batched Kimi decode requires TP>=4 for Marlin down")
                            .launch(
                                &ctx.kernels,
                                stream,
                                &expert_hs_routed,
                                &expert_gate_routed,
                                &self.down_packed[shard],
                                &self.down_scale[shard],
                                &count,
                                &offsets,
                            )?;
                    }
                }
                if overlap {
                    ctx.work_streams.sync(0, 1)?;
                }

                unsafe {
                    self.unshuffle.launch(
                        &ctx.kernels,
                        stream,
                        &row_residual,
                        &self.expert_hs[shard],
                        &selection,
                        &scales,
                        bs,
                    )?;
                }
                return Ok(());
            }
            // Shuffle-free decode GEMV pair (this tail is exactly the
            // `shuffle_free` route): the gate GEMV gathers each routed row's
            // activation straight out of `temp_hs` and takes its expert from
            // the router's raw `expert_selection`; the down GEMV sources the
            // gate rows in routed order. Numerically identical to the
            // shuffled path; saves the metadata clear, the shuffle launch and
            // its [routed, hidden] copy.
            let temp_hs = temp_hs.slice(..bs);
            unsafe {
                self.direct_gate_c4.launch(
                    &ctx.kernels,
                    stream,
                    &expert_gate_routed,
                    &temp_hs,
                    &self.gate_up_packed[shard],
                    &self.gate_up_scale[shard],
                    &selection,
                    routed,
                )?;
            }

            if overlap {
                ctx.work_streams.sync(0, 1)?;
            }

            unsafe {
                self.direct_down_c4.launch(
                    &ctx.kernels,
                    stream,
                    &row_residual,
                    &expert_gate_routed,
                    &self.down_packed[shard],
                    &self.down_scale[shard],
                    &selection,
                    &scales,
                    bs,
                )?;
            }
            return Ok(());
        }

        // gate_up = shuffled @ gate_up^T  (int4).
        let expert_gate_up_routed = self.expert_gate_up[shard].slice(..routed);
        unsafe {
            self.int4_gemm(
                batch,
                ctx,
                stream,
                &expert_gate_up_routed,
                &self.expert_hs[shard],
                &self.gate_up_packed[shard],
                &self.gate_up_scale[shard],
                &count,
                &offsets,
                true,
            )?;
        }

        // SiLU(gate) * up.
        unsafe {
            self.silu
                .launch(&ctx.kernels, stream, &expert_gate, &expert_up, routed)?;
        }

        // down = (gate*up) @ down^T  (int4), back into the shuffled buffer.
        unsafe {
            self.int4_gemm(
                batch,
                ctx,
                stream,
                &expert_hs_routed,
                &expert_gate,
                &self.down_packed[shard],
                &self.down_scale[shard],
                &count,
                &offsets,
                false,
            )?;
        }

        // Weighted scatter-add the routed partial into hidden_state.
        if overlap {
            ctx.work_streams.sync(0, 1)?;
        }

        unsafe {
            self.unshuffle.launch(
                &ctx.kernels,
                stream,
                &row_residual,
                &self.expert_hs[shard],
                &selection,
                &scales,
                bs,
            )?;
        }

        Ok(())
    }
}

impl<C: GpuDTypeSupport> Transform<C> for KimiMoePhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let layer = self.layer_idx;
        let _range = nvtx_range(format_args!(
            "layer={layer} transform=kimi_moe stage=forward"
        ));

        // Shared expert: writes each rank's (deferred) partial into hidden_state
        // (rank 0 also keeps the residual). The routed partial is added below and
        // a single all-reduce folds both across ranks.
        //
        let overlap = moe_overlap_shared(self.tp_shards, batch, self.marlin_chunk_schedule);
        if !overlap {
            // Fused [shared gate_up | router] GEMM + shared tail; the router
            // reads its column slice in run_shard below.
            self.fused_shared_router(ctx, batch)?;
        }

        match ctx {
            CudaContextSet::Single(ctx) => {
                if overlap {
                    // Fork: side stream waits for the main stream's temp_hs
                    // (post-attn RMSNorm) before reading it.
                    ctx.work_streams.sync(1, 0)?;
                    self.shared
                        .run_shard(0, ctx, batch.size, true, &ctx.work_streams[1])?;
                }
                self.run_shard(0, ctx, batch, &ctx.tensors.hidden_state)?;
                Ok(())
            }
            set @ CudaContextSet::Parallel {
                contexts,
                ncclcomms,
                ..
            } => {
                assert_eq!(contexts.len(), self.tp_shards);

                // Fused peer allreduce+RMSNorm: the partials accumulate into
                // the parity-B residual and the NEXT norm (the following
                // layer's input norm, or the output norm) reduces them.
                let fused = super::peer_ar_rms::fused_peer_ar_for_batch(set, batch).is_some();

                if overlap {
                    for (rank, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        // Fork: side stream waits for the main stream's temp_hs
                        // (post-attn RMSNorm) before reading it.
                        ctx.work_streams.sync(1, 0)?;
                        let residual = if fused {
                            &ctx.tensors.hidden_state_b
                        } else {
                            &ctx.tensors.hidden_state
                        };
                        self.shared.run_shard_on(
                            rank,
                            ctx,
                            batch.size,
                            rank == 0,
                            &ctx.work_streams[1],
                            residual,
                        )?;
                    }
                }

                for (rank, ctx) in contexts.iter().enumerate() {
                    ctx.set_current()?;
                    let residual = if fused {
                        &ctx.tensors.hidden_state_b
                    } else {
                        &ctx.tensors.hidden_state
                    };
                    self.run_shard(rank, ctx, batch, residual)?;
                }

                if fused {
                    return Ok(());
                }

                // See attention_output_project_reduce: device-side peer
                // allreduce for small (decode) batches, NCCL otherwise.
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

                if let Some(peer) = peer_ar {
                    for (rank, ctx) in contexts.iter().enumerate() {
                        ctx.set_current()?;
                        let hidden_state = ctx.tensors.hidden_state.slice(..batch.size);
                        unsafe {
                            peer_allreduce_launch(
                                &ctx.kernels,
                                ctx.main_stream(),
                                &peer.per_rank[rank],
                                &hidden_state,
                                rank,
                                contexts.len(),
                                batch.size,
                            )?;
                        }
                    }
                } else {
                    let ranks = contexts.iter().zip(ncclcomms.iter()).map(|(ctx, comm)| {
                        (
                            comm,
                            ctx.tensors.hidden_state.slice(..batch.size),
                            ctx.main_stream(),
                        )
                    });
                    if self.canonical_fp8_continuations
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

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;

    fn batch(size: usize, prefill_groups: usize) -> BatchInfo {
        BatchInfo {
            size,
            prefill_groups,
            ..Default::default()
        }
    }

    #[test]
    fn large_fp8_decode_chunks_preserve_fallback_boundaries() {
        for size in [1, 16, 64, 65, 128, 256, 257] {
            let decode = BatchInfo {
                size,
                max_attn: size,
                all_continue: true,
                mla_split_profile: MlaSplitProfile::Fixed,
                ..Default::default()
            };
            assert_eq!(
                fp8_large_decode_chunks(true, true, 8, 8, decode),
                (65..=256).contains(&size)
            );
            assert!(!fp8_large_decode_chunks(false, true, 8, 8, decode));
            assert!(!fp8_large_decode_chunks(true, false, 8, 8, decode));
            assert!(!fp8_large_decode_chunks(true, true, 4, 8, decode));
            assert!(!fp8_large_decode_chunks(true, true, 8, 4, decode));
            for fallback in [
                BatchInfo {
                    all_continue: false,
                    ..decode
                },
                BatchInfo {
                    prefill_groups: 1,
                    ..decode
                },
                BatchInfo {
                    max_attn: size - 1,
                    ..decode
                },
                BatchInfo {
                    mla_split_profile: MlaSplitProfile::Adaptive,
                    ..decode
                },
            ] {
                assert!(!fp8_large_decode_chunks(true, true, 8, 8, fallback));
            }
        }
    }

    #[test]
    fn tma_decode_experts_preserve_schedule_and_fallbacks() {
        for size in 1..=257 {
            let decode = BatchInfo {
                size,
                max_attn: size,
                all_continue: true,
                mla_split_profile: MlaSplitProfile::Fixed,
                ..Default::default()
            };
            let eligible = fp8_tma_decode_experts(true, true, 8, 8, decode);
            assert_eq!(eligible, (16..=256).contains(&size));
            if eligible {
                let schedule = if fp8_large_decode_chunks(true, true, 8, 8, decode) {
                    MarlinGateSchedule::Chunks64
                } else {
                    marlin_gate_schedule(true, true, size, size * 8).unwrap()
                };
                assert_eq!(schedule, MarlinGateSchedule::Chunks64);
                assert!(schedule.uses_compact_chunks(size * 8));
                assert_eq!(
                    fp8_large_decode_chunks(true, true, 8, 8, decode),
                    (65..=256).contains(&size)
                );
            }
            assert!(!fp8_tma_decode_experts(false, true, 8, 8, decode));
            assert!(!fp8_tma_decode_experts(true, false, 8, 8, decode));
            assert!(!fp8_tma_decode_experts(true, true, 4, 8, decode));
            assert!(!fp8_tma_decode_experts(true, true, 8, 4, decode));
            for fallback in [
                BatchInfo {
                    all_continue: false,
                    ..decode
                },
                BatchInfo {
                    prefill_groups: 1,
                    ..decode
                },
                BatchInfo {
                    max_attn: size - 1,
                    ..decode
                },
                BatchInfo {
                    mla_split_profile: MlaSplitProfile::Adaptive,
                    ..decode
                },
            ] {
                assert!(!fp8_tma_decode_experts(true, true, 8, 8, fallback));
            }
        }
    }

    /// Same existing native singleton kernels, different continuation/prompt
    /// geometry. Verify exact BF16 bits and every live/suffix/allocation guard,
    /// including strided scores/state/scratch, slot reuse and full1024 slots.
    #[test]
    fn fp8_continuation_experts_preserve_singleton_bits_suffixes_and_guards() {
        use crate::cuda::kernels::KernelCompiler;
        const H: usize = 7168;
        const E: usize = 384;
        const TOP: usize = 8;
        const MAX_PREFIX: usize = 1024;
        const MAX_ROWS: usize = MAX_PREFIX + 512;
        const GUARD: usize = 2;
        const META_GUARD: usize = 32;
        const ACTIVE: [usize; 16] = [
            0, 1, 7, 19, 53, 97, 131, 223, 383, 13, 47, 101, 199, 257, 311, 359,
        ];
        fn mix(mut x: u32) -> u32 {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846ca68b);
            x ^ (x >> 16)
        }
        fn finite(seed: u32, row: usize, col: usize) -> bf16 {
            let v = mix(seed
                ^ (row as u32).wrapping_mul(0x9e3779b9)
                ^ (col as u32).wrapping_mul(0x85ebca6b));
            bf16::from_f32(((v % 257) as f32 - 128.0) / 128.0)
        }
        let mut policy = batch(8191, 1);
        policy.max_attn = 8191;
        assert_eq!(fp8_continuation_rows(true, policy, TOP), 8191);
        assert_eq!(fp8_continuation_rows(false, policy, TOP), 0);
        assert_eq!(fp8_continuation_rows(true, policy, 4), 0);
        policy.size = 8192;
        policy.max_attn = 8192;
        assert_eq!(fp8_continuation_rows(true, policy, TOP), 0);
        for profile in [
            MlaSplitProfile::Adaptive,
            MlaSplitProfile::SingleRow,
            MlaSplitProfile::DominantPrefix(2),
        ] {
            policy.mla_split_profile = profile;
            policy.max_attn = 1;
            assert_eq!(fp8_continuation_rows(true, policy, TOP), 0);
        }
        for prefix in [0, 1, 2, 4, 7, 8, 16, 32, 64, 65, 1024, 8191, 8192] {
            let mixed = BatchInfo {
                size: prefix + 512,
                max_attn: prefix,
                prefill_groups: 1,
                mla_split_profile: MlaSplitProfile::Fixed,
                ..Default::default()
            };
            assert_eq!(
                fp8_grouped_continuation(true, 8, mixed, TOP),
                (8..=8191).contains(&prefix)
            );
            assert!(!fp8_grouped_continuation(false, 8, mixed, TOP));
            assert!(!fp8_grouped_continuation(true, 4, mixed, TOP));
            assert!(!fp8_grouped_continuation(true, 8, mixed, 4));
            assert!(!fp8_grouped_continuation(
                true,
                8,
                BatchInfo {
                    mla_split_profile: MlaSplitProfile::Adaptive,
                    ..mixed
                },
                TOP,
            ));
        }
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.main_stream();
        for (tp, im) in [(4, 512), (8, 256)] {
            let router = SigmoidTopkRouterWarpKernelLauncher::<bf16>::new(E, TOP);
            let block_router = SigmoidTopkRouterCountKernelLauncher::<bf16>::new(E, TOP);
            let gate = ExpertsInt4MatmulDecodeDirectSiluLauncher::<bf16>::new_c4(E, TOP);
            let down = ExpertsInt4MatmulDecodeDirectAddTopkLauncher::<bf16>::new(E, TOP);
            let grouped = [
                ExpertContinuationKernels::<bf16>::new(E, TOP, H, 2),
                ExpertContinuationKernels::<bf16>::new(E, TOP, H, 4),
            ];
            let mut required: Vec<&dyn KernelLauncher> = vec![&router, &block_router, &gate, &down];
            for kernels in &grouped {
                required.extend(kernels.required_kernels());
            }
            let kernels = KernelCompiler::new(required)
                .compile()
                .unwrap()
                .load_onto_device(&ctx)
                .unwrap();
            for seed in [17u32, 991] {
                let state_stride = H + 16;
                let score_stride = 2 * im + E;
                let scratch_stride = 2 * im + 16;
                let poison = bf16::from_bits(0x7fc1);
                let mut state_host = vec![poison; (MAX_ROWS + 2 * GUARD) * state_stride];
                let mut residual_host = state_host.clone();
                let mut score_host = vec![poison; (MAX_ROWS + 2 * GUARD) * score_stride];
                for row in 0..MAX_ROWS {
                    for col in 0..H {
                        state_host[(row + GUARD) * state_stride + 16 + col] =
                            finite(seed, row, col);
                        residual_host[(row + GUARD) * state_stride + 16 + col] =
                            finite(seed ^ 0xc2b2ae35, row, col);
                    }
                    for expert in 0..E {
                        score_host[(row + GUARD) * score_stride + 2 * im + expert] =
                            if ACTIVE.contains(&expert) {
                                finite(seed ^ 0x165667b1, row, expert)
                            } else {
                                bf16::from_f32(-12.0)
                            };
                    }
                }
                let bias_host = (0..E)
                    .map(|e| ((mix(seed ^ e as u32) % 33) as f32 - 16.0) / 1024.0)
                    .collect::<Vec<_>>();
                let state_store =
                    TensorView::load(s, &state_host, [MAX_ROWS + 2 * GUARD, state_stride]).unwrap();
                let residual_store =
                    TensorView::load(s, &residual_host, [MAX_ROWS + 2 * GUARD, state_stride])
                        .unwrap();
                let reference_store =
                    TensorView::load(s, &residual_host, [MAX_ROWS + 2 * GUARD, state_stride])
                        .unwrap();
                let scores_store =
                    TensorView::load(s, &score_host, [MAX_ROWS + 2 * GUARD, score_stride]).unwrap();
                let state = state_store
                    .slice(GUARD..GUARD + MAX_ROWS)
                    .split_at_col(16)
                    .1;
                let residual = residual_store
                    .slice(GUARD..GUARD + MAX_ROWS)
                    .split_at_col(16)
                    .1;
                let reference = reference_store
                    .slice(GUARD..GUARD + MAX_ROWS)
                    .split_at_col(16)
                    .1;
                let scores = scores_store
                    .slice(GUARD..GUARD + MAX_ROWS)
                    .split_at_col(2 * im)
                    .1;
                let bias = TensorView::load(s, &bias_host, [E]).unwrap();
                let gp = TensorView::<u32>::calloc(s, [E, 2 * im, H / 8]).unwrap();
                let gs = TensorView::<bf16>::calloc(s, [E, 2 * im, H / 32]).unwrap();
                let dp = TensorView::<u32>::calloc(s, [E, H, im / 8]).unwrap();
                let ds = TensorView::<bf16>::calloc(s, [E, H, im / 32]).unwrap();
                let mut weight_inputs = Vec::new();
                for expert in ACTIVE {
                    let packed = (0..2 * im * (H / 8))
                        .map(|i| mix(seed ^ (expert as u32).wrapping_mul(0x9e3779b9) ^ i as u32))
                        .collect::<Vec<_>>();
                    let scales = (0..2 * im * (H / 32))
                        .map(|i| {
                            bf16::from_f32(
                                (mix(seed ^ expert as u32 ^ i as u32) % 19 + 1) as f32 / 4096.0,
                            )
                        })
                        .collect::<Vec<_>>();
                    let dpacked = (0..H * (im / 8))
                        .map(|i| {
                            mix(seed
                                ^ 0x85ebca6b
                                ^ (expert as u32).wrapping_mul(0x9e3779b9)
                                ^ i as u32)
                        })
                        .collect::<Vec<_>>();
                    let dscales = (0..H * (im / 32))
                        .map(|i| {
                            bf16::from_f32(
                                (mix(seed ^ 0xc2b2ae35 ^ expert as u32 ^ i as u32) % 19 + 1) as f32
                                    / 4096.0,
                            )
                        })
                        .collect::<Vec<_>>();
                    gp.slice(expert..expert + 1)
                        .view::<u32, _>([packed.len()])
                        .write(s, &packed)
                        .unwrap();
                    gs.slice(expert..expert + 1)
                        .view::<bf16, _>([scales.len()])
                        .write(s, &scales)
                        .unwrap();
                    dp.slice(expert..expert + 1)
                        .view::<u32, _>([dpacked.len()])
                        .write(s, &dpacked)
                        .unwrap();
                    ds.slice(expert..expert + 1)
                        .view::<bf16, _>([dscales.len()])
                        .write(s, &dscales)
                        .unwrap();
                    weight_inputs.push((expert, packed, scales, dpacked, dscales));
                }
                let routed_capacity = MAX_ROWS * TOP;
                let meta_len = META_GUARD + routed_capacity + META_GUARD;
                let selection_poison = vec![0xdeadc0deu32; meta_len];
                let scale_poison = vec![f32::from_bits(0x7fc10001); meta_len];
                let selection_store = TensorView::load(s, &selection_poison, [meta_len]).unwrap();
                let scale_store = TensorView::load(s, &scale_poison, [meta_len]).unwrap();
                let selection = selection_store.slice(META_GUARD..META_GUARD + routed_capacity);
                let scales = scale_store.slice(META_GUARD..META_GUARD + routed_capacity);
                let scratch_poison = vec![poison; (routed_capacity + 2 * GUARD) * scratch_stride];
                let scratch_store = TensorView::load(
                    s,
                    &scratch_poison,
                    [routed_capacity + 2 * GUARD, scratch_stride],
                )
                .unwrap();
                let scratch = scratch_store
                    .slice(GUARD..GUARD + routed_capacity)
                    .split_at_col(16)
                    .1
                    .split_at_col(im)
                    .0;
                let down_stride = H + 16;
                let down_poison = vec![poison; (routed_capacity + 2 * GUARD) * down_stride];
                let down_store =
                    TensorView::load(s, &down_poison, [routed_capacity + 2 * GUARD, down_stride])
                        .unwrap();
                let map_poison = vec![0xdeadc0deu32; meta_len];
                let count_poison = vec![0xdeadc0deu32; E + 2 * META_GUARD];
                let task_store = TensorView::load(s, &map_poison, [meta_len]).unwrap();
                let source_store = TensorView::load(s, &map_poison, [meta_len]).unwrap();
                let count_store = TensorView::load(s, &count_poison, [count_poison.len()]).unwrap();
                let offset_store =
                    TensorView::load(s, &count_poison, [count_poison.len()]).unwrap();
                let workspace = ExpertContinuationWorkspace {
                    counts: count_store.slice(META_GUARD..META_GUARD + E),
                    offsets: offset_store.slice(META_GUARD..META_GUARD + E),
                    tasks: task_store.slice(META_GUARD..META_GUARD + routed_capacity),
                    sources: source_store.slice(META_GUARD..META_GUARD + routed_capacity),
                    gate: scratch.slice(..),
                    down: down_store
                        .slice(GUARD..GUARD + routed_capacity)
                        .split_at_col(16)
                        .1,
                };
                // Invalid host geometry must return an error before enqueueing
                // any kernel, including overflow and the 16-bit routing limit.
                let expect_invalid = |result: Result<()>| {
                    assert!(
                        matches!(&result, Err(crate::InfireError::InvalidExecutionConfig(_))),
                        "expected invalid continuation geometry, got {result:?}"
                    );
                };
                for grouped in &grouped {
                    unsafe {
                        for rows in [0, 8192, usize::MAX] {
                            expect_invalid(grouped.launch(
                                &kernels, s, &state, &selection, &scales, &gp, &gs, &dp, &ds,
                                &residual, &workspace, rows,
                            ));
                        }
                        expect_invalid(grouped.launch_map(
                            &kernels,
                            s,
                            &selection.view::<u32, _>([MAX_ROWS, TOP]),
                            &workspace,
                            TOP,
                        ));
                        expect_invalid(grouped.launch_gate(
                            &kernels,
                            s,
                            &state.split_at_col(H - 1).0,
                            &gp,
                            &gs,
                            &workspace,
                            TOP,
                        ));
                        expect_invalid(grouped.launch_down(
                            &kernels,
                            s,
                            &dp.slice(..E - 1),
                            &ds,
                            &workspace,
                            TOP,
                        ));
                        expect_invalid(grouped.launch_add(
                            &kernels,
                            s,
                            &residual,
                            &scales.slice(..TOP - 1),
                            &workspace,
                            1,
                        ));
                    }
                }
                let launch_prefix = |rows,
                                     top_k,
                                     selected: &TensorView<u32>,
                                     scaled: &TensorView<f32>,
                                     gate_view: &TensorView<bf16>,
                                     use_grouped: bool| unsafe {
                    launch_fp8_continuation_experts(
                        &kernels,
                        s,
                        &router,
                        &gate,
                        &down,
                        &state,
                        &scores,
                        &bias,
                        2.5,
                        selected,
                        scaled,
                        &gp,
                        &gs,
                        &dp,
                        &ds,
                        gate_view,
                        &residual,
                        rows,
                        top_k,
                        use_grouped.then_some((&grouped[0], &workspace)),
                    )
                };
                for (rows, top_k) in [
                    (usize::MAX, TOP),
                    (8192, TOP),
                    (MAX_ROWS + 1, TOP),
                    (1, TOP - 1),
                ] {
                    expect_invalid(launch_prefix(
                        rows, top_k, &selection, &scales, &scratch, false,
                    ));
                }
                expect_invalid(launch_prefix(
                    1,
                    TOP,
                    &selection.view::<u32, _>([MAX_ROWS, TOP]),
                    &scales,
                    &scratch,
                    false,
                ));
                expect_invalid(launch_prefix(
                    1,
                    TOP,
                    &selection,
                    &scales.slice(..TOP - 1),
                    &scratch,
                    false,
                ));
                expect_invalid(launch_prefix(
                    1,
                    TOP,
                    &selection,
                    &scales,
                    &scratch.slice(1..),
                    true,
                ));
                launch_prefix(0, 0, &selection, &scales, &scratch, false).unwrap();
                let untouched_selection = selection_store.to_page_locked_vec(s).unwrap();
                s.sync().unwrap();
                assert_eq!(&untouched_selection[..], &selection_poison[..]);
                let reference_gate_store = TensorView::<bf16>::calloc(s, [TOP, 2 * im]).unwrap();
                let reference_gate = reference_gate_store.split_at_col(im).0;
                let reference_selection = TensorView::<u32>::calloc(s, [TOP]).unwrap();
                let reference_scales = TensorView::<f32>::calloc(s, [TOP]).unwrap();
                let counts = TensorView::<u32>::calloc(s, [E]).unwrap();
                let block_selection = TensorView::<u32>::calloc(s, [MAX_PREFIX * TOP]).unwrap();
                let block_scales = TensorView::<f32>::calloc(s, [MAX_PREFIX * TOP]).unwrap();
                unsafe {
                    block_router
                        .launch(
                            &kernels,
                            s,
                            &block_selection,
                            &block_scales,
                            &counts,
                            &scores,
                            &bias,
                            2.5,
                            MAX_PREFIX,
                        )
                        .unwrap();
                }
                let block_selected = block_selection.to_page_locked_vec(s).unwrap();
                let block_scaled = block_scales.to_page_locked_vec(s).unwrap();
                let mut singleton_selected = Vec::new();
                let mut singleton_scaled = Vec::new();
                let mut singleton_gate = Vec::new();
                // Independent original BS1 launches, not the prefix helper.
                for row in 0..MAX_PREFIX {
                    let input = state.slice(row..row + 1);
                    let score = scores.slice(row..row + 1);
                    let output = reference.slice(row..row + 1);
                    unsafe {
                        router
                            .launch(
                                &kernels,
                                s,
                                &reference_selection,
                                &reference_scales,
                                &score,
                                &bias,
                                2.5,
                                1,
                            )
                            .unwrap();
                        gate.launch(
                            &kernels,
                            s,
                            &reference_gate,
                            &input,
                            &gp,
                            &gs,
                            &reference_selection,
                            TOP,
                        )
                        .unwrap();
                        down.launch(
                            &kernels,
                            s,
                            &output,
                            &reference_gate,
                            &dp,
                            &ds,
                            &reference_selection,
                            &reference_scales,
                            1,
                        )
                        .unwrap();
                    }
                    singleton_selected
                        .extend_from_slice(&reference_selection.to_page_locked_vec(s).unwrap());
                    singleton_scaled
                        .extend_from_slice(&reference_scales.to_page_locked_vec(s).unwrap());
                    let reference_gate_host = reference_gate_store.to_page_locked_vec(s).unwrap();
                    for top in 0..TOP {
                        singleton_gate.extend_from_slice(
                            &reference_gate_host[top * 2 * im..top * 2 * im + im],
                        );
                    }
                }
                assert_eq!(&block_selected[..], &singleton_selected[..]);
                assert!(
                    block_scaled
                        .iter()
                        .zip(&singleton_scaled)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let expected = reference_store.to_page_locked_vec(s).unwrap();
                if std::env::var("INFIRE_CONTINUATION_EXPERT_TILING_BENCH").as_deref() == Ok("1") {
                    for (variant, grouped_kernels) in grouped.iter().enumerate() {
                        let required = grouped_kernels.required_kernels();
                        for (phase, launcher, dynamic_smem) in [
                            ("gate", required[1], required[1].smem().unwrap()),
                            ("down", required[2], (2 << variant) * im * size_of::<bf16>()),
                        ] {
                            let function = kernels.as_ref().get(launcher.name()).unwrap();
                            let registers = function.attributes().num_regs;
                            let resident_ctas = function.occupancy(256, dynamic_smem).unwrap();
                            println!(
                                "expert_kernel_resources {{\"tp\":{tp},\"seed\":{seed},\"variant\":{variant},\"phase\":\"{phase}\",\"name\":{:?},\"registers\":{registers},\"resident_ctas\":{resident_ctas},\"dynamic_smem\":{dynamic_smem}}}",
                                launcher.name()
                            );
                        }
                    }
                    let variants = [
                        ("reference", None),
                        ("group2", Some(&grouped[0])),
                        ("group4", Some(&grouped[1])),
                    ];
                    for rows in [1, 16, 64] {
                        for &(label, grouped_kernels) in &variants {
                            residual_store
                                .view::<bf16, _>([residual_host.len()])
                                .write(s, &residual_host)
                                .unwrap();
                            let launch = |phase: &str| unsafe {
                                if phase == "chain" {
                                    launch_fp8_continuation_experts(
                                        &kernels,
                                        s,
                                        &router,
                                        &gate,
                                        &down,
                                        &state,
                                        &scores,
                                        &bias,
                                        2.5,
                                        &selection,
                                        &scales,
                                        &gp,
                                        &gs,
                                        &dp,
                                        &ds,
                                        &scratch,
                                        &residual,
                                        rows,
                                        TOP,
                                        grouped_kernels.map(|kernels| (kernels, &workspace)),
                                    )
                                    .unwrap();
                                } else if let Some(grouped) = grouped_kernels {
                                    if phase == "gate" {
                                        grouped
                                            .launch_gate(
                                                &kernels,
                                                s,
                                                &state,
                                                &gp,
                                                &gs,
                                                &workspace,
                                                rows * TOP,
                                            )
                                            .unwrap();
                                    } else {
                                        grouped
                                            .launch_down(
                                                &kernels,
                                                s,
                                                &dp,
                                                &ds,
                                                &workspace,
                                                rows * TOP,
                                            )
                                            .unwrap();
                                        grouped
                                            .launch_add(
                                                &kernels, s, &residual, &scales, &workspace, rows,
                                            )
                                            .unwrap();
                                    }
                                } else if phase == "gate" {
                                    gate.launch(
                                        &kernels,
                                        s,
                                        &scratch,
                                        &state,
                                        &gp,
                                        &gs,
                                        &selection,
                                        rows * TOP,
                                    )
                                    .unwrap();
                                } else {
                                    down.launch(
                                        &kernels, s, &residual, &scratch, &dp, &ds, &selection,
                                        &scales, rows,
                                    )
                                    .unwrap();
                                }
                            };
                            launch("chain");
                            let got = residual_store.to_page_locked_vec(s).unwrap();
                            let got_gate = scratch_store.to_page_locked_vec(s).unwrap();
                            for row in 0..rows {
                                for col in 0..H {
                                    let i = (row + GUARD) * state_stride + 16 + col;
                                    assert_eq!(
                                        got[i].to_bits(),
                                        expected[i].to_bits(),
                                        "tiling={label} tp={tp} rows={rows} row={row} col={col}"
                                    );
                                }
                            }
                            for row in 0..rows * TOP {
                                for col in 0..im {
                                    let i = (row + GUARD) * scratch_stride + 16 + col;
                                    assert_eq!(
                                        got_gate[i].to_bits(),
                                        singleton_gate[row * im + col].to_bits(),
                                        "gate tiling={label} tp={tp} rows={rows} row={row} col={col}"
                                    );
                                }
                            }
                            for phase in ["gate", "down", "chain"] {
                                s.begin_capture().unwrap();
                                launch(phase);
                                let graph = s.end_capture().unwrap().instantiate().unwrap();
                                for _ in 0..10 {
                                    graph.launch(s).unwrap();
                                }
                                s.sync().unwrap();
                                let start = ctx.device().new_event_with_timing().unwrap();
                                let end = ctx.device().new_event_with_timing().unwrap();
                                for run in 0..3 {
                                    s.record_event(&start).unwrap();
                                    for _ in 0..20 {
                                        graph.launch(s).unwrap();
                                    }
                                    s.record_event(&end).unwrap();
                                    s.sync().unwrap();
                                    let gpu_us =
                                        end.time_since(&start).unwrap().as_secs_f64() * 1e6 / 20.0;
                                    println!(
                                        "expert_tiling_timing {{\"tp\":{tp},\"seed\":{seed},\"rows\":{rows},\"variant\":\"{label}\",\"phase\":\"{phase}\",\"run\":{run},\"iterations\":20,\"gpu_us\":{gpu_us:.6},\"singleton_bits_equal\":true}}"
                                    );
                                }
                            }
                        }
                    }
                }
                let mut cases = 0;
                for _repetition in 0..2 {
                    for prefix in [0, 1, 2, 3, 4, 8, 16, 32, 64, 65, 66, 132, MAX_PREFIX] {
                        for suffix in [0, 512] {
                            for (variant, grouped_kernels) in grouped.iter().enumerate() {
                                residual_store
                                    .view::<bf16, _>([residual_host.len()])
                                    .write(s, &residual_host)
                                    .unwrap();
                                scratch_store
                                    .view::<bf16, _>([scratch_poison.len()])
                                    .write(s, &scratch_poison)
                                    .unwrap();
                                selection_store.write(s, &selection_poison).unwrap();
                                scale_store.write(s, &scale_poison).unwrap();
                                down_store
                                    .view::<bf16, _>([down_poison.len()])
                                    .write(s, &down_poison)
                                    .unwrap();
                                count_store.write(s, &count_poison).unwrap();
                                offset_store.write(s, &count_poison).unwrap();
                                task_store.write(s, &map_poison).unwrap();
                                source_store.write(s, &map_poison).unwrap();
                                unsafe {
                                    launch_fp8_continuation_experts(
                                        &kernels,
                                        s,
                                        &router,
                                        &gate,
                                        &down,
                                        &state.slice(..prefix + suffix),
                                        &scores.slice(..prefix + suffix),
                                        &bias,
                                        2.5,
                                        &selection,
                                        &scales,
                                        &gp,
                                        &gs,
                                        &dp,
                                        &ds,
                                        &scratch,
                                        &residual.slice(..prefix + suffix),
                                        prefix,
                                        TOP,
                                        Some((grouped_kernels, &workspace)),
                                    )
                                    .unwrap();
                                }
                                let got = residual_store.to_page_locked_vec(s).unwrap();
                                for index in 0..got.len() {
                                    let (row, col) = (index / state_stride, index % state_stride);
                                    let live = (GUARD..GUARD + prefix).contains(&row) && col >= 16;
                                    assert_eq!(
                                        got[index].to_bits(),
                                        if live {
                                            expected[index].to_bits()
                                        } else {
                                            residual_host[index].to_bits()
                                        },
                                        "tp={tp} seed={seed} prefix={prefix} suffix={suffix} row={row} col={col}"
                                    );
                                    if live {
                                        assert!(got[index].is_finite());
                                    }
                                }
                                let selected = selection_store.to_page_locked_vec(s).unwrap();
                                let scaled = scale_store.to_page_locked_vec(s).unwrap();
                                for i in 0..meta_len {
                                    if (META_GUARD..META_GUARD + prefix * TOP).contains(&i) {
                                        let r = i - META_GUARD;
                                        assert_eq!(selected[i], singleton_selected[r]);
                                        assert_eq!(
                                            scaled[i].to_bits(),
                                            singleton_scaled[r].to_bits()
                                        );
                                        assert!(
                                            scaled[i].is_finite()
                                                && ACTIVE.contains(&(selected[i] as usize))
                                        );
                                    } else {
                                        assert_eq!(selected[i], selection_poison[i]);
                                        assert_eq!(scaled[i].to_bits(), scale_poison[i].to_bits());
                                    }
                                }
                                let gate_after = scratch_store.to_page_locked_vec(s).unwrap();
                                for (index, value) in gate_after.iter().enumerate() {
                                    let (row, col) =
                                        (index / scratch_stride, index % scratch_stride);
                                    if (GUARD..GUARD + prefix * TOP).contains(&row)
                                        && (16..16 + im).contains(&col)
                                    {
                                        assert!(value.is_finite());
                                        assert_eq!(
                                            value.to_bits(),
                                            singleton_gate[(row - GUARD) * im + col - 16].to_bits(),
                                            "gate tp={tp} seed={seed} prefix={prefix} suffix={suffix} row={row} col={col}"
                                        );
                                    } else {
                                        assert_eq!(value.to_bits(), poison.to_bits());
                                    }
                                }
                                let down_after = down_store.to_page_locked_vec(s).unwrap();
                                for (index, value) in down_after.iter().enumerate() {
                                    let (row, col) = (index / down_stride, index % down_stride);
                                    if (GUARD..GUARD + prefix * TOP).contains(&row) && col >= 16 {
                                        assert!(value.is_finite());
                                    } else {
                                        assert_eq!(
                                            value.to_bits(),
                                            poison.to_bits(),
                                            "down guard variant={variant} prefix={prefix} row={row} col={col}"
                                        );
                                    }
                                }
                                let routed = prefix * TOP;
                                let task_rows = 2 << variant;
                                let capacity = routed.min(E + routed.saturating_sub(E) / task_rows);
                                let mut expected_counts = vec![0u32; E];
                                for &expert in &singleton_selected[..routed] {
                                    expected_counts[expert as usize] += 1;
                                }
                                let got_counts = count_store.to_page_locked_vec(s).unwrap();
                                let got_offsets = offset_store.to_page_locked_vec(s).unwrap();
                                let mut begin = 0;
                                let mut expected_tasks = Vec::new();
                                for (expert, &count) in expected_counts.iter().enumerate() {
                                    for chunk in (0..count as usize).step_by(task_rows) {
                                        let length = (count as usize - chunk).min(task_rows);
                                        expected_tasks.push(
                                            (begin + chunk) as u32
                                                | (expert as u32) << 16
                                                | ((length - 1) as u32) << 28,
                                        );
                                    }
                                    begin += count as usize;
                                    if prefix > 0 {
                                        assert_eq!(got_counts[META_GUARD + expert], count);
                                        assert_eq!(got_offsets[META_GUARD + expert], begin as u32);
                                    }
                                }
                                for i in 0..count_poison.len() {
                                    if prefix == 0 || !(META_GUARD..META_GUARD + E).contains(&i) {
                                        assert_eq!(got_counts[i], count_poison[i]);
                                        assert_eq!(got_offsets[i], count_poison[i]);
                                    }
                                }
                                let got_tasks = task_store.to_page_locked_vec(s).unwrap();
                                let got_sources = source_store.to_page_locked_vec(s).unwrap();
                                let mut seen = vec![false; routed];
                                for i in 0..meta_len {
                                    if (META_GUARD..META_GUARD + routed).contains(&i) {
                                        let source = got_sources[i] as usize;
                                        assert!(source < routed && !seen[source]);
                                        seen[source] = true;
                                    } else {
                                        assert_eq!(got_sources[i], map_poison[i]);
                                    }
                                    if (META_GUARD..META_GUARD + capacity).contains(&i) {
                                        let task = i - META_GUARD;
                                        assert_eq!(
                                            got_tasks[i],
                                            expected_tasks.get(task).copied().unwrap_or(u32::MAX)
                                        );
                                    } else {
                                        assert_eq!(got_tasks[i], map_poison[i]);
                                    }
                                }
                                assert!(seen.iter().all(|&value| value));
                                for &task in &expected_tasks {
                                    let start = (task & 0xffff) as usize;
                                    let expert = (task >> 16) & 0xfff;
                                    let length = (task >> 28) as usize + 1;
                                    for target in start..start + length {
                                        let source = got_sources[META_GUARD + target] as usize;
                                        assert_eq!(singleton_selected[source], expert);
                                    }
                                }
                            }
                            cases += 1;
                        }
                    }
                }
                assert_eq!(cases, 52);
                for (tensor, expected) in
                    [(&state_store, &state_host), (&scores_store, &score_host)]
                {
                    assert!(
                        tensor
                            .to_page_locked_vec(s)
                            .unwrap()
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                assert!(
                    bias.to_page_locked_vec(s)
                        .unwrap()
                        .iter()
                        .zip(&bias_host)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                for (expert, packed, scale, dpacked, dscale) in &weight_inputs {
                    assert_eq!(
                        &gp.slice(*expert..*expert + 1)
                            .to_page_locked_vec(s)
                            .unwrap()[..],
                        &packed[..]
                    );
                    assert!(
                        gs.slice(*expert..*expert + 1)
                            .to_page_locked_vec(s)
                            .unwrap()
                            .iter()
                            .zip(scale)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert_eq!(
                        &dp.slice(*expert..*expert + 1)
                            .to_page_locked_vec(s)
                            .unwrap()[..],
                        &dpacked[..]
                    );
                    assert!(
                        ds.slice(*expert..*expert + 1)
                            .to_page_locked_vec(s)
                            .unwrap()
                            .iter()
                            .zip(dscale)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                println!(
                    "fp8_expert_continuation_geometry tp={tp} hidden={H} intermediate={im} seed={seed} cases={cases} singleton_bits_equal=true router_block_warp_bits_equal=true prompt_suffix_bits_preserved=true input_bits_preserved=true output_scratch_metadata_guards=true slots1024_preserved=true grouped_variants=2 variant_cases=104"
                );
            }
        }
    }

    #[test]
    fn marlin_chunk_schedule_defaults_on_and_exact_zero_opts_out() {
        assert!(marlin_chunk_schedule_enabled(None));
        assert!(!marlin_chunk_schedule_enabled(Some(OsStr::new("0"))));

        for value in ["", "00", "1", "false"] {
            assert!(marlin_chunk_schedule_enabled(Some(OsStr::new(value))));
        }
    }

    #[test]
    fn marlin_gate_schedule_covers_every_decode_batch_through_64() {
        use MarlinGateSchedule::*;

        let chunk_schedule = marlin_chunk_schedule_enabled(None);
        for batch_size in 1..=64 {
            let routed_rows = batch_size * 8;
            let expected = match batch_size {
                1 => None,
                2 => Some(Rows32),
                3 => Some(Rows),
                _ => Some(Chunks64),
            };
            assert_eq!(
                marlin_gate_schedule(chunk_schedule, true, batch_size, routed_rows),
                expected,
                "batch_size={batch_size}"
            );
        }
    }

    #[test]
    fn marlin_compact_chunks_match_prefix_map_dispatch() {
        for batch_size in 1..=65 {
            let routed_rows = batch_size * 8;
            for chunk_schedule in [false, true] {
                for no_prefill_groups in [false, true] {
                    let schedule = marlin_gate_schedule(
                        chunk_schedule,
                        no_prefill_groups,
                        batch_size,
                        routed_rows,
                    );
                    let compact =
                        schedule.is_some_and(|schedule| schedule.uses_compact_chunks(routed_rows));
                    assert_eq!(
                        compact,
                        chunk_schedule && no_prefill_groups && (5..=64).contains(&batch_size),
                        "batch_size={batch_size} chunk={chunk_schedule} no_prefill={no_prefill_groups}"
                    );
                }
            }
        }

        // Packed tasks require the prefix map, not the <=32-routed sort map,
        // and never bypass the 16-bit routed-row or BS65 gather fallbacks.
        for batch_size in [5, 31, 32, 64, 65] {
            for routed_rows in [15, 16, 31, 32, 33, 64, 65_535, 65_536] {
                let schedule = marlin_gate_schedule(true, true, batch_size, routed_rows);
                assert_eq!(
                    schedule.is_some_and(|schedule| schedule.uses_compact_chunks(routed_rows)),
                    batch_size <= 64 && (33..=65_535).contains(&routed_rows),
                    "batch_size={batch_size} routed_rows={routed_rows}"
                );
            }
        }
    }

    #[test]
    fn marlin_gate_schedule_has_exact_batch_and_routed_grid_boundaries() {
        use MarlinGateSchedule::*;

        let chunk_schedule = marlin_chunk_schedule_enabled(None);
        for (batch_size, routed_rows, expected) in [
            (31, 31 * 8, Chunks64),
            (32, 32 * 8, Chunks64),
            (64, 64 * 8, Chunks64),
            (65, 65 * 8, Gather),
            (64, 65_535, Chunks64),
            (65, 65_535, Gather),
        ] {
            assert_eq!(
                marlin_gate_schedule(chunk_schedule, true, batch_size, routed_rows),
                Some(expected),
                "batch_size={batch_size} routed_rows={routed_rows}"
            );
        }

        for batch_size in [31, 32, 64, 65] {
            assert_eq!(
                marlin_gate_schedule(chunk_schedule, true, batch_size, 65_536),
                Some(Gather),
                "batch_size={batch_size}"
            );
        }
    }

    #[test]
    fn marlin_gate_schedule_selects_matching_down_schedule() {
        use MarlinGateSchedule::*;

        for (gate, down) in [
            (Plain, MarlinDownSchedule::Experts),
            (Gather, MarlinDownSchedule::Experts),
            (Rows, MarlinDownSchedule::Rows),
            (Rows32, MarlinDownSchedule::Rows),
            (Chunks64, MarlinDownSchedule::Chunks),
        ] {
            assert_eq!(gate.down_schedule(), down, "gate={gate:?}");
        }
    }

    #[test]
    fn marlin_gate_schedule_preserves_direct_row_mixed_and_opt_out_paths() {
        use MarlinGateSchedule::*;

        let chunk_schedule = marlin_chunk_schedule_enabled(None);
        let opted_out = marlin_chunk_schedule_enabled(Some(OsStr::new("0")));

        // Chunk scheduling leaves all pre-32 direct/row paths unchanged.
        for (routed_rows, expected) in [
            (15, None),
            (16, Some(Rows32)),
            (17, Some(Rows)),
            (31, Some(Rows)),
        ] {
            for enabled in [chunk_schedule, opted_out] {
                assert_eq!(
                    marlin_gate_schedule(enabled, true, 4, routed_rows),
                    expected
                );
            }
        }

        // The opt-out retains the old row/expert schedule for every BS1..64.
        for batch_size in 1..=64 {
            let routed_rows = batch_size * 8;
            let expected = match batch_size {
                1 => None,
                2 => Some(Rows32),
                3..=8 => Some(Rows),
                _ => Some(Gather),
            };
            assert_eq!(
                marlin_gate_schedule(opted_out, true, batch_size, routed_rows),
                expected,
                "opt-out batch_size={batch_size}"
            );
        }

        // Mixed/non-pure dispatch is independent of chunk scheduling.
        for batch_size in 1..=64 {
            let routed_rows = batch_size * 8;
            let expected = if batch_size == 1 { None } else { Some(Plain) };
            for enabled in [opted_out, chunk_schedule] {
                assert_eq!(
                    marlin_gate_schedule(enabled, false, batch_size, routed_rows),
                    expected,
                    "mixed batch_size={batch_size}"
                );
            }
        }
    }

    #[test]
    fn chunk_schedule_selects_shared_overlap_at_validated_decode_boundaries() {
        let default_chunk_schedule = marlin_chunk_schedule_enabled(None);
        let opted_out = marlin_chunk_schedule_enabled(Some(OsStr::new("0")));

        // Cover both changed boundaries and the unchanged small, opt-out,
        // other-TP, and Gather paths. Ungrouped Token/mixed submissions use the
        // same policy as all-Continue batches without changing graph admission.
        for (sizes, expected, opt_out_expected) in [
            (&[1, 2, 3, 4, 7][..], true, true),
            (&[8, 9, 15][..], false, true),
            (&[16][..], true, true),
            (&[17, 31, 32, 33, 48, 64][..], true, false),
            (&[65, 128][..], false, false),
        ] {
            for &size in sizes {
                for all_continue in [false, true] {
                    let batch = BatchInfo {
                        all_continue,
                        max_attn: size,
                        max_sample: size,
                        sample_count: size,
                        ..batch(size, 0)
                    };
                    assert_eq!(
                        moe_overlap_shared(8, batch, default_chunk_schedule),
                        expected,
                        "size={size} all_continue={all_continue}"
                    );
                    assert_eq!(
                        moe_overlap_shared(8, batch, opted_out),
                        opt_out_expected,
                        "opt-out size={size} all_continue={all_continue}"
                    );
                    for tp_shards in [1, 2, 4, 16] {
                        assert!(!moe_overlap_shared(
                            tp_shards,
                            batch,
                            default_chunk_schedule
                        ));
                        assert!(!moe_overlap_shared(tp_shards, batch, opted_out));
                    }
                }
            }
        }
    }

    #[test]
    fn chunk_schedule_preserves_prefill_overlap_dispatch() {
        for tp_shards in [1, 2, 4, 8, 16] {
            for size in [4, 7, 8, 15, 16, 17, 32, 64, 65, 16_384] {
                let batch = batch(size, 1);
                let expected = tp_shards == 4 && size > DECODE_BATCH_THRESHOLD;
                assert_eq!(moe_overlap_shared(tp_shards, batch, true), expected);
                assert_eq!(moe_overlap_shared(tp_shards, batch, false), expected);
            }
        }
    }

    #[test]
    fn int4_large_dispatch_starts_at_prefill_threshold() {
        assert!(!kimi_int4_use_large(batch(16_383, 1)));
        assert!(kimi_int4_use_large(batch(16_384, 1)));
        assert!(!kimi_int4_use_large(batch(16_384, 0)));
    }

    #[test]
    fn int4_wgmma_launchers_match_tp4_and_tp8_profiles() {
        let tp4 = kimi_int4_wgmmas::<bf16>(256, 4);
        assert_eq!(
            tp4.gate_up.name(),
            "matmul_experts_wgmma<128,1,4,256,128,true>"
        );
        assert!(tp4.gate_up_large.is_none());
        assert_eq!(tp4.down.name(), "matmul_experts_wgmma<64,1,3,256,128,true>");
        assert!(tp4.down_large.is_none());

        let tp8 = kimi_int4_wgmmas::<bf16>(256, 8);
        assert_eq!(
            tp8.gate_up.name(),
            "matmul_experts_wgmma<128,1,3,256,64,true>"
        );
        assert_eq!(
            tp8.gate_up_large.as_ref().unwrap().name(),
            "matmul_experts_wgmma<128,1,4,256,128,true>"
        );
        assert_eq!(tp8.down.name(), "matmul_experts_wgmma<128,1,3,256,64,true>");
        assert_eq!(
            tp8.down_large.as_ref().unwrap().name(),
            "matmul_experts_wgmma<64,1,3,256,128,true>"
        );
    }
}
