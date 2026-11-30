use std::collections::{HashMap, HashSet};

use infire_model_bundle::ModelConfig;

use crate::cuda::context::CudaContext;
use crate::cuda::kernels::{PrefillInstruction, PromptParams};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::TensorDescriptor;
use crate::rope::compute_rope_factors;
use crate::{Result, TOKENS_PER_PAGE};

const ARENA_ALIGNMENT: usize = 128;

fn align_arena_offset(offset: usize) -> usize {
    offset.div_ceil(ARENA_ALIGNMENT) * ARENA_ALIGNMENT
}

pub struct CacheTensors<C: GpuDTypeSupport> {
    pub key_cache: TensorView<C>,
    pub key_cache_raw: TensorView<u8>,
    pub value_cache: TensorView<C>,
}

pub struct CudaComputeTensors<C: GpuDTypeSupport> {
    // Device side storage for params
    pub params: Box<[TensorView<PromptParams>]>,
    pub prefill_params: Box<[TensorView<PrefillInstruction>]>,
    pub sample_slots: Box<[TensorView<u32>]>,
    // Device side storage for double buffering of params
    pub params_in: Box<[TensorView<PromptParams>]>,
    pub prefill_params_in: Box<[TensorView<PrefillInstruction>]>,
    // Allocation map for cache pages
    pub alloc_map: TensorView<u32>,
    // Counts the frequencies of tokens in a prompt for penalty calculations
    pub frequencies: TensorView<u32>,
    // Precomputed frequencies for the RoPE transform
    pub rope_frequencies: TensorView<f32>,

    // Computational storage
    pub hidden_state: TensorView<C>,
    // Non-overlapping dense output scratch used only when sampled rows are
    // sparse in the full batch. Both residual parities are retained because
    // the TP peer path defers the final parity-B reduction to OutputPhase.
    pub compact_hidden_state: TensorView<C>,
    pub compact_hidden_state_b: TensorView<C>,
    pub compact_params: TensorView<PromptParams>,
    pub compact_tokens: TensorView<u32>,
    // Second (parity-B) residual buffer for the fused one-round peer
    // allreduce+RMSNorm decode path: the post-attention collective reduces
    // `hidden_state` into `hidden_state_b`, the post-FFN collective reduces
    // `hidden_state_b` back into `hidden_state`. Unused outside that path.
    pub hidden_state_b: TensorView<C>,
    // Hidden state coming from a previous pipe stage
    pub hidden_state_in: TensorView<C>,
    // Hidden state buffered for the next pipe stage
    pub hidden_state_out: TensorView<C>,
    // Sampled output tokens
    pub tokens: TensorView<u32>,

    pub cache: CacheTensors<C>,

    allocation: TensorView<u8>,
    alloc_mapping: HashMap<TensorDescriptor, usize>,
}

impl<C: GpuDTypeSupport> CudaComputeTensors<C> {
    pub fn get_tensor<T: GpuDTypeSupport>(&self, tensor: &TensorDescriptor) -> TensorView<T> {
        assert_eq!(tensor.dtype, T::DTYPE);

        let offset = *self.alloc_mapping.get(tensor).unwrap();

        self.allocation
            .slice(offset..tensor.byte_len() + offset)
            .view(&tensor.shape)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new<T, K>(
        ctx: &CudaContext<T, K>,
        cfg: &ModelConfig,
        max_batch_size: usize,
        max_tasks: usize,
        pipeline_depth: usize,
        key_cache_bytes: usize,
        key_cache_is_raw: bool,
        value_cache_len: usize,
        needs_frequencies: bool,
        required_tensors: HashSet<&TensorDescriptor>,
        required_output_tensors: Option<HashSet<&TensorDescriptor>>,
        cpu_output: bool,
    ) -> Result<Self> {
        ctx.set_current()?;
        let s = ctx.main_stream();

        let embeddings = cfg.max_position_embeddings;
        let rotary_dim = cfg.rotary_dim();
        let has_output_tensors = required_output_tensors.is_some();

        let mut params = Vec::new();
        let mut prefill_params = Vec::new();
        let mut sample_slots = Vec::new();
        let mut params_in = Vec::new();
        let mut prefill_params_in = Vec::new();

        // The arena packs, in order: tensors shared by the forward and output
        // stages (single copy, used by both), then forward-only tensors, then
        // output-only tensors. Forward-only and output-only tensors are NOT
        // overlapped: the output stage writes its result tensors (`logits`,
        // sample candidates) while forward-only scratch may still hold live data
        // reachable via an unsynced stream, so aliasing them silently corrupts
        // the output. Only tensors genuinely used by both stages share memory.
        let mut alloc_offset = 0;
        let mut alloc_mapping = HashMap::new();

        let mut insert_tensor = |tensor: &TensorDescriptor| {
            if alloc_mapping.contains_key(tensor) {
                return;
            }

            alloc_offset = align_arena_offset(alloc_offset);
            alloc_mapping.insert(tensor.clone(), alloc_offset);
            alloc_offset += tensor.byte_len();
        };

        if let Some(out) = required_output_tensors.as_ref() {
            let shared_tensors = required_tensors.intersection(out);

            for &tensor in shared_tensors {
                insert_tensor(tensor);
            }
        }

        for &tensor in &required_tensors {
            insert_tensor(tensor);
        }

        // NOTE: no `alloc_offset` reset here — output-only tensors are packed
        // after the forward-only tensors so the two never alias (see above).
        for &tensor in required_output_tensors.as_ref().into_iter().flatten() {
            insert_tensor(tensor);
        }

        let alloc_size = align_arena_offset(alloc_offset);
        // The arena holds the transform scratch (temp_hs, expert_hs, logits,
        // sample candidates...). Only the CPU-output path reads it host-side;
        // everything else is device-only. Host-pinned mapped memory reads back
        // at ~51 GB/s on the H200 VM (vs ~3.5 TB/s device), so keep the arena
        // device-resident whenever the CPU sampler is off.
        let allocated_block = if has_output_tensors && cpu_output {
            TensorView::<u8>::calloc_mapped(s, [alloc_size])?
        } else if crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled()
            && pipeline_depth == 1
        {
            // Plain device memory (not the pool): peers can map it, so the
            // sampler's candidate gather can be a device-side write.
            TensorView::<u8>::calloc_device(s, [alloc_size])?
        } else {
            TensorView::<u8>::calloc(s, [alloc_size])?
        };

        for _ in 0..pipeline_depth {
            params.push(TensorView::calloc(s, [max_batch_size])?);
            prefill_params.push(TensorView::calloc(s, [max_batch_size])?);
            sample_slots.push(TensorView::calloc(s, [max_batch_size])?);
            params_in.push(TensorView::calloc(s, [max_batch_size])?);
            prefill_params_in.push(TensorView::calloc(s, [max_batch_size])?);
        }

        let frequencies = if needs_frequencies {
            TensorView::calloc(s, [max_tasks, cfg.vocab_size])?
        } else {
            TensorView::calloc(s, [1, 1])?
        };
        // Device-resident hidden_state when the decode peer allreduce will
        // run: peers can only map plain device memory, and even NCCL is faster
        // off host-pinned pages. PP handoff and the CPU sampler read
        // hidden_state host-side, so those modes keep the mapped layout.
        let hs_device = crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled()
            && pipeline_depth == 1
            && !super::cpu_output_enabled();
        let (hidden_state, hidden_state_b, hidden_state_in, hidden_state_out) = if hs_device {
            (
                TensorView::calloc_device(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_device(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_device(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_device(s, [max_batch_size, cfg.hidden_size])?,
            )
        } else {
            (
                TensorView::calloc_mapped(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_mapped(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_mapped(s, [max_batch_size, cfg.hidden_size])?,
                TensorView::calloc_mapped(s, [max_batch_size, cfg.hidden_size])?,
            )
        };
        // Sampling can select at most one row per active task. Keep this
        // scratch task-sized rather than max-batch-sized: large prefill batches
        // can contain tens of thousands of token rows but only a small sparse
        // subset reaches the output head.
        let compact_hidden_state = TensorView::calloc(s, [max_tasks, cfg.hidden_size])?;
        let compact_hidden_state_b = TensorView::calloc(s, [max_tasks, cfg.hidden_size])?;
        let compact_params = TensorView::calloc(s, [max_tasks])?;
        let compact_tokens = TensorView::calloc(s, [max_tasks])?;
        let alloc_map =
            TensorView::calloc_mapped(s, [max_tasks, embeddings.div_ceil(TOKENS_PER_PAGE)])?;
        let tokens = if hs_device {
            // Peer-read by the token broadcast: plain device memory.
            TensorView::calloc_device(s, [max_batch_size])?
        } else {
            TensorView::calloc(s, [max_batch_size])?
        };
        let rope_frequencies = TensorView::load(s, &compute_rope_factors(cfg), [rotary_dim / 2])?;
        // Keep a valid device allocation even when an architecture omits one
        // side of the cache; CUDA allocation APIs reject zero-byte requests.
        // With disaggregation, Mooncake registers Kimi's raw KV arena for
        // GPUDirect RDMA; async pool allocations are not reliably registerable.
        // Standalone execution keeps all cache allocations in the pool.
        let key_cache_raw = if cfg!(feature = "disagg-pd") && key_cache_is_raw {
            TensorView::<u8>::calloc_device(s, [key_cache_bytes.max(1)])?
        } else {
            TensorView::<u8>::calloc(s, [key_cache_bytes.max(1)])?
        };
        let key_cache = if !key_cache_is_raw {
            key_cache_raw.view([key_cache_bytes.div_ceil(size_of::<C>()).max(1)])
        } else {
            TensorView::calloc(s, [1])?
        };
        let value_cache = TensorView::calloc(s, [value_cache_len.max(1)])?;

        let tensors = CudaComputeTensors {
            alloc_mapping,
            allocation: allocated_block,

            params: params.into(),
            prefill_params: prefill_params.into(),
            sample_slots: sample_slots.into(),

            params_in: params_in.into(),
            prefill_params_in: prefill_params_in.into(),

            frequencies,
            hidden_state,
            compact_hidden_state,
            compact_hidden_state_b,
            compact_params,
            compact_tokens,
            hidden_state_b,
            hidden_state_in,
            hidden_state_out,

            alloc_map,

            tokens,

            rope_frequencies,

            cache: CacheTensors {
                key_cache,
                key_cache_raw,
                value_cache,
            },
        };

        ctx.sync()?;

        Ok(tensors)
    }

    pub fn estimate_per_gpu_size(
        cfg: &ModelConfig,
        max_batch_size: usize,
        max_tasks: usize,
        pipeline_depth: usize,
        needs_frequencies: bool,
        output_tensor_size: usize,
        forward_arena_scratch: usize,
    ) -> usize {
        let embeddings = cfg.max_position_embeddings;
        let rotary_dim = cfg.rotary_dim();

        // params + params_in + prefill_params + prefill_params_in
        let mut total = max_batch_size
            * pipeline_depth
            * (size_of::<PromptParams>() + size_of::<PrefillInstruction>())
            * 2;
        total += max_batch_size * pipeline_depth * size_of::<u32>();
        // alloc_map
        total += max_tasks * embeddings.div_ceil(TOKENS_PER_PAGE) * size_of::<u32>();
        // frequencies
        total += if needs_frequencies {
            max_tasks * cfg.vocab_size * size_of::<u32>()
        } else {
            size_of::<u32>()
        };
        // rope
        total += rotary_dim / 2 * size_of::<f32>();
        total += max_batch_size * cfg.hidden_size * size_of::<C>() * 4;
        // Sparse sampled-row output scratch: both residual parities plus dense
        // params/tokens. These allocations never overlap persistent row state.
        total += max_tasks * cfg.hidden_size * size_of::<C>() * 2;
        total += max_tasks * (size_of::<PromptParams>() + size_of::<u32>());
        // output-only tensors
        total += output_tensor_size;
        // tokens
        total += max_batch_size * size_of::<u32>();
        // The forward compute arena's batch-proportional scratch (attention /
        // MLP / MoE buffers shared across layers). The cache-proportional
        // prefill scratch is NOT here -- it is reserved per-page via
        // `cache_scratch_width_per_token` in the cache solve.
        total += forward_arena_scratch;

        total
    }

    pub fn estimate_size(
        cfg: &ModelConfig,
        max_batch_size: usize,
        max_tasks: usize,
        pipeline_depth: usize,
        tensor_parallelism: usize,
        cpu_output: bool,
        output_tensor_size: usize,
        forward_arena_scratch: usize,
    ) -> usize {
        let output_stage_idx = if cpu_output { pipeline_depth - 1 } else { 0 };

        (0..pipeline_depth)
            .map(|stage_idx| {
                let is_output_stage = stage_idx == output_stage_idx;
                let needs_frequencies = !cpu_output && (stage_idx == 0 || is_output_stage);
                let stage_output_tensor_size = if is_output_stage {
                    output_tensor_size
                } else {
                    0
                };

                Self::estimate_per_gpu_size(
                    cfg,
                    max_batch_size,
                    max_tasks,
                    pipeline_depth,
                    needs_frequencies,
                    stage_output_tensor_size,
                    forward_arena_scratch,
                ) * tensor_parallelism
            })
            .sum()
    }
}
