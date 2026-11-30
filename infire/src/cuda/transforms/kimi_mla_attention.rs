//! Kimi-K2 Multi-head Latent Attention (MLA) phase -- Phase B (absorbed latent).
//!
//! The KV cache stores only one compact MLA latent row per token (MQA, shared
//! across heads): key `[kv_c (kv_lora) | k_pe (qk_rope)]`. There is no separate
//! value cache; absorbed attention aliases values to the key's `kv_c` prefix.
//! Rather than decompressing per-head K/V, the `kv_b_proj` up-projections are
//! absorbed at runtime onto the (few) new tokens:
//!
//! - `qa[h]      = W_UK[h]^T q_nope[h]`  folds the K up-proj into the query,
//!   so the score `qa·kv_c + q_pe·k_pe` equals the original 192-dim MLA score;
//! - `out[h]     = W_UV[h] o_latent[h]`  up-projects the latent attention output.
//!
//! Both are small grouped per-head matmuls over the `n` new tokens; absorbed
//! decode attention is WGMMA2 MQA over the latent cache.
//!
//! Weight layout (DeepseekV3 / Kimi-K2):
//!
//! - `q_a_proj`           `[q_lora_rank, hidden]`                (replicated)
//! - `kv_a_proj_with_mqa` `[kv_lora_rank + qk_rope, hidden]`     (replicated)
//! - `q_a_layernorm`      `[q_lora_rank]`                        (replicated)
//! - `kv_a_layernorm`     `[kv_lora_rank]`                       (replicated)
//! - `q_b_proj`           `[heads * (qk_nope + qk_rope), q_lora]` (head-sharded)
//! - `kv_b_proj`          `[heads * (qk_nope + v_head), kv_lora]` (head-sharded)
//! - `o_proj`             `[hidden, heads * v_head]`             (head-sharded)
//!
//! From `kv_b_proj` we precompute per rank:
//!
//! - `w_uk_t[h] = W_UK[h]^T` `[kv_lora, qk_nope]` for absorbed decode;
//! - `kv_up_proj = [all W_UK rows | all W_UV rows]` for one prefill GEMM;
//! - `w_uv[h] = W_UV[h]` `[v_head, kv_lora]` as a view of `kv_up_proj`'s V rows.

use cuda_jit::{Event, Stream};
use half::bf16;
use infire_model_bundle::{DType, DTypeSupport, ModelBundle, ModelConfig};
use std::collections::HashSet;

use crate::InfireError;
use crate::Result;
use crate::TOKENS_PER_PAGE;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::context::{CudaContext, CudaContextSet};
use crate::cuda::kernels::fa3_exact::{NativeExactMlaPrefillDirect, NativeFp8MlaPrefillDirect};
use crate::cuda::kernels::materialize_mla_kv::{
    Fp8Fa3PackKvKernelLauncher, GatherMlaLatentKernelLauncher,
    OverlayMlaCurrentLatentKernelLauncher,
};
use crate::cuda::kernels::mla::{
    FlashAttentionMlaReduceKernelLauncher, FlashAttentionMlaWgmma2KernelLauncher,
    MlaFp8PrepareKernelLauncher, MlaPrefillFp8QueryRopeKernelLauncher,
    MlaQkvNormScatterKernelLauncher, MlaQueryRopeKernelLauncher, mla_decode_wgmma_splits,
    mla_wgmma_dominant_splits, mla_wgmma_max_splits,
};
use crate::cuda::kernels::rope::RopeInPlaceKernelLauncher;
use crate::cuda::kernels::{CudaKernels, KernelLauncher, PromptParams};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader, TransformLoaderInfo};
use crate::cuda::{BatchInfo, MLA_DOMINANT_ROWS_CAP, MlaSplitProfile};
use crate::rope::rope_concentration_factor;

/// Static per-layer MLA dimensions derived from the Kimi config.
#[derive(Clone, Copy)]
struct MlaDims {
    hidden_size: usize,
    n_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
}

impl MlaDims {
    fn new(cfg: &ModelConfig) -> Self {
        let kimi = cfg.kimik2_specific.expect("Kimi config required for MLA");
        Self {
            hidden_size: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            q_lora_rank: kimi.q_lora_rank,
            kv_lora_rank: kimi.kv_lora_rank,
            qk_nope_head_dim: kimi.qk_nope_head_dim,
            qk_rope_head_dim: kimi.qk_rope_head_dim,
            v_head_dim: kimi.v_head_dim,
        }
    }

    /// Per-head query/key width (`qk_nope + qk_rope`).
    fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Per-head `kv_b_proj` output width (`qk_nope` for K plus `v_head` for V).
    fn kv_b_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.v_head_dim
    }

    /// `kv_a_proj_with_mqa` output width: the cached latent `[kv_c | k_pe]`.
    fn kv_a_out_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

/// Whether prompt (`Token`) rows have the single-slot layout required by the
/// non-absorbed prefill path. Other layouts use absorbed MLA attention.
fn native_prefill_layout_compatible(batch: BatchInfo, has_prefill: bool) -> bool {
    has_prefill && batch.prefill_groups > 0 && batch.prefill_single_slot_contiguous
}

/// Minimum attended history for the native FP8 direct kernel. Completed
/// shorter FP8-cache prompts may use transient BF16 direct-attention scratch.
pub const FP8_FA3_MIN_CONTEXT: usize = 7_936;

fn bf16_fa3_requested() -> bool {
    std::env::var("INFIRE_MLA_PREFILL_BF16_FA3").as_deref() == Ok("1")
}

fn fp8_fa3_enabled() -> bool {
    std::env::var("INFIRE_MLA_PREFILL_FP8_FA3").as_deref() != Ok("0")
}

fn bf16_fa3_cache_config_compatible(bf16_requested: bool, fp8_cache: bool) -> bool {
    !bf16_requested || !fp8_cache
}

/// `prefill_dense_total` sums distinct slot histories while
/// `prefill_max_cache_len` is their maximum, so equality detects one slot
/// within a batch without reading device instructions back.
fn use_fp8_fa3_prefill(batch: BatchInfo, fp8_enabled: bool) -> bool {
    fp8_enabled
        && batch.prefill_groups > 0
        && batch.prefill_single_slot_contiguous
        && batch.prefill_dense_total >= FP8_FA3_MIN_CONTEXT
        && batch.prefill_dense_total == batch.prefill_max_cache_len
}

// For a completed short prompt, dequantize the FP8 latent into the existing
// BF16 direct-attention scratch. KV storage and the exported pages remain FP8.
// The automatic BF16 path is limited to completed single-slot prompts;
// other submissions retain the ordinary absorbed/FP8 dispatch.
fn use_short_bf16_prefill(
    batch: BatchInfo,
    fp8_cache: bool,
    fp8_path_available: bool,
    scratch_rows: usize,
) -> bool {
    fp8_cache
        && fp8_path_available
        && batch.prefill_final
        && batch.prefill_single_slot_contiguous
        && batch.prefill_dense_total > 0
        && batch.prefill_dense_total < FP8_FA3_MIN_CONTEXT
        && batch.prefill_dense_total == batch.prefill_max_cache_len
        && batch.prefill_dense_total <= scratch_rows
}

fn use_direct_prefill(
    batch: BatchInfo,
    has_prefill: bool,
    fp8_enabled: bool,
    bf16_enabled: bool,
) -> bool {
    native_prefill_layout_compatible(batch, has_prefill)
        && (bf16_enabled || use_fp8_fa3_prefill(batch, fp8_enabled))
}

fn absorbed_row_count(
    batch: BatchInfo,
    has_prefill: bool,
    fp8_enabled: bool,
    bf16_enabled: bool,
) -> usize {
    if use_direct_prefill(batch, has_prefill, fp8_enabled, bf16_enabled) {
        batch.max_attn
    } else {
        batch.size
    }
}

fn partial_storage_rows(max_batch_size: usize) -> usize {
    max_batch_size.min(mla_wgmma_max_splits())
}

/// Keep continuation split association independent of unrelated prompt rows.
/// Fixed-size chunks reuse the existing partials in main-stream order; no
/// cache, serving tensor, admission bound or dtype changes. Prompt suffixes
/// retain the original full-batch split count.
///
/// # Safety
///
/// The existing WGMMA/reduce view, bounds and asynchronous-lifetime contracts
/// apply. The first `continuation_rows` rows are the existing attention prefix;
/// partials cover `partial_rows_cap` rows at the fixed maximum split count.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_fp8_continuation_attention<C: GpuDTypeSupport>(
    attention: &FlashAttentionMlaWgmma2KernelLauncher<C>,
    reduce: &FlashAttentionMlaReduceKernelLauncher<C>,
    kernels: &CudaKernels,
    stream: &Stream,
    out: &TensorView<C>,
    query: &TensorView<C>,
    query_fp8: &TensorView<u8>,
    key_cache: &TensorView<u8>,
    partial_o: &TensorView<f32>,
    partial_m: &TensorView<f32>,
    partial_l: &TensorView<f32>,
    params: &TensorView<PromptParams>,
    alloc_map: &TensorView<u32>,
    cache_layer: CacheLayerConfig,
    rows: usize,
    continuation_rows: usize,
    partial_rows_cap: usize,
    suffix_splits: usize,
) -> Result<()> {
    if !attention.fp8_cache()
        || query.shape().dim() != 2
        || query_fp8.shape().dim() != 2
        || out.shape().dim() != 2
        || params.shape().dim() != 1
        || continuation_rows > rows
        || rows > query.shape()[0]
        || rows > query_fp8.shape()[0]
        || rows > out.shape()[0]
        || rows > params.shape()[0]
        || partial_rows_cap == 0
        || suffix_splits == 0
        || (suffix_splits != 1 && rows - continuation_rows > partial_rows_cap)
    {
        return Err(InfireError::InvalidExecutionConfig(format!(
            "invalid FP8 continuation attention geometry: rows={rows}, prefix={continuation_rows}, partial_capacity={partial_rows_cap}, suffix_splits={suffix_splits}"
        )));
    }
    let splits = mla_wgmma_max_splits();
    for start in (0..continuation_rows).step_by(partial_rows_cap) {
        let end = start + (continuation_rows - start).min(partial_rows_cap);
        let chunk_rows = end - start;
        let query_chunk = query.slice(start..end);
        let fp8_chunk = query_fp8.slice(start..end);
        let out_chunk = out.slice(start..end);
        let params_chunk = params.slice(start..end);
        unsafe {
            attention.launch_selected(
                kernels,
                stream,
                &out_chunk,
                &query_chunk,
                Some(&fp8_chunk),
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                &params_chunk,
                alloc_map,
                cache_layer,
                chunk_rows,
                splits,
                0,
            )?;
            reduce.launch(
                kernels, stream, &out_chunk, partial_o, partial_m, partial_l, chunk_rows, splits,
            )?;
        }
    }
    if continuation_rows < rows {
        let query_suffix = query.slice(continuation_rows..rows);
        let fp8_suffix = query_fp8.slice(continuation_rows..rows);
        let out_suffix = out.slice(continuation_rows..rows);
        let params_suffix = params.slice(continuation_rows..rows);
        let suffix_rows = rows - continuation_rows;
        unsafe {
            attention.launch_selected(
                kernels,
                stream,
                &out_suffix,
                &query_suffix,
                Some(&fp8_suffix),
                key_cache,
                partial_o,
                partial_m,
                partial_l,
                &params_suffix,
                alloc_map,
                cache_layer,
                suffix_rows,
                suffix_splits,
                0,
            )?;
            if suffix_splits > 1 {
                reduce.launch(
                    kernels,
                    stream,
                    &out_suffix,
                    partial_o,
                    partial_m,
                    partial_l,
                    suffix_rows,
                    suffix_splits,
                )?;
            }
        }
    }
    Ok(())
}

struct Fp8Fa3PrefillPath<C: GpuDTypeSupport> {
    query_rope: MlaPrefillFp8QueryRopeKernelLauncher<C>,
    pack_kv: Fp8Fa3PackKvKernelLauncher<C>,
    attn: NativeFp8MlaPrefillDirect,
    q: Vec<TensorView<u8>>,
    k: Vec<TensorView<u8>>,
    k_pe: Vec<TensorView<u8>>,
    v: Vec<TensorView<u8>>,
    spill: Vec<TensorView<f32>>,
}

/// Bundle for the non-absorbed MLA prefill fast path. The `kv_b_proj`
/// up-projection gathers the paged latent and uses cuBLASLt to write the
/// combined per-head `[K_nope | V]` columns; the native direct attention kernel
/// reads strided column views of that output in place.
struct MlaPrefillPath<C: GpuDTypeSupport> {
    gather: GatherMlaLatentKernelLauncher<C>,
    overlay_current: Option<OverlayMlaCurrentLatentKernelLauncher<C>>,
    /// Independently implemented native SM90a prefill kernel
    /// (`fa3_native_exact_direct_192_128`): reads Q directly from `queries`
    /// and K/V directly from the strided `kv_up_g` column views plus `k_pe_g`
    /// via `PrefillInstruction`-computed slot bases, and writes O directly into
    /// `o_head` (no scatter/dense_k/pack_q/unpack_o step).
    native_exact_fa3_attn: NativeExactMlaPrefillDirect,
    fp8_fa3: Option<Fp8Fa3PrefillPath<C>>,
    /// Per-shard fused up-projection weight `[all W_UK rows | all W_UV rows]`,
    /// shape `[heads*(qk_nope+v_head), kv_lora]` (raw GEMM `b` matrix).
    kv_up_proj: Vec<TensorView<C>>,
    /// Per-shard dense gather/GEMM scratch (`[cache_tokens, ...]`).
    kv_c_g: Vec<TensorView<C>>,
    k_pe_g: Vec<TensorView<C>>,
    kv_up_g: Vec<TensorView<C>>,
}

struct MlaDualStreamEvents {
    start: Event,
    done: Event,
}

// CUDA events are device-owned handles used only while their owning shard is
// current. Kimi phases move between executor threads under that same invariant,
// just like CudaContext (which carries the engine's other events).
unsafe impl Send for MlaDualStreamEvents {}

struct KimiMlaAttentionPhase<C: GpuDTypeSupport> {
    tp_shards: usize,
    dims: MlaDims,
    cache_layer: CacheLayerConfig,

    // Fused replicated latent down-projection weight
    // [q_lora + kv_lora + qk_rope, hidden] = q_a_proj stacked over
    // kv_a_proj_with_mqa; one matmul produces the combined [q_latent | kv_c |
    // k_pe] row (sliced into strided sub-views downstream).
    qkv_down_proj: Vec<TensorView<C>>,
    q_a_layernorm: Vec<TensorView<C>>,
    kv_a_layernorm: Vec<TensorView<C>>,
    // Head-sharded projections.
    q_b_proj: Vec<TensorView<C>>,
    // Absorbed `kv_b_proj` views: `w_uk_t[h] = W_UK[h]^T`
    // `[kv_lora, qk_nope]`; `w_uv[h] = W_UV[h]` `[v_head, kv_lora]` aliases
    // the fused prefill weight allocation's V rows.
    w_uk_t: Vec<TensorView<C>>,
    w_uv: Vec<TensorView<C>>,
    o_proj: Vec<TensorView<C>>,

    // Kernel launchers.
    // Fused q_latent/kv_c RMSNorm + k_pe RoPE + cache scatter (one launch).
    norm_scatter: MlaQkvNormScatterKernelLauncher<C>,
    rope: RopeInPlaceKernelLauncher<C>,
    // Apply q_pe RoPE in place and splice it into the absorbed query tail.
    query_rope: MlaQueryRopeKernelLauncher<C>,
    // WGMMA2 absorbed decode partial pass plus the shared split-K reduce.
    attn_wgmma: FlashAttentionMlaWgmma2KernelLauncher<C>,
    fp8_prepare: Option<MlaFp8PrepareKernelLauncher>,
    attn_reduce: FlashAttentionMlaReduceKernelLauncher<C>,
    attn_reduce_single: FlashAttentionMlaReduceKernelLauncher<C>,
    // Max decode rows the split-K partial scratch is sized for; larger batches
    // use the WGMMA2 kernel's direct single-split output.
    split_rows_cap: usize,

    prefill: Option<MlaPrefillPath<C>>,

    // Compute-tensor arena the forward pass consumes.
    temp_hs: Vec<TensorView<C>>,
    // Combined down-projection output [n, q_lora + kv_lora + qk_rope]; sliced
    // into the (strided) q_latent | kv_c | k_pe sub-views at run time.
    qkv_latent: Vec<TensorView<C>>,
    queries: Vec<TensorView<C>>,
    query_eff: Vec<TensorView<C>>,
    o_latent: Vec<TensorView<C>>,
    o_head: Vec<TensorView<C>>,
    fp8_query: Vec<TensorView<u8>>,
    // Standard 64-slot split-K scratch used by fixed mode 0, rectangular mode
    // 2, mode 1's short suffix, and its rectangular fallback.
    partial_o: Vec<TensorView<f32>>,
    partial_m: Vec<TensorView<f32>>,
    partial_l: Vec<TensorView<f32>>,
    // Separate 128-slot scratch for mode 1's at-most-four-row long prefix and
    // mode 3's single row. Descriptor names are layer-independent, so the arena
    // shares it across every layer just like the standard partials above.
    dominant_partial_o: Vec<TensorView<f32>>,
    dominant_partial_m: Vec<TensorView<f32>>,
    dominant_partial_l: Vec<TensorView<f32>>,
    // Dedicated graph-capturable fork/rejoin events. WorkStreamSet's sync event
    // is shared by split children and must not be used for independent waits.
    dominant_events: Vec<MlaDualStreamEvents>,
}

pub struct KimiMlaAttentionPhaseBuilder<C: GpuDTypeSupport> {
    layer_idx: usize,
    tp_shards: usize,
    dims: MlaDims,
    cache_config: CacheLayerConfig,

    norm_scatter: MlaQkvNormScatterKernelLauncher<C>,
    rope: RopeInPlaceKernelLauncher<C>,
    query_rope: MlaQueryRopeKernelLauncher<C>,
    attn_wgmma: FlashAttentionMlaWgmma2KernelLauncher<C>,
    fp8_prepare: Option<MlaFp8PrepareKernelLauncher>,
    attn_reduce: FlashAttentionMlaReduceKernelLauncher<C>,
    attn_reduce_single: FlashAttentionMlaReduceKernelLauncher<C>,
    split_rows_cap: usize,

    prefill_gather: Option<GatherMlaLatentKernelLauncher<C>>,
    prefill_overlay_current: Option<OverlayMlaCurrentLatentKernelLauncher<C>>,
    prefill_native_exact_fa3: Option<NativeExactMlaPrefillDirect>,
    prefill_fp8_query_rope: Option<MlaPrefillFp8QueryRopeKernelLauncher<C>>,
    prefill_fp8_pack_kv: Option<Fp8Fa3PackKvKernelLauncher<C>>,
    prefill_native_fp8_fa3: Option<NativeFp8MlaPrefillDirect>,
    kv_c_g: Option<TensorDescriptor>,
    k_pe_g: Option<TensorDescriptor>,
    kv_up_g: Option<TensorDescriptor>,
    fa3_fp8_q: Option<TensorDescriptor>,
    fa3_fp8_k: Option<TensorDescriptor>,
    fa3_fp8_k_pe: Option<TensorDescriptor>,
    fa3_fp8_v: Option<TensorDescriptor>,
    fa3_fp8_spill: Option<TensorDescriptor>,

    temp_hs: TensorDescriptor,
    qkv_latent: TensorDescriptor,
    queries: TensorDescriptor,
    query_eff: TensorDescriptor,
    o_latent: TensorDescriptor,
    o_head: TensorDescriptor,
    fp8_query: Option<TensorDescriptor>,
    partial_o: TensorDescriptor,
    partial_m: TensorDescriptor,
    partial_l: TensorDescriptor,
    dominant_partial_o: Option<TensorDescriptor>,
    dominant_partial_m: Option<TensorDescriptor>,
    dominant_partial_l: Option<TensorDescriptor>,
}

impl<C: GpuDTypeSupport> KimiMlaAttentionPhaseBuilder<C> {
    pub fn new(
        cfg: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
        cache_config: CacheLayerConfig,
    ) -> Self {
        let tp_shards = tensor_parallelism.max(1);
        let dims = MlaDims::new(cfg);

        assert_eq!(
            dims.n_heads % tp_shards,
            0,
            "attention heads must be divisible by tensor parallel shards"
        );

        let heads_per_rank = dims.n_heads / tp_shards;
        let qk_head = dims.qk_head_dim();
        let kv_len = heads_per_rank * qk_head;
        let query_eff_head = dims.kv_lora_rank + dims.qk_rope_head_dim;
        let max_pos = cfg.max_position_embeddings;

        // The absorbed score `qa·kv_c + q_pe·k_pe` is numerically identical to
        // the original `qk_head`-dim MLA score, so the softmax scale stays
        // `1/sqrt(qk_head)` folded with the YaRN concentration factor.
        let scale = (qk_head as f32).sqrt().recip() * rope_concentration_factor(cfg);

        assert!(
            FlashAttentionMlaWgmma2KernelLauncher::<C>::supported(
                dims.kv_lora_rank,
                dims.qk_rope_head_dim,
                heads_per_rank,
            ),
            "Kimi MLA decode requires WGMMA2 support: kv_lora=512, rope=64, heads_per_rank<=64, TOKENS_PER_PAGE=64"
        );
        let fp8_cache = crate::arch::kimi_fp8_cache_enabled();
        let bf16_requested = bf16_fa3_requested();
        assert!(
            bf16_fa3_cache_config_compatible(bf16_requested, fp8_cache),
            "INFIRE_MLA_PREFILL_BF16_FA3=1 is incompatible with INFIRE_KIMI_FP8_KV_CACHE=1"
        );
        let native_prefill = cache_config.enable_native_prefill;
        let fp8_fa3 =
            native_prefill && C::DTYPE == bf16::DTYPE && !bf16_requested && fp8_fa3_enabled();
        let attn_wgmma = FlashAttentionMlaWgmma2KernelLauncher::new(
            dims.kv_lora_rank,
            dims.qk_rope_head_dim,
            heads_per_rank,
            max_pos,
            scale,
        );
        let attn_wgmma = if fp8_cache {
            assert_eq!(
                C::DTYPE,
                bf16::DTYPE,
                "FP8 MLA cache requires BF16 activations"
            );
            attn_wgmma.with_fp8_cache()
        } else {
            attn_wgmma
        };
        let attn_reduce =
            FlashAttentionMlaReduceKernelLauncher::new(dims.kv_lora_rank, heads_per_rank, scale);
        let attn_reduce_single = FlashAttentionMlaReduceKernelLauncher::with_config(
            dims.kv_lora_rank,
            heads_per_rank,
            scale,
            8,
        );

        let split_rows_cap = max_batch_size.min(mla_wgmma_max_splits());
        let partial_storage_rows = partial_storage_rows(max_batch_size);
        let fp8_prepare = fp8_cache.then(|| MlaFp8PrepareKernelLauncher::new(heads_per_rank));

        let td = |name: &'static str, cols: usize| {
            TensorDescriptor::new(name, C::DTYPE, [max_batch_size, cols])
        };
        let tdf = |name: &'static str, cols: usize| {
            TensorDescriptor::new(name, f32::DTYPE, [partial_storage_rows, cols])
        };
        let fp8_query = fp8_cache.then(|| {
            TensorDescriptor::new(
                "kimi_fp8_query",
                DType::Uint8,
                [max_batch_size, heads_per_rank * 576],
            )
        });
        let prefill_fp8_query_rope = fp8_fa3.then(|| {
            MlaPrefillFp8QueryRopeKernelLauncher::new(
                dims.qk_nope_head_dim,
                dims.kv_lora_rank,
                dims.qk_rope_head_dim,
                heads_per_rank,
            )
        });
        // Reinterpret whole blocks without allocating padding. Unaligned
        // configured capacities retain the accepted row-major native path.
        let blocked_fp8_v = max_pos.is_multiple_of(32) && max_batch_size.is_multiple_of(32);
        let prefill_fp8_pack_kv = fp8_fa3.then(|| {
            let pack = Fp8Fa3PackKvKernelLauncher::new(
                heads_per_rank,
                dims.qk_nope_head_dim,
                dims.qk_rope_head_dim,
                dims.v_head_dim,
            );
            if blocked_fp8_v {
                pack.with_blocked_values()
            } else {
                pack
            }
        });
        let prefill_native_fp8_fa3 = fp8_fa3.then(|| {
            let attn = NativeFp8MlaPrefillDirect::new(heads_per_rank, qk_head, dims.v_head_dim)
                .with_batch_order()
                .with_softmax_scale(scale);
            if blocked_fp8_v {
                attn.with_blocked_values()
            } else {
                attn
            }
        });
        // Q/O scale with the configured batch cap; K/V scale only with the
        // model context cap because the route accepts one distinct slot.
        let fa3_fp8_q = fp8_fa3.then(|| {
            TensorDescriptor::new(
                "kimi_mla_fa3_fp8_q",
                DType::Uint8,
                [max_batch_size, heads_per_rank * qk_head],
            )
        });
        let fa3_fp8_k = fp8_fa3.then(|| {
            TensorDescriptor::new(
                "kimi_mla_fa3_fp8_k",
                DType::Uint8,
                [max_pos, heads_per_rank * dims.qk_nope_head_dim],
            )
        });
        let fa3_fp8_k_pe = fp8_fa3.then(|| {
            TensorDescriptor::new(
                "kimi_mla_fa3_fp8_k_pe",
                DType::Uint8,
                [max_pos, dims.qk_rope_head_dim],
            )
        });
        let fa3_fp8_v = fp8_fa3.then(|| {
            TensorDescriptor::new(
                "kimi_mla_fa3_fp8_v",
                DType::Uint8,
                [max_pos, heads_per_rank * dims.v_head_dim],
            )
        });
        let fa3_fp8_spill = fp8_fa3.then(|| {
            TensorDescriptor::new(
                "kimi_mla_fa3_fp8_spill",
                f32::DTYPE,
                [
                    max_batch_size.next_multiple_of(128),
                    heads_per_rank * dims.v_head_dim,
                ],
            )
        });

        // Non-absorbed prefill fast path: gather the paged latent, up-project it
        // with cuBLASLt, then run native direct flash attention over strided
        // column views. The dense scratch is shared across layers and sized to
        // the full page arena so any slot's history fits.
        let (
            prefill_gather,
            prefill_overlay_current,
            prefill_native_exact_fa3,
            kv_c_g,
            k_pe_g,
            kv_up_g,
        ) = if native_prefill {
            let gather = GatherMlaLatentKernelLauncher::new(
                dims.kv_lora_rank,
                dims.qk_rope_head_dim,
                max_pos,
            );
            let gather = if fp8_cache {
                gather.with_fp8_cache()
            } else {
                gather
            };
            let overlay_current = fp8_cache.then(|| {
                OverlayMlaCurrentLatentKernelLauncher::new(
                    dims.q_lora_rank,
                    dims.kv_lora_rank,
                    dims.qk_rope_head_dim,
                )
            });
            let native_exact_fa3 =
                NativeExactMlaPrefillDirect::new(heads_per_rank, qk_head, dims.v_head_dim)
                    .with_softmax_scale(scale);
            let cache_tokens = cache_config.page_cnt * TOKENS_PER_PAGE;
            let kv_c_g = TensorDescriptor::new(
                "kimi_mla_kv_c_g",
                C::DTYPE,
                [cache_tokens, dims.kv_lora_rank],
            );
            let k_pe_g = TensorDescriptor::new(
                "kimi_mla_k_pe_g",
                C::DTYPE,
                [cache_tokens, dims.qk_rope_head_dim],
            );
            let kv_up_g = TensorDescriptor::new(
                "kimi_mla_kv_up_g",
                C::DTYPE,
                [cache_tokens, heads_per_rank * dims.kv_b_head_dim()],
            );
            (
                Some(gather),
                overlay_current,
                Some(native_exact_fa3),
                Some(kv_c_g),
                Some(k_pe_g),
                Some(kv_up_g),
            )
        } else {
            (None, None, None, None, None, None)
        };
        let norm_scatter = MlaQkvNormScatterKernelLauncher::new(
            dims.q_lora_rank,
            dims.kv_lora_rank,
            dims.qk_rope_head_dim,
            max_pos,
            cfg.rms_norm_eps,
        );
        let norm_scatter = if fp8_cache {
            norm_scatter.with_fp8_cache()
        } else {
            norm_scatter
        };

        Self {
            layer_idx,
            tp_shards,
            dims,
            cache_config,

            norm_scatter,
            rope: RopeInPlaceKernelLauncher::new(dims.qk_rope_head_dim),
            query_rope: MlaQueryRopeKernelLauncher::new(
                dims.qk_nope_head_dim,
                dims.kv_lora_rank,
                dims.qk_rope_head_dim,
                heads_per_rank,
            ),
            attn_wgmma,
            fp8_prepare,
            attn_reduce,
            attn_reduce_single,
            split_rows_cap,

            prefill_gather,
            prefill_overlay_current,
            prefill_native_exact_fa3,
            prefill_fp8_query_rope,
            prefill_fp8_pack_kv,
            prefill_native_fp8_fa3,
            kv_c_g,
            k_pe_g,
            kv_up_g,
            fa3_fp8_q,
            fa3_fp8_k,
            fa3_fp8_k_pe,
            fa3_fp8_v,
            fa3_fp8_spill,

            temp_hs: td("temp_hs", dims.hidden_size),
            qkv_latent: td(
                "kimi_qkv_latent",
                dims.q_lora_rank + dims.kv_lora_rank + dims.qk_rope_head_dim,
            ),
            queries: td("kimi_queries", kv_len),
            query_eff: td("kimi_query_eff", heads_per_rank * query_eff_head),
            o_latent: td("kimi_o_latent", heads_per_rank * dims.kv_lora_rank),
            o_head: td("kimi_o_head", heads_per_rank * dims.v_head_dim),
            fp8_query,
            partial_o: tdf(
                "mla_partial_o",
                mla_wgmma_max_splits() * heads_per_rank * dims.kv_lora_rank,
            ),
            partial_m: tdf("mla_partial_m", mla_wgmma_max_splits() * heads_per_rank),
            partial_l: tdf("mla_partial_l", mla_wgmma_max_splits() * heads_per_rank),
            dominant_partial_o: Some({
                TensorDescriptor::new(
                    "mla_dominant_partial_o",
                    f32::DTYPE,
                    [
                        MLA_DOMINANT_ROWS_CAP,
                        mla_wgmma_dominant_splits() * heads_per_rank * dims.kv_lora_rank,
                    ],
                )
            }),
            dominant_partial_m: Some({
                TensorDescriptor::new(
                    "mla_dominant_partial_m",
                    f32::DTYPE,
                    [
                        MLA_DOMINANT_ROWS_CAP,
                        mla_wgmma_dominant_splits() * heads_per_rank,
                    ],
                )
            }),
            dominant_partial_l: Some({
                TensorDescriptor::new(
                    "mla_dominant_partial_l",
                    f32::DTYPE,
                    [
                        MLA_DOMINANT_ROWS_CAP,
                        mla_wgmma_dominant_splits() * heads_per_rank,
                    ],
                )
            }),
        }
    }
}

impl<C: GpuDTypeSupport> TransformLoaderInfo<C> for KimiMlaAttentionPhaseBuilder<C> {
    fn required_kernels(&self) -> HashSet<&dyn KernelLauncher> {
        let mut set = HashSet::from([
            &self.norm_scatter as &dyn KernelLauncher,
            &self.rope as &dyn KernelLauncher,
            &self.query_rope as &dyn KernelLauncher,
        ]);
        if let Some(prepare) = &self.fp8_prepare {
            set.insert(prepare as &dyn KernelLauncher);
        }
        set.insert(&self.attn_wgmma as &dyn KernelLauncher);
        set.insert(&self.attn_reduce as &dyn KernelLauncher);
        set.insert(&self.attn_reduce_single as &dyn KernelLauncher);
        if let Some(g) = &self.prefill_gather {
            set.insert(g as &dyn KernelLauncher);
        }
        if let Some(o) = &self.prefill_overlay_current {
            set.insert(o as &dyn KernelLauncher);
        }
        if let Some(a) = &self.prefill_native_exact_fa3 {
            set.insert(a as &dyn KernelLauncher);
        }
        if let Some(rope) = &self.prefill_fp8_query_rope {
            set.insert(rope as &dyn KernelLauncher);
        }
        if let Some(pack) = &self.prefill_fp8_pack_kv {
            set.insert(pack as &dyn KernelLauncher);
        }
        if let Some(attn) = &self.prefill_native_fp8_fa3 {
            set.insert(attn as &dyn KernelLauncher);
        }
        set
    }

    fn required_compute_tensors(&self) -> HashSet<&TensorDescriptor> {
        let mut set = HashSet::from([
            &self.temp_hs,
            &self.qkv_latent,
            &self.queries,
            &self.query_eff,
            &self.o_latent,
            &self.o_head,
            &self.partial_o,
            &self.partial_m,
            &self.partial_l,
        ]);
        for t in [
            &self.dominant_partial_o,
            &self.dominant_partial_m,
            &self.dominant_partial_l,
            &self.fp8_query,
            &self.kv_c_g,
            &self.k_pe_g,
            &self.kv_up_g,
            &self.fa3_fp8_q,
            &self.fa3_fp8_k,
            &self.fa3_fp8_k_pe,
            &self.fa3_fp8_v,
            &self.fa3_fp8_spill,
        ]
        .into_iter()
        .flatten()
        {
            set.insert(t);
        }
        set
    }
}

impl<C: GpuDTypeSupport, A: CudaLoader> TransformLoader<C, A> for KimiMlaAttentionPhaseBuilder<C> {
    fn load(
        self: Box<Self>,
        bundle: &ModelBundle,
        gpu: &CudaContextSet<CudaComputeTensors<C>, ()>,
    ) -> Result<Box<dyn Transform<C>>> {
        let s = *self;
        let tp = gpu.len();
        assert_eq!(tp, s.tp_shards, "tensor parallel shard count mismatch");

        let d = s.dims;
        let hidden = d.hidden_size;
        let heads_per_rank = d.n_heads / tp;
        let head_dim = d.qk_head_dim();
        let kv_b_head_dim = d.kv_b_head_dim();
        let kv_a_out_dim = d.kv_a_out_dim();
        let total_o_cols = d.n_heads * d.v_head_dim;
        let qk_nope = d.qk_nope_head_dim;
        let kv_lora = d.kv_lora_rank;
        let v_head = d.v_head_dim;
        // `o_proj` now consumes the (unpadded) per-head `v_head` attention output.
        let o_cols = heads_per_rank * v_head;

        let name = |suffix: &str| format!("layers.{}.self_attn.{suffix}.weight", s.layer_idx);

        // Bundle reads must happen on this (non-thread) scope; the extracted
        // `&[C]` slices are Sync and can be shared into the per-shard threads.
        let q_a_proj = A::get_prefixed_tensor(bundle, name("q_a_proj"), &[d.q_lora_rank, hidden])?;
        let kv_a_proj =
            A::get_prefixed_tensor(bundle, name("kv_a_proj_with_mqa"), &[kv_a_out_dim, hidden])?;
        let q_a_layernorm =
            A::get_prefixed_tensor(bundle, name("q_a_layernorm"), &[d.q_lora_rank])?;
        let kv_a_layernorm =
            A::get_prefixed_tensor(bundle, name("kv_a_layernorm"), &[d.kv_lora_rank])?;
        let q_b_proj = A::get_prefixed_tensor(
            bundle,
            name("q_b_proj"),
            &[d.n_heads * head_dim, d.q_lora_rank],
        )?;
        let kv_b_proj = A::get_prefixed_tensor(
            bundle,
            name("kv_b_proj"),
            &[d.n_heads * kv_b_head_dim, d.kv_lora_rank],
        )?;
        let o_proj = A::get_prefixed_tensor(bundle, name("o_proj"), &[hidden, total_o_cols])?;

        let q_a_proj = q_a_proj.data()?;
        let kv_a_proj = kv_a_proj.data()?;
        let q_a_layernorm = q_a_layernorm.data()?;
        let kv_a_layernorm = kv_a_layernorm.data()?;
        let q_b_proj = q_b_proj.data()?;
        let kv_b_proj = kv_b_proj.data()?;
        let o_proj = o_proj.data()?;

        // Fuse the latent down-projections into a single weight
        // [q_lora + kv_lora + qk_rope, hidden] = q_a_proj stacked over
        // kv_a_proj_with_mqa (whose rows are already [kv_c | k_pe]). One matmul
        // then produces the combined [q_latent | kv_c | k_pe] row; the sub-fields
        // are sliced as strided views and RMSNorm/RoPE/scatter all take the row
        // stride, so no unpack copy is needed.
        let qkv_down_rows = d.q_lora_rank + kv_a_out_dim;
        let mut qkv_down_proj = Vec::with_capacity(qkv_down_rows * hidden);
        qkv_down_proj.extend_from_slice(q_a_proj);
        qkv_down_proj.extend_from_slice(kv_a_proj);

        let temp_hs_desc = &s.temp_hs;
        let qkv_latent_desc = &s.qkv_latent;
        let queries_desc = &s.queries;
        let query_eff_desc = &s.query_eff;
        let o_latent_desc = &s.o_latent;
        let o_head_desc = &s.o_head;
        let fp8_query_desc = s.fp8_query.as_ref();
        let partial_o_desc = &s.partial_o;
        let partial_m_desc = &s.partial_m;
        let partial_l_desc = &s.partial_l;
        let dominant_partial_o_desc = s.dominant_partial_o.as_ref();
        let dominant_partial_m_desc = s.dominant_partial_m.as_ref();
        let dominant_partial_l_desc = s.dominant_partial_l.as_ref();
        let kv_c_g_desc = s.kv_c_g.as_ref();
        let k_pe_g_desc = s.k_pe_g.as_ref();
        let kv_up_g_desc = s.kv_up_g.as_ref();
        let fa3_fp8_q_desc = s.fa3_fp8_q.as_ref();
        let fa3_fp8_k_desc = s.fa3_fp8_k.as_ref();
        let fa3_fp8_k_pe_desc = s.fa3_fp8_k_pe.as_ref();
        let fa3_fp8_v_desc = s.fa3_fp8_v.as_ref();
        let fa3_fp8_spill_desc = s.fa3_fp8_spill.as_ref();

        struct MlaShard<C: GpuDTypeSupport> {
            qkv_down_proj: TensorView<C>,
            q_a_layernorm: TensorView<C>,
            kv_a_layernorm: TensorView<C>,
            q_b_proj: TensorView<C>,
            w_uk_t: TensorView<C>,
            w_uv: TensorView<C>,
            kv_up_proj: Option<TensorView<C>>,
            o_proj: TensorView<C>,
            arena: [TensorView<C>; 6],
            kv_c_g: Option<TensorView<C>>,
            k_pe_g: Option<TensorView<C>>,
            kv_up_g: Option<TensorView<C>>,
            fa3_fp8_q: Option<TensorView<u8>>,
            fa3_fp8_k: Option<TensorView<u8>>,
            fa3_fp8_k_pe: Option<TensorView<u8>>,
            fa3_fp8_v: Option<TensorView<u8>>,
            fa3_fp8_spill: Option<TensorView<f32>>,
            fp8_query: Option<TensorView<u8>>,
            partial_o: TensorView<f32>,
            partial_m: TensorView<f32>,
            partial_l: TensorView<f32>,
            dominant_partial_o: Option<TensorView<f32>>,
            dominant_partial_m: Option<TensorView<f32>>,
            dominant_partial_l: Option<TensorView<f32>>,
            dominant_events: Option<MlaDualStreamEvents>,
        }

        // Load every shard's weights concurrently, one thread per GPU.
        let shards = gpu.try_par_map(|shard, gpu| {
            let stream = gpu.main_stream();

            // Fused latent down-projection weight (full copy on every rank).
            let qkv_down = TensorView::load(stream, &qkv_down_proj, [qkv_down_rows, hidden])?;

            let q_a_ln = TensorView::load(stream, q_a_layernorm, [d.q_lora_rank])?;
            let kv_a_ln = TensorView::load(stream, kv_a_layernorm, [d.kv_lora_rank])?;

            // Head-sharded `q_b`: contiguous head-group row slice.
            let q_b_off = shard * heads_per_rank * head_dim * d.q_lora_rank;
            let q_b_len = heads_per_rank * head_dim * d.q_lora_rank;
            let q_b = TensorView::load(
                stream,
                &q_b_proj[q_b_off..q_b_off + q_b_len],
                [heads_per_rank * head_dim, d.q_lora_rank],
            )?;

            // Each head's source `kv_b` rows are `[W_UK (qk_nope) | W_UV
            // (v_head)]`, each `kv_lora` wide. Absorbed attention always needs
            // transposed W_UK plus W_UV. Native prefill additionally builds the
            // fused `[all heads W_UK | all heads W_UV]` GEMM weight and lets the
            // absorbed W_UV view alias its V rows. Decode-only construction skips
            // that fused prefill allocation and uploads only packed W_UV rows.
            let kv_b_off = shard * heads_per_rank * kv_b_head_dim * kv_lora;
            let kv_b = &kv_b_proj[kv_b_off..kv_b_off + heads_per_rank * kv_b_head_dim * kv_lora];
            let k_rows = heads_per_rank * qk_nope;
            let v_rows = heads_per_rank * v_head;
            let mut w_uk_t_data = vec![C::default(); heads_per_rank * kv_lora * qk_nope];
            let mut kv_up_data = s
                .cache_config
                .enable_native_prefill
                .then(|| vec![C::default(); (k_rows + v_rows) * kv_lora]);
            let mut w_uv_data = (!s.cache_config.enable_native_prefill)
                .then(|| vec![C::default(); v_rows * kv_lora]);
            for h in 0..heads_per_rank {
                let head_base = h * kv_b_head_dim * kv_lora;
                let k_src = &kv_b[head_base..head_base + qk_nope * kv_lora];
                if let Some(kv_up_data) = &mut kv_up_data {
                    let k_dst = h * qk_nope * kv_lora;
                    kv_up_data[k_dst..k_dst + k_src.len()].copy_from_slice(k_src);
                }
                for i in 0..qk_nope {
                    for o in 0..kv_lora {
                        w_uk_t_data[(h * kv_lora + o) * qk_nope + i] =
                            kv_b[head_base + i * kv_lora + o];
                    }
                }

                let v_src =
                    &kv_b[head_base + qk_nope * kv_lora..head_base + kv_b_head_dim * kv_lora];
                if let Some(kv_up_data) = &mut kv_up_data {
                    let v_dst = (k_rows + h * v_head) * kv_lora;
                    kv_up_data[v_dst..v_dst + v_src.len()].copy_from_slice(v_src);
                }
                if let Some(w_uv_data) = &mut w_uv_data {
                    let v_dst = h * v_head * kv_lora;
                    w_uv_data[v_dst..v_dst + v_src.len()].copy_from_slice(v_src);
                }
            }
            let w_uk_t =
                TensorView::load(stream, &w_uk_t_data, [heads_per_rank, kv_lora, qk_nope])?;
            let (kv_up_proj, w_uv) = if let Some(kv_up_data) = kv_up_data {
                let kv_up_proj = TensorView::load(stream, &kv_up_data, [k_rows + v_rows, kv_lora])?;
                let w_uv =
                    kv_up_proj
                        .slice(k_rows..)
                        .view::<C, _>([heads_per_rank, v_head, kv_lora]);
                (Some(kv_up_proj), w_uv)
            } else {
                let w_uv = TensorView::load(
                    stream,
                    &w_uv_data.expect("decode-only W_UV data must be built"),
                    [heads_per_rank, v_head, kv_lora],
                )?;
                (None, w_uv)
            };

            // `o_proj` is row-parallel: its input dim (`heads * v_head`) is
            // head-sharded. Gather this rank's head columns from each row.
            let mut o_data = vec![C::default(); hidden * o_cols];
            for row in 0..hidden {
                for h in 0..heads_per_rank {
                    let src = row * total_o_cols + (shard * heads_per_rank + h) * v_head;
                    let dst = row * o_cols + h * v_head;
                    o_data[dst..dst + v_head].copy_from_slice(&o_proj[src..src + v_head]);
                }
            }
            let o_proj_t = TensorView::load(stream, &o_data, [hidden, o_cols])?;

            let t = &gpu.tensors;
            let arena = [
                t.get_tensor(temp_hs_desc),
                t.get_tensor(qkv_latent_desc),
                t.get_tensor(queries_desc),
                t.get_tensor(query_eff_desc),
                t.get_tensor(o_latent_desc),
                t.get_tensor(o_head_desc),
            ];
            let partial_o = t.get_tensor::<f32>(partial_o_desc);
            let partial_m = t.get_tensor::<f32>(partial_m_desc);
            let partial_l = t.get_tensor::<f32>(partial_l_desc);
            let dominant_partial_o = dominant_partial_o_desc.map(|d| t.get_tensor::<f32>(d));
            let dominant_partial_m = dominant_partial_m_desc.map(|d| t.get_tensor::<f32>(d));
            let dominant_partial_l = dominant_partial_l_desc.map(|d| t.get_tensor::<f32>(d));
            let dominant_events = if dominant_partial_o.is_some() {
                Some(MlaDualStreamEvents {
                    start: gpu.new_event()?,
                    done: gpu.new_event()?,
                })
            } else {
                None
            };
            let kv_c_g = kv_c_g_desc.map(|d| t.get_tensor::<C>(d));
            let k_pe_g = k_pe_g_desc.map(|d| t.get_tensor::<C>(d));
            let kv_up_g = kv_up_g_desc.map(|d| t.get_tensor::<C>(d));
            let fa3_fp8_q = fa3_fp8_q_desc.map(|d| t.get_tensor::<u8>(d));
            let fa3_fp8_k = fa3_fp8_k_desc.map(|d| t.get_tensor::<u8>(d));
            let fa3_fp8_k_pe = fa3_fp8_k_pe_desc.map(|d| t.get_tensor::<u8>(d));
            let fa3_fp8_v = fa3_fp8_v_desc.map(|d| t.get_tensor::<u8>(d));
            let fa3_fp8_spill = fa3_fp8_spill_desc.map(|d| t.get_tensor::<f32>(d));
            let fp8_query = fp8_query_desc.map(|d| t.get_tensor::<u8>(d));

            stream.sync()?;

            Ok(MlaShard {
                qkv_down_proj: qkv_down,
                q_a_layernorm: q_a_ln,
                kv_a_layernorm: kv_a_ln,
                q_b_proj: q_b,
                w_uk_t,
                w_uv,
                kv_up_proj,
                o_proj: o_proj_t,
                arena,
                kv_c_g,
                k_pe_g,
                kv_up_g,
                fa3_fp8_q,
                fa3_fp8_k,
                fa3_fp8_k_pe,
                fa3_fp8_v,
                fa3_fp8_spill,
                fp8_query,
                partial_o,
                partial_m,
                partial_l,
                dominant_partial_o,
                dominant_partial_m,
                dominant_partial_l,
                dominant_events,
            })
        })?;

        let mut qkv_down_proj_t = Vec::with_capacity(tp);
        let mut q_a_layernorm_t = Vec::with_capacity(tp);
        let mut kv_a_layernorm_t = Vec::with_capacity(tp);
        let mut q_b_proj_t = Vec::with_capacity(tp);
        let mut w_uk_t_t = Vec::with_capacity(tp);
        let mut w_uv_t = Vec::with_capacity(tp);
        let mut o_proj_t = Vec::with_capacity(tp);
        let mut temp_hs = Vec::with_capacity(tp);
        let mut qkv_latent = Vec::with_capacity(tp);
        let mut queries = Vec::with_capacity(tp);
        let mut query_eff = Vec::with_capacity(tp);
        let mut o_latent = Vec::with_capacity(tp);
        let mut o_head = Vec::with_capacity(tp);
        let mut fp8_query = Vec::with_capacity(tp);
        let mut partial_o = Vec::with_capacity(tp);
        let mut partial_m = Vec::with_capacity(tp);
        let mut partial_l = Vec::with_capacity(tp);
        let mut dominant_partial_o = Vec::with_capacity(tp);
        let mut dominant_partial_m = Vec::with_capacity(tp);
        let mut dominant_partial_l = Vec::with_capacity(tp);
        let mut dominant_events = Vec::with_capacity(tp);
        let mut kv_up_proj = Vec::with_capacity(tp);
        let mut kv_c_g = Vec::with_capacity(tp);
        let mut k_pe_g = Vec::with_capacity(tp);
        let mut kv_up_g = Vec::with_capacity(tp);
        let mut fa3_fp8_q = Vec::with_capacity(tp);
        let mut fa3_fp8_k = Vec::with_capacity(tp);
        let mut fa3_fp8_k_pe = Vec::with_capacity(tp);
        let mut fa3_fp8_v = Vec::with_capacity(tp);
        let mut fa3_fp8_spill = Vec::with_capacity(tp);

        for shard in shards {
            qkv_down_proj_t.push(shard.qkv_down_proj);
            q_a_layernorm_t.push(shard.q_a_layernorm);
            kv_a_layernorm_t.push(shard.kv_a_layernorm);
            q_b_proj_t.push(shard.q_b_proj);
            w_uk_t_t.push(shard.w_uk_t);
            w_uv_t.push(shard.w_uv);
            o_proj_t.push(shard.o_proj);
            let [a0, a1, a2, a3, a4, a5] = shard.arena;
            temp_hs.push(a0);
            qkv_latent.push(a1);
            queries.push(a2);
            query_eff.push(a3);
            o_latent.push(a4);
            o_head.push(a5);
            if let Some(query) = shard.fp8_query {
                fp8_query.push(query);
            }
            partial_o.push(shard.partial_o);
            partial_m.push(shard.partial_m);
            partial_l.push(shard.partial_l);
            if let (Some(o), Some(m), Some(l), Some(events)) = (
                shard.dominant_partial_o,
                shard.dominant_partial_m,
                shard.dominant_partial_l,
                shard.dominant_events,
            ) {
                dominant_partial_o.push(o);
                dominant_partial_m.push(m);
                dominant_partial_l.push(l);
                dominant_events.push(events);
            }
            if let Some(kv_up) = shard.kv_up_proj {
                kv_up_proj.push(kv_up);
            }
            if let Some(kvc) = shard.kv_c_g {
                kv_c_g.push(kvc);
            }
            if let (Some(kpe), Some(kvup)) = (shard.k_pe_g, shard.kv_up_g) {
                k_pe_g.push(kpe);
                kv_up_g.push(kvup);
            }
            if let (Some(q), Some(k), Some(k_pe), Some(v), Some(spill)) = (
                shard.fa3_fp8_q,
                shard.fa3_fp8_k,
                shard.fa3_fp8_k_pe,
                shard.fa3_fp8_v,
                shard.fa3_fp8_spill,
            ) {
                fa3_fp8_q.push(q);
                fa3_fp8_k.push(k);
                fa3_fp8_k_pe.push(k_pe);
                fa3_fp8_v.push(v);
                fa3_fp8_spill.push(spill);
            }
        }

        let fp8_fa3 = match (
            s.prefill_fp8_query_rope,
            s.prefill_fp8_pack_kv,
            s.prefill_native_fp8_fa3,
        ) {
            (Some(query_rope), Some(pack_kv), Some(attn)) => Some(Fp8Fa3PrefillPath {
                query_rope,
                pack_kv,
                attn,
                q: fa3_fp8_q,
                k: fa3_fp8_k,
                k_pe: fa3_fp8_k_pe,
                v: fa3_fp8_v,
                spill: fa3_fp8_spill,
            }),
            _ => None,
        };
        let prefill = match s.prefill_native_exact_fa3 {
            Some(native_exact_fa3_attn) => Some(MlaPrefillPath {
                gather: s.prefill_gather.ok_or_else(|| {
                    InfireError::InvalidExecutionConfig(
                        "native MLA prefill requires a latent gather launcher".into(),
                    )
                })?,
                overlay_current: s.prefill_overlay_current,
                native_exact_fa3_attn,
                fp8_fa3,
                kv_up_proj,
                kv_c_g,
                k_pe_g,
                kv_up_g,
            }),
            None => None,
        };

        Ok(Box::new(KimiMlaAttentionPhase {
            tp_shards: s.tp_shards,
            dims: d,
            cache_layer: s.cache_config,

            qkv_down_proj: qkv_down_proj_t,
            q_a_layernorm: q_a_layernorm_t,
            kv_a_layernorm: kv_a_layernorm_t,
            q_b_proj: q_b_proj_t,
            w_uk_t: w_uk_t_t,
            w_uv: w_uv_t,
            o_proj: o_proj_t,

            norm_scatter: s.norm_scatter,
            rope: s.rope,
            query_rope: s.query_rope,
            attn_wgmma: s.attn_wgmma,
            fp8_prepare: s.fp8_prepare,
            attn_reduce: s.attn_reduce,
            attn_reduce_single: s.attn_reduce_single,
            split_rows_cap: s.split_rows_cap,
            prefill,

            temp_hs,
            qkv_latent,
            queries,
            query_eff,
            o_latent,
            o_head,
            fp8_query,
            partial_o,
            partial_m,
            partial_l,
            dominant_partial_o,
            dominant_partial_m,
            dominant_partial_l,
            dominant_events,
        }))
    }
}

impl<C: GpuDTypeSupport> KimiMlaAttentionPhase<C> {
    /// MLA prefill/decode for one tensor-parallel shard. All work runs on the
    /// rank's main stream, so program order serializes the
    /// matmul/RMSNorm/RoPE/absorb/scatter chain ahead of attention. Absorbed
    /// rows use the WGMMA2 decode kernel; prompt rows use the native-direct
    /// prefill path when its batch metadata is available.
    fn run_shard(
        &self,
        shard: usize,
        ctx: &CudaContext<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        let stream = ctx.main_stream();
        let kernels = &ctx.kernels;
        let tensors = &ctx.tensors;

        let n = batch.size;
        let d = self.dims;
        let heads = d.n_heads / self.tp_shards;
        let qk_head = d.qk_head_dim();
        let qk_nope = d.qk_nope_head_dim;
        let qk_rope = d.qk_rope_head_dim;
        let kv_lora = d.kv_lora_rank;
        let v_head = d.v_head_dim;
        let q_eff_head = kv_lora + qk_rope;
        let params = &tensors.params[batch.batch_slot];
        assert!(
            n <= self.temp_hs[shard].shape()[0],
            "Kimi batch has {n} rows but scratch capacity is {}",
            self.temp_hs[shard].shape()[0]
        );

        let temp_hs = self.temp_hs[shard].slice(..n);
        // One fused down-projection row [q_latent | kv_c | k_pe], sliced into
        // strided sub-views (row stride = combined width). RMSNorm, RoPE, the
        // q_b matmul and scatter all consume the row stride.
        let qkv_latent = self.qkv_latent[shard].slice(..n);
        let (q_latent, _kv_rest) = qkv_latent.split_at_col(d.q_lora_rank);
        let queries = self.queries[shard].slice(..n);
        let query_eff = self.query_eff[shard].slice(..n);
        let o_latent = self.o_latent[shard].slice(..n);
        let o_head = self.o_head[shard].slice(..n);

        // 1. Fused latent down-projection: one matmul writes the combined
        //    [q_latent | kv_c | k_pe] row (replicated on every rank).
        kernels.matmul(&qkv_latent, &temp_hs, &self.qkv_down_proj[shard], n, stream)?;

        // 2. Fused latent norm/scatter: RMSNorm the compressed q/kv latents in
        //    place, RoPE the shared k_pe, and scatter [kv_c | k_pe] into the
        //    paged key cache (all rows) -- one launch for the whole step.
        unsafe {
            self.norm_scatter.launch(
                kernels,
                stream,
                &qkv_latent,
                &self.q_a_layernorm[shard],
                &self.kv_a_layernorm[shard],
                &tensors.rope_frequencies,
                params,
                &tensors.cache.key_cache_raw,
                &tensors.alloc_map,
                self.cache_layer,
                n,
            )?;
        }

        // 3. Query up-projection: queries [n, heads*qk_head] = per head [q_nope | q_pe].
        kernels.matmul(&queries, &q_latent, &self.q_b_proj[shard], n, stream)?;

        // The non-absorbed prefill fast path (when built) handles the `Token`
        // (prompt) rows; the absorbed path still covers the decode (`Continue`)
        // rows `[0, max_attn)`. Together they span every row of the batch (with
        // harmless duplicate writes if a token row also lands in that prefix).
        // Without a generated grouped-prefill path, the absorbed path runs over
        // all `n` rows as before, including ungrouped Token submissions.
        let has_prefill = self.prefill.is_some();
        let fp8_prefill = self
            .prefill
            .as_ref()
            .is_some_and(|prefill| prefill.fp8_fa3.is_some());
        let bf16_prefill = self.prefill.as_ref().is_some_and(|prefill| {
            use_short_bf16_prefill(
                batch,
                self.attn_wgmma.fp8_cache(),
                prefill.fp8_fa3.is_some(),
                prefill.kv_c_g[shard].shape()[0],
            )
        }) || (bf16_fa3_requested() && C::DTYPE == bf16::DTYPE);
        let fast = use_direct_prefill(batch, has_prefill, fp8_prefill, bf16_prefill);
        // The fast path covers the prompt rows, so the absorbed path only needs
        // to run over the decode rows `[0, max_attn)`; without it, over all `n`.
        let absorbed_rows = absorbed_row_count(batch, has_prefill, fp8_prefill, bf16_prefill);

        let fp8 = self
            .prefill
            .as_ref()
            .and_then(|prefill| prefill.fp8_fa3.as_ref())
            .filter(|_| fast && use_fp8_fa3_prefill(batch, true));

        // 4./5. Apply RoPE and absorb W_UK into the decoded query prefix.
        // FP8 prompt queries are emitted in the engine's descending row order
        // directly from the RoPE producer, retaining BF16 rotary rounding.
        // BF16 direct/fallback paths continue to read rotated `queries`.
        if let Some(fp8) = fp8 {
            unsafe {
                fp8.query_rope.launch(
                    kernels,
                    stream,
                    &query_eff,
                    &queries,
                    &fp8.q[shard],
                    &tensors.rope_frequencies,
                    params,
                    n,
                    absorbed_rows,
                )?;
            }
        } else if absorbed_rows > 0 {
            unsafe {
                self.query_rope.launch(
                    kernels,
                    stream,
                    &query_eff,
                    heads * q_eff_head,
                    q_eff_head,
                    &queries,
                    heads * qk_head,
                    qk_head,
                    &tensors.rope_frequencies,
                    params,
                    n,
                )?;
            }
        } else {
            let q3 = queries.view::<C, _>([n, heads, qk_head]);
            let (_q_nope, q_pe) = q3.split_at_col(qk_nope);
            unsafe {
                self.rope
                    .launch(kernels, stream, &q_pe, &tensors.rope_frequencies, params, n)?;
            }
        }
        if absorbed_rows > 0 {
            kernels.matmul_batched(
                &query_eff,
                &queries,
                &self.w_uk_t[shard],
                absorbed_rows,
                heads,
                qk_head,
                kv_lora * qk_nope,
                q_eff_head,
                stream,
            )?;
        }

        // 7. WGMMA2 absorbed MQA attention over the latent cache -> o_latent
        //    [absorbed_rows, heads*kv_lora]. Fixed and adaptive profiles use
        //    the standard grid. Dominant profiles run a 128-split prefix
        //    concurrently with the fixed production suffix.
        if absorbed_rows > 0 {
            if let Some(prepare) = &self.fp8_prepare {
                let query_bf16 = query_eff
                    .slice(..absorbed_rows)
                    .view::<bf16, _>([absorbed_rows, heads * q_eff_head]);
                unsafe {
                    prepare.launch(
                        kernels,
                        stream,
                        &self.fp8_query[shard],
                        &query_bf16,
                        absorbed_rows,
                    )?;
                }
            }
            let dominant_prefix_rows = match batch.mla_split_profile {
                MlaSplitProfile::DominantPrefix(rows) => Some(usize::from(rows)),
                MlaSplitProfile::SingleRow => Some(1),
                MlaSplitProfile::Fixed | MlaSplitProfile::Adaptive => None,
            };
            let adaptive_budget = match (batch.mla_split_profile, absorbed_rows) {
                (MlaSplitProfile::Adaptive, 16 | 32) => Some(
                    u32::try_from(16 * absorbed_rows)
                        .expect("bs16/bs32 adaptive budget fits in u32"),
                ),
                _ => None,
            };
            let splits = if adaptive_budget.is_some() {
                mla_wgmma_max_splits()
            } else if absorbed_rows <= self.split_rows_cap {
                mla_decode_wgmma_splits(absorbed_rows)
            } else {
                1
            };
            #[cfg(test)]
            let splits = if batch.graph_decode_eligible() {
                crate::cuda::dispatch_bench::split_override().unwrap_or(splits)
            } else {
                splits
            };
            let fp8_query = self
                .attn_wgmma
                .fp8_cache()
                .then(|| self.fp8_query[shard].slice(..absorbed_rows));
            let canonical_continuations = self.attn_wgmma.fp8_cache()
                && batch.mla_split_profile == MlaSplitProfile::Fixed
                && batch.max_attn > 0
                && !batch.tp8_batched_continuations(self.tp_shards);
            #[cfg(test)]
            let canonical_continuations =
                canonical_continuations && crate::cuda::dispatch_bench::split_override().is_none();
            unsafe {
                if let Some(long_rows) = dominant_prefix_rows {
                    let short_rows = absorbed_rows - long_rows;
                    let long_splits = mla_wgmma_dominant_splits();
                    let query_long = query_eff.slice(..long_rows);
                    let out_long = o_latent.slice(..long_rows);
                    let params_long = params.slice(..long_rows);
                    let long_partial_o = &self.dominant_partial_o[shard];
                    let long_partial_m = &self.dominant_partial_m[shard];
                    let long_partial_l = &self.dominant_partial_l[shard];
                    let fp8_query_long = fp8_query.as_ref().map(|query| query.slice(..long_rows));

                    if short_rows > 0 {
                        // Fork only after the main stream has produced every
                        // query/parameter input consumed by the side stream.
                        let side = &ctx.work_streams[1];
                        let events = &self.dominant_events[shard];
                        stream.record_event(&events.start)?;
                        side.wait_event(&events.start)?;
                        let short_splits = mla_decode_wgmma_splits(short_rows);
                        let query_short = query_eff.slice(long_rows..absorbed_rows);
                        let out_short = o_latent.slice(long_rows..absorbed_rows);
                        let params_short = params.slice(long_rows..absorbed_rows);
                        let short_partial_o = &self.partial_o[shard];
                        let short_partial_m = &self.partial_m[shard];
                        let short_partial_l = &self.partial_l[shard];
                        let fp8_query_short = fp8_query
                            .as_ref()
                            .map(|query| query.slice(long_rows..absorbed_rows));

                        self.attn_wgmma.launch_selected(
                            kernels,
                            stream,
                            &out_long,
                            &query_long,
                            fp8_query_long.as_ref(),
                            &tensors.cache.key_cache_raw,
                            long_partial_o,
                            long_partial_m,
                            long_partial_l,
                            &params_long,
                            &tensors.alloc_map,
                            self.cache_layer,
                            long_rows,
                            long_splits,
                            0,
                        )?;
                        self.attn_wgmma.launch_selected(
                            kernels,
                            side,
                            &out_short,
                            &query_short,
                            fp8_query_short.as_ref(),
                            &tensors.cache.key_cache_raw,
                            short_partial_o,
                            short_partial_m,
                            short_partial_l,
                            &params_short,
                            &tensors.alloc_map,
                            self.cache_layer,
                            short_rows,
                            short_splits,
                            0,
                        )?;
                        self.attn_reduce.launch(
                            kernels,
                            stream,
                            &out_long,
                            long_partial_o,
                            long_partial_m,
                            long_partial_l,
                            long_rows,
                            long_splits,
                        )?;
                        if short_splits > 1 {
                            self.attn_reduce.launch(
                                kernels,
                                side,
                                &out_short,
                                short_partial_o,
                                short_partial_m,
                                short_partial_l,
                                short_rows,
                                short_splits,
                            )?;
                        }
                        side.record_event(&events.done)?;
                        stream.wait_event(&events.done)?;
                    } else {
                        self.attn_wgmma.launch_selected(
                            kernels,
                            stream,
                            &out_long,
                            &query_long,
                            fp8_query_long.as_ref(),
                            &tensors.cache.key_cache_raw,
                            long_partial_o,
                            long_partial_m,
                            long_partial_l,
                            &params_long,
                            &tensors.alloc_map,
                            self.cache_layer,
                            long_rows,
                            long_splits,
                            0,
                        )?;
                        let reduce = if batch.mla_split_profile == MlaSplitProfile::SingleRow {
                            &self.attn_reduce_single
                        } else {
                            &self.attn_reduce
                        };
                        reduce.launch(
                            kernels,
                            stream,
                            &out_long,
                            long_partial_o,
                            long_partial_m,
                            long_partial_l,
                            long_rows,
                            long_splits,
                        )?;
                    }
                } else if canonical_continuations {
                    launch_fp8_continuation_attention(
                        &self.attn_wgmma,
                        &self.attn_reduce,
                        kernels,
                        stream,
                        &o_latent,
                        &query_eff,
                        fp8_query.as_ref().expect("FP8 cache has prepared queries"),
                        &tensors.cache.key_cache_raw,
                        &self.partial_o[shard],
                        &self.partial_m[shard],
                        &self.partial_l[shard],
                        params,
                        &tensors.alloc_map,
                        self.cache_layer,
                        absorbed_rows,
                        batch.max_attn.min(absorbed_rows),
                        self.split_rows_cap,
                        splits,
                    )?;
                } else {
                    // The Q map is reshaped from the tensor's full extent,
                    // so slice mixed prefill+decode batches to their absorbed
                    // prefix before using the unchanged fixed/adaptive path.
                    let query_abs = query_eff.slice(..absorbed_rows);
                    let partial_o = &self.partial_o[shard];
                    let partial_m = &self.partial_m[shard];
                    let partial_l = &self.partial_l[shard];
                    self.attn_wgmma.launch_selected(
                        kernels,
                        stream,
                        &o_latent,
                        &query_abs,
                        fp8_query.as_ref(),
                        &tensors.cache.key_cache_raw,
                        partial_o,
                        partial_m,
                        partial_l,
                        params,
                        &tensors.alloc_map,
                        self.cache_layer,
                        absorbed_rows,
                        splits,
                        adaptive_budget.unwrap_or(0),
                    )?;
                    if splits > 1 {
                        self.attn_reduce.launch(
                            kernels,
                            stream,
                            &o_latent,
                            partial_o,
                            partial_m,
                            partial_l,
                            absorbed_rows,
                            splits,
                        )?;
                    }
                }
            }

            // 8. Up-project the latent attention output: o_head = W_UV @ o_latent.
            kernels.matmul_batched(
                &o_head,
                &o_latent,
                &self.w_uv[shard],
                absorbed_rows,
                heads,
                kv_lora,
                v_head * kv_lora,
                v_head,
                stream,
            )?;
        }

        // 9. Non-absorbed prefill fast path for the `Token` (prompt) rows:
        //    materialize per-head K/V for each slot's whole history straight out
        //    of the latent cache, then run the asymmetric WGMMA flash attention
        //    that writes `o_head` directly (bypassing the latent up-projections).
        if fast {
            let prefill = self.prefill.as_ref().ok_or_else(|| {
                InfireError::InvalidExecutionConfig(
                    "direct MLA prefill selected without a prefill path".into(),
                )
            })?;
            let total = batch.prefill_dense_total;
            let prefill_params =
                tensors.prefill_params[batch.batch_slot].slice(..batch.prefill_groups);
            if let Some(fp8) = fp8 {
                let query_rows = batch.size - batch.max_attn;
                debug_assert!(query_rows > 0);
                let num_pages = batch.prefill_max_cache_len.div_ceil(TOKENS_PER_PAGE);
                unsafe {
                    // FP8 FA3 requires one descending-contiguous slot. Its
                    // first instruction describes the full history; later
                    // instructions would only launch redundant gather CTAs.
                    prefill.gather.launch(
                        kernels,
                        stream,
                        &prefill.kv_c_g[shard],
                        &prefill.k_pe_g[shard],
                        &tensors.cache.key_cache_raw,
                        &prefill_params,
                        &tensors.alloc_map,
                        self.cache_layer,
                        1,
                        num_pages,
                    )?;
                    if let Some(overlay) = &prefill.overlay_current {
                        overlay.launch(
                            kernels,
                            stream,
                            &prefill.kv_c_g[shard],
                            &prefill.k_pe_g[shard],
                            &qkv_latent,
                            &prefill_params,
                            batch.prefill_groups,
                        )?;
                    }
                }
                let kv_c_g = prefill.kv_c_g[shard].slice(..total);
                let kv_up_g = prefill.kv_up_g[shard].slice(..total);
                kernels.matmul(&kv_up_g, &kv_c_g, &prefill.kv_up_proj[shard], total, stream)?;
                let (k_nope_g, v_g) = kv_up_g.split_at_col(heads * qk_nope);
                let k_pe_g = prefill.k_pe_g[shard].slice(..total);
                let q_fp8 = fp8.q[shard].slice(..query_rows);
                let k_fp8 = fp8.k[shard].slice(..total);
                let k_pe_fp8 = fp8.k_pe[shard].slice(..total);
                // Blocked V retains its full block-aligned origin. The
                // launchers zero the final tail and bound TMA to live history.
                let v_fp8 = &fp8.v[shard];
                let o_direct = o_head
                    .slice(absorbed_rows..n)
                    .view::<bf16, _>([query_rows, heads * v_head]);
                unsafe {
                    fp8.pack_kv.launch_at(
                        kernels, stream, &k_fp8, &k_pe_fp8, v_fp8, &k_nope_g, &k_pe_g, &v_g, total,
                        0,
                    )?;
                    fp8.attn.launch(
                        kernels,
                        stream,
                        &o_direct,
                        &q_fp8,
                        &k_fp8,
                        &k_pe_fp8,
                        v_fp8,
                        &fp8.spill[shard],
                        query_rows,
                        total,
                    )?;
                }
            } else {
                let num_pages = batch.prefill_max_cache_len.div_ceil(TOKENS_PER_PAGE);
                unsafe {
                    prefill.gather.launch(
                        kernels,
                        stream,
                        &prefill.kv_c_g[shard],
                        &prefill.k_pe_g[shard],
                        &tensors.cache.key_cache_raw,
                        &prefill_params,
                        &tensors.alloc_map,
                        self.cache_layer,
                        batch.prefill_groups,
                        num_pages,
                    )?;
                    if let Some(overlay) = &prefill.overlay_current {
                        overlay.launch(
                            kernels,
                            stream,
                            &prefill.kv_c_g[shard],
                            &prefill.k_pe_g[shard],
                            &qkv_latent,
                            &prefill_params,
                            batch.prefill_groups,
                        )?;
                    }
                }
                kernels.matmul(
                    &prefill.kv_up_g[shard],
                    &prefill.kv_c_g[shard],
                    &prefill.kv_up_proj[shard],
                    total,
                    stream,
                )?;
                let (k_nope_g, v_g) = prefill.kv_up_g[shard].split_at_col(heads * qk_nope);
                unsafe {
                    prefill.native_exact_fa3_attn.launch(
                        kernels,
                        stream,
                        &o_head,
                        &self.queries[shard],
                        &k_nope_g,
                        &prefill.k_pe_g[shard],
                        &v_g,
                        &prefill_params,
                        batch.prefill_groups,
                        total,
                    )?;
                }
            }
        }

        Ok(())
    }
}

impl<C: GpuDTypeSupport> Transform<C> for KimiMlaAttentionPhase<C> {
    fn forward(
        &mut self,
        ctx: &CudaContextSet<CudaComputeTensors<C>, CudaKernels>,
        batch: BatchInfo,
    ) -> Result<()> {
        // `o_proj` is row-parallel: rank 0 keeps the residual via `matmul_add`,
        // the others overwrite with their partial via `matmul`, then the
        // all-reduce sums them into the residual. See
        // `transforms::attention_output_project_reduce`. When the fused
        // allreduce+RMSNorm path is active the post-attention norm performs
        // the reduction, so this site only writes the parity-A partials.
        let peer_fused = super::peer_ar_rms::fused_peer_ar_for_batch(ctx, batch).is_some();
        super::attention_output_project_reduce(
            ctx,
            self.tp_shards,
            false,
            peer_fused,
            batch.size,
            self.attn_wgmma.fp8_cache() && !batch.tp8_large_decode_all_reduce(self.tp_shards),
            &self.o_proj,
            |rank, ctx| {
                self.run_shard(rank, ctx, batch)?;
                Ok(self.o_head[rank].slice(..batch.size))
            },
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use half::bf16;
    use infire_model_bundle::{Kimi2SpecificConfig, ModelType, MoeScoringFunction};

    fn kimi_mock_cfg() -> ModelConfig {
        let mut cfg = crate::test::llama_3_mock_cfg();
        cfg.model_type = ModelType::KimiK2;
        cfg.hidden_size = 7168;
        cfg.intermediate_size = 18432;
        cfg.max_position_embeddings = 262_144;
        cfg.num_attention_heads = 64;
        cfg.num_hidden_layers = 61;
        cfg.num_key_value_heads = 1;
        cfg.llama3_specific = None;
        cfg.rope_scaling = None;
        cfg.kimik2_specific = Some(Kimi2SpecificConfig {
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            n_routed_experts: 384,
            n_shared_experts: 1,
            moe_intermediate_size: 2048,
            num_experts_per_tok: 8,
            first_k_dense_replace: 1,
            scoring_func: MoeScoringFunction::Sigmoid,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
        });
        cfg
    }

    fn kimi_yarn_mock_cfg() -> ModelConfig {
        let mut cfg = kimi_mock_cfg();
        cfg.rope_theta = 50_000.0;
        cfg.rope_scaling = Some(infire_model_bundle::RopeScalingConfig::Yarn(
            infire_model_bundle::RopeScalingYarn {
                beta_fast: 32.0,
                beta_slow: 1.0,
                factor: 64.0,
                mscale: 1.0,
                mscale_all_dim: 1.0,
                original_max_position_embeddings: 4096,
            },
        ));
        cfg
    }

    #[test]
    fn kimi_yarn_all_dimension_softmax_multiplier() {
        let mut cfg = kimi_yarn_mock_cfg();
        // Independent DeepSeek/SGLang reference for the original Kimi config:
        // the RoPE amplitude ratio is 1, but the all-dimension score gain is
        // 2.004739701682487 and must not be cancelled by that ratio.
        let expected = 2.004_739_8;
        let observed = rope_concentration_factor(&cfg);
        assert!(
            (observed - expected).abs() < 1e-6,
            "expected={expected}, observed={observed}"
        );

        cfg.rope_scaling = None;
        assert_eq!(rope_concentration_factor(&cfg), 1.0);
        cfg = kimi_yarn_mock_cfg();
        if let Some(infire_model_bundle::RopeScalingConfig::Yarn(ref mut yarn)) = cfg.rope_scaling {
            yarn.factor = 1.0;
        }
        assert_eq!(rope_concentration_factor(&cfg), 1.0);

        cfg = kimi_yarn_mock_cfg();
        if let Some(infire_model_bundle::RopeScalingConfig::Yarn(ref mut yarn)) = cfg.rope_scaling {
            yarn.mscale_all_dim = 0.0;
        }
        assert_eq!(rope_concentration_factor(&cfg), 1.0);

        cfg = kimi_yarn_mock_cfg();
        if let Some(infire_model_bundle::RopeScalingConfig::Yarn(ref mut yarn)) = cfg.rope_scaling {
            yarn.mscale = 2.0;
        }
        assert!((rope_concentration_factor(&cfg) - expected).abs() < 1e-6);
    }

    #[test]
    fn kimi_yarn_attention_matches_reference_softmax_on_gpu() {
        use crate::cuda::kernels::{KernelCompiler, PromptParams};

        const KV_LORA: usize = 512;
        const QK: usize = KV_LORA + 64;
        const HISTORY: usize = 128;
        // This scale is independently evaluated from the pinned reference,
        // not copied from the production builder or concentration helper.
        const REFERENCE_SCALE: f64 = 0.144_679_625_802_689_25;
        let expected = (8.0 / (1.0 + (-8.0 * REFERENCE_SCALE).exp())) as f32;
        let cfg = kimi_yarn_mock_cfg();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();

        for tp in [8, 1] {
            let heads = cfg.num_attention_heads / tp;
            let cache_layer = CacheLayerConfig {
                cache_layer: 0,
                total_cache_layers: 1,
                page_cnt: HISTORY / TOKENS_PER_PAGE,
                enable_native_prefill: false,
            };
            let builder = KimiMlaAttentionPhaseBuilder::<bf16>::new(&cfg, 1, 0, tp, cache_layer);
            assert!(!builder.attn_wgmma.fp8_cache());
            let kernels = KernelCompiler::new([
                &builder.attn_wgmma as &dyn KernelLauncher,
                &builder.attn_reduce as &dyn KernelLauncher,
            ])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();

            // Half the keys/values are 0, half are 8 in latent column zero.
            // With q[0]=1 the correct output is 8*sigmoid(8*reference_scale).
            // The old cancelled gain instead produces about 5.12, not 6.09.
            let mut query = vec![bf16::ZERO; heads * QK];
            for head in 0..heads {
                query[head * QK] = bf16::from_f32(1.0);
            }
            let mut key = vec![bf16::ZERO; HISTORY * QK];
            let mut alloc_map =
                vec![u32::MAX; cfg.max_position_embeddings.div_ceil(TOKENS_PER_PAGE)];
            alloc_map[0] = 1;
            alloc_map[1] = 0;
            for pos in TOKENS_PER_PAGE..HISTORY {
                let page = alloc_map[pos / TOKENS_PER_PAGE] as usize;
                key[(page * TOKENS_PER_PAGE + pos % TOKENS_PER_PAGE) * QK] = bf16::from_f32(8.0);
            }
            let query = TensorView::load(stream, &query, [1, heads * QK]).unwrap();
            let key_len = key.len();
            let key = TensorView::load(stream, &key, [key_len]).unwrap();
            let key_raw = key.view::<u8, _>([key_len * std::mem::size_of::<bf16>()]);
            let alloc_map = TensorView::load(stream, &alloc_map, [alloc_map.len()]).unwrap();
            let params = TensorView::load(
                stream,
                &[PromptParams {
                    position: (HISTORY - 1) as u32,
                    cache_slot: 0,
                    ..Default::default()
                }],
                [1],
            )
            .unwrap();
            let output = TensorView::<bf16>::calloc(stream, [1, heads * KV_LORA]).unwrap();
            let partial_o = TensorView::<f32>::calloc(stream, [2 * heads * KV_LORA]).unwrap();
            let partial_m = TensorView::<f32>::calloc(stream, [2 * heads]).unwrap();
            let partial_l = TensorView::<f32>::calloc(stream, [2 * heads]).unwrap();
            stream.sync().unwrap();

            for splits in [1, 2] {
                unsafe {
                    builder
                        .attn_wgmma
                        .launch(
                            &kernels,
                            stream,
                            &output,
                            &query,
                            &key_raw,
                            &partial_o,
                            &partial_m,
                            &partial_l,
                            &params,
                            &alloc_map,
                            cache_layer,
                            1,
                            splits,
                        )
                        .unwrap();
                    if splits > 1 {
                        builder
                            .attn_reduce
                            .launch(
                                &kernels, stream, &output, &partial_o, &partial_m, &partial_l, 1,
                                splits,
                            )
                            .unwrap();
                    }
                }
                let got = output.to_page_locked_vec(stream).unwrap();
                stream.sync().unwrap();
                println!(
                    "Kimi YaRN TP={tp} heads={heads} splits={splits}: expected={expected} observed={}",
                    got[0].to_f32()
                );
                for head in 0..heads {
                    for col in 0..KV_LORA {
                        let want = if col == 0 { expected } else { 0.0 };
                        let observed = got[head * KV_LORA + col].to_f32();
                        assert!(
                            (observed - want).abs() < 0.04,
                            "TP={tp} splits={splits} head={head} col={col}: observed={observed}, expected={want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fp8_continuation_attention_preserves_split_bits_suffixes_and_guards() {
        use crate::cuda::kernels::{KernelCompiler, PromptParams};

        const QK: usize = 576;
        const LATENT: usize = 512;
        const MAX_ROWS: usize = 577;
        const MAX_POS: usize = 262_144;
        const PARTIAL_ROWS: usize = 64;
        const SPLITS: usize = 64;
        const BYTE_GUARD: usize = 128;
        const SHAPES: [(usize, usize); 22] = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (16, 0),
            (32, 0),
            (64, 0),
            (65, 0),
            (66, 0),
            (67, 0),
            (132, 0),
            (512, 0),
            (513, 0),
            (1, 512),
            (2, 512),
            (3, 512),
            (4, 512),
            (16, 512),
            (65, 512),
            (3, 7),
            (0, 512),
        ];
        fn fp8(seed: u32, row: usize, col: usize) -> u8 {
            let mut x = seed
                ^ (row as u32).wrapping_mul(0x9e37_79b9)
                ^ (col as u32).wrapping_mul(0x85eb_ca6b);
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846c_a68b);
            x ^= x >> 16;
            ((x >> 16) as u8 & 0x80) | (0x18 + ((x >> 8) as u8 & 0x1f))
        }
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.main_stream();
        let output_poison = bf16::from_bits(0x7fc1);
        let partial_poison = f32::from_bits(0x7fc1_0001);
        for heads in [8, 16] {
            let width = heads * LATENT;
            let query_width = heads * QK;
            let scale = 0.144_679_63;
            let attention = FlashAttentionMlaWgmma2KernelLauncher::<bf16>::new(
                LATENT, 64, heads, MAX_POS, scale,
            )
            .with_fp8_cache();
            let reduce = FlashAttentionMlaReduceKernelLauncher::<bf16>::new(LATENT, heads, scale);
            let kernels = KernelCompiler::new([
                &attention as &dyn KernelLauncher,
                &reduce as &dyn KernelLauncher,
            ])
            .compile()
            .unwrap()
            .load_onto_device(&ctx)
            .unwrap();
            for history in [513_usize, 8193] {
                let pages = history.div_ceil(TOKENS_PER_PAGE);
                let cache_layer = CacheLayerConfig {
                    cache_layer: 0,
                    total_cache_layers: 1,
                    page_cnt: pages,
                    enable_native_prefill: true,
                };
                for seed in [17, 991] {
                    let cache_bytes = pages * TOKENS_PER_PAGE * QK;
                    let mut cache_host = vec![0x7f_u8; BYTE_GUARD + cache_bytes + BYTE_GUARD];
                    cache_host[BYTE_GUARD..BYTE_GUARD + cache_bytes].fill(0);
                    let mut map_host = vec![u32::MAX; MAX_POS / TOKENS_PER_PAGE];
                    for (page, value) in map_host.iter_mut().take(pages).enumerate() {
                        *value = (pages - 1 - page) as u32;
                    }
                    for position in 0..history {
                        let page = map_host[position / TOKENS_PER_PAGE] as usize;
                        for col in 0..QK {
                            cache_host[BYTE_GUARD
                                + (page * TOKENS_PER_PAGE + position % TOKENS_PER_PAGE) * QK
                                + col] = fp8(seed ^ 0xc2b2_ae35, position, col);
                        }
                    }
                    let cache_storage =
                        TensorView::load(stream, &cache_host, [cache_host.len()]).unwrap();
                    let cache = cache_storage.slice(BYTE_GUARD..BYTE_GUARD + cache_bytes);
                    let map = TensorView::load(stream, &map_host, [map_host.len()]).unwrap();
                    let params = TensorView::load(
                        stream,
                        &vec![
                            PromptParams {
                                position: (history - 1) as u32,
                                cache_slot: 0,
                                ..Default::default()
                            };
                            MAX_ROWS
                        ],
                        [MAX_ROWS],
                    )
                    .unwrap();
                    let params_bytes =
                        params.view::<u8, _>([MAX_ROWS * std::mem::size_of::<PromptParams>()]);
                    let params_before = params_bytes.to_page_locked_vec(stream).unwrap();
                    let query_bf16 =
                        TensorView::<bf16>::calloc(stream, [MAX_ROWS, query_width]).unwrap();
                    let mut query_host = vec![0x7f_u8; (MAX_ROWS + 2) * query_width];
                    for row in 0..MAX_ROWS {
                        for col in 0..query_width {
                            query_host[(row + 1) * query_width + col] = fp8(seed, 0, col);
                        }
                    }
                    let query_storage =
                        TensorView::load(stream, &query_host, [MAX_ROWS + 2, query_width]).unwrap();
                    let query = query_storage.slice(1..MAX_ROWS + 1);
                    let output_host = vec![output_poison; (MAX_ROWS + 2) * width];
                    let output_storage =
                        TensorView::load(stream, &output_host, [MAX_ROWS + 2, width]).unwrap();
                    let output = output_storage.slice(1..MAX_ROWS + 1);
                    let old_storage =
                        TensorView::load(stream, &output_host, [MAX_ROWS + 2, width]).unwrap();
                    let old_output = old_storage.slice(1..MAX_ROWS + 1);
                    let partial_o = TensorView::load(
                        stream,
                        &vec![partial_poison; (PARTIAL_ROWS + 2) * SPLITS * width],
                        [PARTIAL_ROWS + 2, SPLITS * width],
                    )
                    .unwrap();
                    let partial_m = TensorView::load(
                        stream,
                        &vec![partial_poison; (PARTIAL_ROWS + 2) * SPLITS * heads],
                        [PARTIAL_ROWS + 2, SPLITS * heads],
                    )
                    .unwrap();
                    let partial_l = TensorView::load(
                        stream,
                        &vec![partial_poison; (PARTIAL_ROWS + 2) * SPLITS * heads],
                        [PARTIAL_ROWS + 2, SPLITS * heads],
                    )
                    .unwrap();
                    let po = partial_o.slice(1..PARTIAL_ROWS + 1);
                    let pm = partial_m.slice(1..PARTIAL_ROWS + 1);
                    let pl = partial_l.slice(1..PARTIAL_ROWS + 1);
                    for (rows, prefix, capacity, suffix_splits) in [
                        (1, 2, PARTIAL_ROWS, 1),
                        (MAX_ROWS + 1, 1, PARTIAL_ROWS, 1),
                        (1, 1, 0, 1),
                        (1, 0, PARTIAL_ROWS, 0),
                        (PARTIAL_ROWS + 1, 0, PARTIAL_ROWS, 2),
                    ] {
                        let result = unsafe {
                            launch_fp8_continuation_attention(
                                &attention,
                                &reduce,
                                &kernels,
                                stream,
                                &output,
                                &query_bf16,
                                &query,
                                &cache,
                                &po,
                                &pm,
                                &pl,
                                &params,
                                &map,
                                cache_layer,
                                rows,
                                prefix,
                                capacity,
                                suffix_splits,
                            )
                        };
                        assert!(matches!(
                            result,
                            Err(InfireError::InvalidExecutionConfig(_))
                        ));
                    }
                    // Invalid geometry must not enqueue partial prefix work.
                    let untouched = output_storage.to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    assert!(
                        untouched
                            .iter()
                            .all(|value| value.to_bits() == output_poison.to_bits())
                    );
                    // Independent reference: original native singleton64-split
                    // attention/reduce. Every continuation has those same finite
                    // query/cache operands; unrelated suffix queries differ.
                    unsafe {
                        attention
                            .launch_selected(
                                &kernels,
                                stream,
                                &old_output,
                                &query_bf16.slice(..1),
                                Some(&query.slice(..1)),
                                &cache,
                                &po,
                                &pm,
                                &pl,
                                &params.slice(..1),
                                &map,
                                cache_layer,
                                1,
                                SPLITS,
                                0,
                            )
                            .unwrap();
                        reduce
                            .launch(&kernels, stream, &old_output, &po, &pm, &pl, 1, SPLITS)
                            .unwrap();
                    }
                    let singleton = old_output.slice(..1).to_page_locked_vec(stream).unwrap();
                    stream.sync().unwrap();
                    let reference = singleton.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let mut saw_old_geometry_difference = false;
                    for _repeat in 0..2 {
                        for (continuations, prompt_rows) in SHAPES {
                            let rows = continuations + prompt_rows;
                            let old_splits = if rows <= PARTIAL_ROWS {
                                mla_decode_wgmma_splits(rows)
                            } else {
                                1
                            };
                            for row in 0..MAX_ROWS {
                                for col in 0..query_width {
                                    query_host[(row + 1) * query_width + col] =
                                        if row < continuations {
                                            fp8(seed, 0, col)
                                        } else {
                                            fp8(seed ^ 0x4cf5_ad43, row + 1, col)
                                        };
                                }
                            }
                            query_storage
                                .view::<u8, _>([query_host.len()])
                                .write(stream, &query_host)
                                .unwrap();
                            output_storage
                                .view::<bf16, _>([output_host.len()])
                                .write(stream, &output_host)
                                .unwrap();
                            old_storage
                                .view::<bf16, _>([output_host.len()])
                                .write(stream, &output_host)
                                .unwrap();
                            if rows > 0 {
                                unsafe {
                                    attention
                                        .launch_selected(
                                            &kernels,
                                            stream,
                                            &old_output,
                                            &query_bf16.slice(..rows),
                                            Some(&query.slice(..rows)),
                                            &cache,
                                            &po,
                                            &pm,
                                            &pl,
                                            &params.slice(..rows),
                                            &map,
                                            cache_layer,
                                            rows,
                                            old_splits,
                                            0,
                                        )
                                        .unwrap();
                                    if old_splits > 1 {
                                        reduce
                                            .launch(
                                                &kernels,
                                                stream,
                                                &old_output,
                                                &po,
                                                &pm,
                                                &pl,
                                                rows,
                                                old_splits,
                                            )
                                            .unwrap();
                                    }
                                }
                            }
                            unsafe {
                                launch_fp8_continuation_attention(
                                    &attention,
                                    &reduce,
                                    &kernels,
                                    stream,
                                    &output,
                                    &query_bf16,
                                    &query,
                                    &cache,
                                    &po,
                                    &pm,
                                    &pl,
                                    &params,
                                    &map,
                                    cache_layer,
                                    rows,
                                    continuations,
                                    PARTIAL_ROWS,
                                    old_splits,
                                )
                                .unwrap();
                            }
                            let got = output_storage.to_page_locked_vec(stream).unwrap();
                            let old = old_storage.to_page_locked_vec(stream).unwrap();
                            let queries_after = query_storage.to_page_locked_vec(stream).unwrap();
                            stream.sync().unwrap();
                            assert_eq!(query_host.as_slice(), queries_after.as_slice());
                            assert!(
                                got[..width]
                                    .iter()
                                    .all(|x| x.to_bits() == output_poison.to_bits())
                            );
                            assert!(
                                got[(rows + 1) * width..]
                                    .iter()
                                    .all(|x| x.to_bits() == output_poison.to_bits())
                            );
                            assert!(got[width..(rows + 1) * width].iter().all(|x| x.is_finite()));
                            for row in 0..continuations {
                                let observed = &got[(row + 1) * width..(row + 2) * width];
                                assert!(
                                    observed
                                        .iter()
                                        .zip(&reference)
                                        .all(|(x, bits)| x.to_bits() == *bits),
                                    "heads={heads} history={history} continuations={continuations} prompts={prompt_rows} row={row}"
                                );
                            }
                            for row in continuations..rows {
                                let range = (row + 1) * width..(row + 2) * width;
                                assert!(
                                    got[range.clone()]
                                        .iter()
                                        .zip(&old[range])
                                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                                    "prompt suffix bits changed: heads={heads} history={history} row={row}"
                                );
                            }
                            if continuations > 0 && old_splits == 1 {
                                saw_old_geometry_difference |= old[width..2 * width]
                                    .iter()
                                    .zip(&reference)
                                    .any(|(x, bits)| x.to_bits() != *bits);
                            }
                        }
                    }
                    assert!(
                        saw_old_geometry_difference,
                        "fixture must reproduce the original split-association difference"
                    );
                    let cache_after = cache_storage.to_page_locked_vec(stream).unwrap();
                    let map_after = map.to_page_locked_vec(stream).unwrap();
                    let params_after = params_bytes.to_page_locked_vec(stream).unwrap();
                    let bf16_after = query_bf16.to_page_locked_vec(stream).unwrap();
                    for partial in [&partial_o, &partial_m, &partial_l] {
                        let data = partial.to_page_locked_vec(stream).unwrap();
                        stream.sync().unwrap();
                        let cols = partial.shape()[1];
                        assert!(
                            data[..cols]
                                .iter()
                                .all(|x| x.to_bits() == partial_poison.to_bits())
                        );
                        assert!(
                            data[(PARTIAL_ROWS + 1) * cols..]
                                .iter()
                                .all(|x| x.to_bits() == partial_poison.to_bits())
                        );
                    }
                    stream.sync().unwrap();
                    assert_eq!(cache_host.as_slice(), cache_after.as_slice());
                    assert_eq!(map_host.as_slice(), map_after.as_slice());
                    assert_eq!(params_before.as_slice(), params_after.as_slice());
                    assert!(bf16_after.iter().all(|x| x.to_bits() == 0));
                    println!(
                        "fp8_continuation_geometry heads={heads} history={history} seed={seed} cases=44 continuation_bits_equal=true original_prompt_suffix_bits_equal=true input_bits_preserved=true output_and_partial_guards=true original_geometry_difference_reproduced=true"
                    );
                }
            }
        }
    }

    fn prefill_batch(max_attn: usize) -> BatchInfo {
        BatchInfo {
            size: 128,
            max_attn,
            prefill_groups: 2,
            prefill_max_cache_len: FP8_FA3_MIN_CONTEXT,
            prefill_dense_total: FP8_FA3_MIN_CONTEXT,
            prefill_single_slot_contiguous: true,
            ..Default::default()
        }
    }

    #[test]
    fn partial_storage_covers_wgmma_splits() {
        assert_eq!(partial_storage_rows(1), 1);
        assert_eq!(partial_storage_rows(2), 2);
        assert_eq!(partial_storage_rows(64), 64);
        assert_eq!(partial_storage_rows(4096), 64);
    }

    #[test]
    fn bf16_fa3_cache_configuration_rejects_fp8_cache() {
        assert!(bf16_fa3_cache_config_compatible(false, false));
        assert!(bf16_fa3_cache_config_compatible(false, true));
        assert!(bf16_fa3_cache_config_compatible(true, false));
        assert!(!bf16_fa3_cache_config_compatible(true, true));
    }

    #[test]
    fn prefill_attention_path_selection() {
        let prefill = prefill_batch(0);
        let mixed = prefill_batch(1);

        assert!(native_prefill_layout_compatible(prefill, true));
        assert!(native_prefill_layout_compatible(mixed, true));
        assert!(!native_prefill_layout_compatible(prefill, false));
        assert!(!native_prefill_layout_compatible(mixed, false));
        assert_eq!(
            absorbed_row_count(prefill, false, false, false),
            prefill.size
        );
        assert_eq!(absorbed_row_count(mixed, true, false, false), mixed.size);
        assert_eq!(absorbed_row_count(mixed, true, true, false), mixed.max_attn);
        assert_eq!(absorbed_row_count(mixed, true, false, true), mixed.max_attn);
        assert!(!use_direct_prefill(prefill, true, false, false));
        assert!(use_direct_prefill(prefill, true, true, false));
        assert!(use_direct_prefill(prefill, true, false, true));

        let mut decode_only = prefill_batch(4);
        decode_only.prefill_groups = 0;
        assert!(!native_prefill_layout_compatible(decode_only, true));

        assert!(use_fp8_fa3_prefill(prefill, true));
        assert!(!use_fp8_fa3_prefill(prefill, false));
        let mut short_context = prefill;
        short_context.prefill_max_cache_len = FP8_FA3_MIN_CONTEXT - 1;
        short_context.prefill_dense_total = FP8_FA3_MIN_CONTEXT - 1;
        assert!(!use_fp8_fa3_prefill(short_context, true));
        let mut two_slots = prefill;
        two_slots.prefill_dense_total = FP8_FA3_MIN_CONTEXT + 128;
        assert!(!use_fp8_fa3_prefill(two_slots, true));
        let mut invalid_layout = prefill;
        invalid_layout.prefill_single_slot_contiguous = false;
        assert!(!use_fp8_fa3_prefill(invalid_layout, true));
        assert!(!use_fp8_fa3_prefill(decode_only, true));
    }

    #[test]
    fn completed_short_fp8_prefill_uses_bf16_compute_without_losing_kv_safety() {
        let mut batch = prefill_batch(0);
        batch.prefill_groups = 1;
        batch.prefill_dense_total = FP8_FA3_MIN_CONTEXT - 1;
        batch.prefill_max_cache_len = batch.prefill_dense_total;
        batch.prefill_final = true;
        let scratch_rows = batch.prefill_dense_total;

        assert!(use_short_bf16_prefill(batch, true, true, scratch_rows));
        assert!(use_direct_prefill(batch, true, false, true));
        assert_eq!(absorbed_row_count(batch, true, false, true), 0);
        assert!(!use_short_bf16_prefill(batch, false, true, scratch_rows));
        assert!(!use_short_bf16_prefill(batch, true, false, scratch_rows));
        assert!(!use_short_bf16_prefill(batch, true, true, scratch_rows - 1));

        batch.prefill_final = false;
        assert!(!use_short_bf16_prefill(batch, true, true, scratch_rows));
        batch.prefill_final = true;
        batch.prefill_single_slot_contiguous = false;
        assert!(!use_short_bf16_prefill(batch, true, true, scratch_rows));
        batch.prefill_single_slot_contiguous = true;
        batch.prefill_dense_total = FP8_FA3_MIN_CONTEXT;
        batch.prefill_max_cache_len = batch.prefill_dense_total;
        assert!(!use_short_bf16_prefill(batch, true, true, scratch_rows + 1));
        assert!(use_fp8_fa3_prefill(batch, true));
    }

    #[test]
    fn native_prefill_flag_controls_page_scaled_scratch() {
        let cfg = kimi_mock_cfg();
        let required_elements = |page_cnt, enable_native_prefill| {
            let cache_config = CacheLayerConfig {
                cache_layer: 0,
                total_cache_layers: cfg.num_hidden_layers,
                page_cnt,
                enable_native_prefill,
            };
            KimiMlaAttentionPhaseBuilder::<bf16>::new(&cfg, 128, 0, 8, cache_config)
                .required_compute_tensors()
                .iter()
                .map(|descriptor| descriptor.shape.len())
                .sum::<usize>()
        };
        let short_pages = 32;
        let max_pages = cfg.max_position_embeddings / TOKENS_PER_PAGE;
        assert_eq!(
            required_elements(short_pages, false),
            required_elements(max_pages, false)
        );
        assert!(required_elements(max_pages, true) > required_elements(short_pages, true));
    }
}
