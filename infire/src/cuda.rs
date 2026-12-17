mod compute_tensors;
pub(crate) mod context;
#[cfg(test)]
mod dispatch_bench;
mod graph_handler;
pub(crate) mod kernels;
pub(crate) mod loader;
pub(crate) mod tensor;
pub(crate) mod transforms;
pub(crate) mod work_stream_set;

use std::collections::VecDeque;
use std::iter::repeat_with;
use std::marker::PhantomData;

use context::{CudaContext, CudaContextSet};
#[cfg(feature = "disagg-pd")]
use cuda_jit::DevicePtr;
use cuda_jit::{CapturedGraph, CudaPageLockedBox, Device, Event, NcclComm, Stream, zeroed_slice};
use half::bf16;
use infire_model_bundle::{DType, ModelBundle, ModelConfig, ModelType};
use itertools::Itertools;

#[cfg(feature = "disagg-pd")]
use crate::KVCacheArena;
use crate::arch::*;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::graph_handler::GraphHandler;
use crate::cuda::kernels::{CudaKernels, PrefillInstruction, PromptParams};
use crate::cuda::loader::{CacheLayerConfig, CudaLoader, LayerLoader};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::merge_params::MergeParamsPhaseBuilder;
use crate::cuda::transforms::output::OutputPhaseBuilder;
use crate::cuda::transforms::sample::SamplePhaseBuilder;
use crate::cuda::transforms::{Transform, TransformLoaderInfo};
use crate::{
    BatchInstruction, ContinuationState, InfireError, KVCachePage, KVCacheSlot, KVPageManager,
    ModelExecutor, Result, TOKENS_PER_PAGE,
};
pub use transforms::kimi_mla_attention::FP8_FA3_MIN_CONTEXT;

pub(crate) fn cpu_output_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INFIRE_CPU_OUTPUT")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "on" | "true" | "yes"))
    })
}

pub fn validate_kimi_h200_profile(
    device_count: usize,
    require_peer_collectives: bool,
) -> Result<()> {
    if Device::count()? < device_count {
        return Err(InfireError::InvalidExecutionConfig(format!(
            "Kimi H200 profile requires {device_count} visible GPUs"
        )));
    }
    for ordinal in 0..device_count {
        let device = Device::get(ordinal)?;
        let attributes = device.attributes();
        if !attributes.name.contains("H200") || attributes.compute_capability != 9.0 {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "GPU {ordinal} must be an H200 (SM90); found {} (SM{:.1})",
                attributes.name, attributes.compute_capability
            )));
        }
    }
    if require_peer_collectives && !crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled() {
        return Err(InfireError::InvalidExecutionConfig(
            "Kimi decode mode requires peer collectives".to_string(),
        ));
    }
    Ok(())
}

pub struct CudaPipeStage<D: GpuDTypeSupport> {
    // Cache of cuda graphs. MUST be declared before `context` so Rust drops the
    // captured/executable graphs (which may contain NCCL kernel nodes) BEFORE
    // the NCCL communicators in `context`; destroying a graph after its comms
    // are gone hangs in `cuGraphDestroy`.
    captured_graphs: GraphHandler,
    context: CudaContextSet<CudaComputeTensors<D>, CudaKernels>,
    // Transformations for this stage, typically multiple layers are loaded for each stage
    steps: Vec<Box<dyn Transform<D>>>,
    // Whether this stage needs a hidden_state broadcast at entry (PP>1, non-first stage)
    needs_entry_broadcast: bool,
    // Reusable cross-rank sync events for the single multi-device graph (TP>1).
    // `xrank_events[i]` lives on non-root rank i+1's device (rank signals root);
    // `root_event` lives on the root device (root signals ranks). Lazily created
    // once, reused for both capture fork/join and replay fork/join.
    xrank_events: Vec<cuda_jit::Event>,
    root_event: Option<cuda_jit::Event>,
    // Max decode batch size eligible for CUDA graph capture (`None` disables it).
    // Resolved once from `graph_capture_max_size(max_batch_size)`.
    capture_max_size: Option<usize>,
}

struct PerRankGraphLaunch<D: GpuDTypeSupport> {
    context: *const crate::cuda::context::CudaContext<CudaComputeTensors<D>, CudaKernels>,
    stream: *const cuda_jit::Stream,
    graph: *const cuda_jit::ExecutableGraph,
}

// Each job is moved into one scoped thread and owns exclusive access to its
// rank's context, stream, and graph for the duration of that launch.
unsafe impl<D: GpuDTypeSupport> Send for PerRankGraphLaunch<D> {}

impl<D: GpuDTypeSupport> PerRankGraphLaunch<D> {
    unsafe fn run(self) -> Result<()> {
        let context = unsafe { &*self.context };
        context.set_current()?;
        Ok(unsafe { &*self.graph }.launch(unsafe { &*self.stream })?)
    }
}

struct CaptureGuard<'a, D: GpuDTypeSupport> {
    contexts: &'a CudaContextSet<CudaComputeTensors<D>, CudaKernels>,
    active: Vec<bool>,
}

impl<'a, D: GpuDTypeSupport> CaptureGuard<'a, D> {
    fn new(contexts: &'a CudaContextSet<CudaComputeTensors<D>, CudaKernels>) -> Self {
        Self {
            active: vec![false; contexts.len()],
            contexts,
        }
    }

    fn begin(&mut self, rank: usize) -> Result<()> {
        self.contexts[rank].set_current()?;
        self.contexts[rank].main_stream().begin_capture()?;
        self.active[rank] = true;
        Ok(())
    }

    fn end_all(mut self) -> Result<Vec<CapturedGraph>> {
        let mut graphs = Vec::with_capacity(self.active.iter().filter(|&&active| active).count());
        let mut first_error = None;
        for (rank, active) in self.active.iter_mut().enumerate() {
            if !*active {
                continue;
            }
            if let Err(error) = self.contexts[rank].set_current() {
                if first_error.is_none() {
                    first_error = Some(error.into());
                }
                continue;
            }
            let result: Result<CapturedGraph> = self.contexts[rank]
                .main_stream()
                .end_capture()
                .map_err(Into::into);
            *active = false;
            match result {
                Ok(graph) => graphs.push(graph),
                Err(error) if first_error.is_none() => first_error = Some(error),
                Err(_) => {}
            }
        }
        if let Some(error) = first_error {
            Err(error)
        } else {
            Ok(graphs)
        }
    }
}

impl<D: GpuDTypeSupport> Drop for CaptureGuard<'_, D> {
    fn drop(&mut self) {
        for (rank, active) in self.active.iter_mut().enumerate() {
            if *active {
                let _ = self.contexts[rank].set_current();
                let _ = self.contexts[rank].main_stream().end_capture();
                *active = false;
            }
        }
    }
}

impl<D: GpuDTypeSupport> CudaPipeStage<D> {
    fn forward(&mut self, batch: BatchInfo) -> Result<()> {
        let ctx = &self.context;
        ctx[0].set_current()?;

        // Only non-empty, all-Continue submissions may use decode graphs.
        // Token sampling, grouped prefill, and mixed submissions can share a
        // true decode batch's coarse shape fields but have different launch
        // behavior. Use this exact eligibility decision for both lookup and
        // capture below.
        let capture_eligible = self.captured_graphs.enabled()
            && self
                .capture_max_size
                .is_some_and(|max| batch.capture_eligible(max));
        if capture_eligible && let Some(graphs) = self.captured_graphs.get_executable(batch)? {
            if graphs.len() > 1 {
                // Per-rank decode graphs (peer-collective mode: no NCCL ties
                // the ranks, so each rank's chain is its own graph and its
                // engine walks it independently -- the single mega-graph
                // replays capture-order rank-major, which staggers each rank
                // by the engine's per-node launch latency). Stream order
                // supplies the before/after ordering with surrounding work.
                //
                // The launches are spread across host threads: cuGraphLaunch
                // on this host costs ~0.5-2ms per 1.6k-node graph of driver
                // work, which would serialize to ~15 ms/step from one thread
                // (sglang gets this parallelism from one process per rank).
                let jobs = ctx
                    .iter()
                    .zip(graphs)
                    .map(|(context, graph)| PerRankGraphLaunch {
                        context: context as *const _,
                        stream: context.main_stream() as *const _,
                        graph: graph as *const _,
                    });
                std::thread::scope(|scope| -> Result<()> {
                    let handles = jobs
                        .map(|job| scope.spawn(move || unsafe { job.run() }))
                        .collect::<Vec<_>>();
                    for handle in handles {
                        handle.join().map_err(|_| {
                            crate::InfireError::Fa3DirectError(
                                "per-rank graph launch panicked".into(),
                            )
                        })??;
                    }
                    Ok(())
                })?;
                ctx[0].set_current()?;
            } else {
                let graph = &graphs[0];
                // A single multi-device graph or bs1 parent of per-rank child
                // graphs: one launch on the root stream drives every rank's
                // captured nodes.
                // For TP>1 the graph runs only on the root stream, so bracket
                // the launch with the same fork/join used at capture time: the
                // root waits for every rank's prior main-stream work before
                // launching (inputs ready), and every rank waits for graph
                // completion afterwards (outputs ready), preserving the
                // cross-rank ordering the eager path gets for free.
                if let Some(root_event) = &self.root_event {
                    for (c, ev) in ctx.iter().skip(1).zip(self.xrank_events.iter()) {
                        c.set_current()?;
                        c.main_stream().record_event(ev)?;
                    }
                    ctx[0].set_current()?;
                    for ev in &self.xrank_events {
                        ctx[0].main_stream().wait_event(ev)?;
                    }

                    graph.launch(ctx[0].main_stream())?;

                    ctx[0].main_stream().record_event(root_event)?;
                    for c in ctx.iter().skip(1) {
                        c.set_current()?;
                        c.main_stream().wait_event(root_event)?;
                    }
                    ctx[0].set_current()?;
                } else {
                    graph.launch(ctx[0].main_stream())?;
                }
            }
            return Ok(());
        }

        if capture_eligible && self.captured_graphs.needs_eviction(batch) {
            // A graph launch is asynchronous. Synchronize every rank/stream in
            // this stage before GraphHandler drops the LRU CUgraphExec, so an
            // eviction can never destroy an executable still in flight.
            for context in ctx {
                context.sync()?;
            }
            self.captured_graphs.evict_lru_after_sync();
            ctx[0].set_current()?;
        }

        // CUDA graph capture for the decode path (on by default; see
        // `graph_capture_max_size`). A single-process multi-GPU capture must
        // record ONE graph spanning all ranks: separate per-rank captures fail
        // with CUDA_ERROR_STREAM_CAPTURE_MERGE once an NCCL collective ties the
        // ranks together. So we begin one capture on the root (rank 0) stream,
        // fork every other rank into it via an event, record the whole forward
        // (compute + all-ranks NCCL groups), join the ranks back to the root,
        // and end the single capture.
        //
        // With the peer collectives (allreduce + token broadcast) the decode
        // path has NO NCCL left, so pure-decode batches can instead capture one
        // graph PER RANK: each rank's engine then walks its own chain
        // independently, removing the mega-graph's capture-order rank-major
        // replay stagger (one engine, ~1.8us/node, rank r's nodes ~175 nodes
        // behind rank r-1's on every layer).
        let per_rank_capture =
            capture_eligible && ctx.len() > 1 && ctx.peer_collectives() && batch.size <= 256;

        // Lazily create the reusable cross-rank sync events on first capture
        // (cold path). `root_event` on the root device; one `xrank_events` entry
        // per non-root rank on that rank's device.
        let needs_rank_events =
            capture_eligible && ctx.len() > 1 && (!per_rank_capture || batch.size == 1);
        if needs_rank_events && self.root_event.is_none() {
            ctx[0].set_current()?;
            self.root_event = Some(ctx[0].new_event()?);
            for c in ctx.iter().skip(1) {
                c.set_current()?;
                self.xrank_events.push(c.new_event()?);
            }
        }

        let mut capture_guard = capture_eligible.then(|| CaptureGuard::new(ctx));
        if per_rank_capture {
            let guard = capture_guard.as_mut().unwrap();
            for rank in 0..ctx.len() {
                guard.begin(rank)?;
            }
            ctx[0].set_current()?;
        } else if let Some(guard) = capture_guard.as_mut() {
            guard.begin(0)?;

            // Fork: each non-root rank waits on a root event, joining the single
            // capture so its work is recorded into the same graph.
            if let Some(root_event) = &self.root_event {
                ctx[0].main_stream().record_event(root_event)?;
                for c in ctx.iter().skip(1) {
                    c.set_current()?;
                    c.main_stream().wait_event(root_event)?;
                }
                ctx[0].set_current()?;
            }
        }

        if self.needs_entry_broadcast
            && batch.size > 0
            && let CudaContextSet::Parallel {
                contexts,
                ncclcomms,
                ..
            } = ctx
        {
            NcclComm::group_start()?;

            for (ctx, comm) in contexts.iter().zip(ncclcomms.iter()) {
                ctx.set_current()?;
                let hidden_state = ctx.tensors.hidden_state.slice(..batch.size);
                comm.broadcast(&hidden_state, 0, ctx.main_stream())?;
            }

            NcclComm::group_end()?;
        }

        for step in self.steps.iter_mut() {
            step.forward(ctx, batch)?;
        }

        if per_rank_capture {
            let graphs = capture_guard.take().unwrap().end_all()?;
            ctx[0].set_current()?;
            let graphs = if batch.size == 1 {
                vec![CapturedGraph::parallel_children(&graphs)?]
            } else {
                graphs
            };
            self.captured_graphs.insert(batch, graphs);
            drop(capture_guard);
            // Replay immediately: the capture pass only recorded work, it did
            // not execute it, so the actual results come from the launch.
            return self.forward(batch);
        }

        if capture_eligible {
            // Join: every non-root rank records an event that the root waits on,
            // rejoining all ranks into the single root capture before it ends.
            if self.root_event.is_some() {
                for (c, ev) in ctx.iter().skip(1).zip(self.xrank_events.iter()) {
                    c.set_current()?;
                    c.main_stream().record_event(ev)?;
                }
                ctx[0].set_current()?;
                for ev in &self.xrank_events {
                    ctx[0].main_stream().wait_event(ev)?;
                }
            }

            let mut graphs = capture_guard.take().unwrap().end_all()?;
            ctx[0].set_current()?;
            self.captured_graphs
                .insert(batch, vec![graphs.pop().unwrap()]);
            drop(capture_guard);
            // Replay immediately: the capture pass only recorded work, it did not
            // execute it, so the actual results come from launching the graph.
            return self.forward(batch);
        }

        Ok(())
    }
}

pub struct CudaPipeline<C: GpuDTypeSupport> {
    stages: Vec<CudaPipeStage<C>>,
    output_stage: Vec<Box<dyn Transform<C>>>,
    output_stage_idx: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CudaQueueState {
    /// One pending pipeline slot per stage. A normal public forward advances and
    /// retires the oldest slot while launching its replacement.
    #[default]
    PipelineFull,
    /// PP1 only: `retire_pending_result` removed the sole pending slot. The next
    /// public forward must refill the queue without collecting another result.
    Pp1PreRetired,
}

impl CudaQueueState {
    fn assert_pending_len(self, pipeline_depth: usize, pending_len: usize) {
        assert!(pipeline_depth > 0, "CUDA pipeline depth must be positive");
        match self {
            Self::PipelineFull => assert_eq!(pending_len, pipeline_depth),
            Self::Pp1PreRetired => {
                assert_eq!(pipeline_depth, 1, "pre-retirement is PP1-only");
                assert_eq!(pending_len, 0, "pre-retired PP1 queue must be empty");
            }
        }
    }
}

struct SampleSlotUpload {
    complete: Event,
    pending: bool,
}

/// Host ownership for one circular sampled-slot table. `values[..count]` is
/// both the stable logical map used by CPU bookkeeping and the page-locked
/// source for every context's asynchronous HtoD copy.
struct SampleSlotMap {
    values: CudaPageLockedBox<[u32]>,
    count: usize,
    ranks_per_stage: usize,
    /// One completion event for every pipeline-stage/tensor-rank context.
    uploads: Box<[SampleSlotUpload]>,
}

impl SampleSlotMap {
    fn new(max_batch_size: usize, upload_events: Vec<Box<[Event]>>) -> Self {
        let ranks_per_stage = upload_events.first().map_or(0, |events| events.len());
        assert!(
            upload_events
                .iter()
                .all(|events| events.len() == ranks_per_stage),
            "all pipeline stages must have the same tensor rank count"
        );
        let uploads = upload_events
            .into_iter()
            .flatten()
            .map(|complete| SampleSlotUpload {
                complete,
                pending: false,
            })
            .collect();
        Self {
            values: zeroed_slice(max_batch_size),
            count: 0,
            ranks_per_stage,
            uploads,
        }
    }

    fn synchronize_uploads(&mut self) -> Result<()> {
        for upload in &mut self.uploads {
            if upload.pending {
                upload.complete.sync()?;
                upload.pending = false;
            }
        }
        Ok(())
    }

    fn replace(&mut self, values: impl IntoIterator<Item = u32>) -> Result<()> {
        // Waiting on these copy-completion events protects the host allocation
        // without draining unrelated work queued after the HtoD on a main
        // stream (notably the retiring scatter that still reads the device map).
        self.synchronize_uploads()?;
        self.count = 0;
        for value in values {
            assert!(
                self.count < self.values.len(),
                "sample-slot map exceeds max batch size"
            );
            self.values[self.count] = value;
            self.count += 1;
        }
        Ok(())
    }

    fn logical_map(&self) -> &[u32] {
        &self.values[..self.count]
    }

    fn upload(
        &mut self,
        stage: usize,
        rank: usize,
        device_map: &TensorView<u32>,
        stream: &Stream,
    ) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }

        let upload = &mut self.uploads[stage * self.ranks_per_stage + rank];
        debug_assert!(!upload.pending);
        device_map
            .slice(..self.count)
            .write(stream, &self.values[..self.count])?;
        // This event must remain immediately adjacent to its HtoD: host-slot
        // reuse waits on exactly this ownership boundary, not the whole stream.
        stream.record_event(&upload.complete)?;
        upload.pending = true;
        Ok(())
    }
}

#[cfg(feature = "disagg-pd")]
struct CachePageImport {
    values: CudaPageLockedBox<[u32]>,
    complete: Box<[Event]>,
    pending: bool,
}

#[cfg(feature = "disagg-pd")]
impl CachePageImport {
    fn wait_for_reuse(&mut self) -> Result<()> {
        if self.pending {
            for event in &self.complete {
                event.sync()?;
            }
            self.pending = false;
        }
        Ok(())
    }
}

struct CudaExecutor<A, C: GpuDTypeSupport> {
    // Host side storage for pipeline params, from which they are asynchronously copied to the device
    params: CudaPageLockedBox<[PromptParams]>,
    // Host side storage for prefill params
    prefill_params: CudaPageLockedBox<[PrefillInstruction]>,
    // Host side storage for output tokens, to which they are asynchronously copied from the device
    tokens: CudaPageLockedBox<[u32]>,
    /// Preallocated submission side channel for complete PP>1 Continue lineage.
    continuation_states: Vec<ContinuationState>,
    continuation_states_pending: bool,
    continuation_states_active: bool,
    sample_slots: Vec<SampleSlotMap>,
    /// Pinned page-map uploads stay owned by their cache slot until every rank has copied them.
    #[cfg(feature = "disagg-pd")]
    cache_imports: Vec<Option<CachePageImport>>,
    penalty_token_histories: Vec<Vec<Option<Vec<u32>>>>,

    pipeline: CudaPipeline<C>,

    batch_queue: VecDeque<BatchInfo>,
    queue_state: CudaQueueState,

    cache_manager: KVPageManager,

    cfg: ModelConfig,

    next_slot: usize,

    /// Slot of the most recently submitted non-empty batch. This is the PP1
    /// device-table chaining source; explicit PP2+ rows do not read it.
    last_real_slot: usize,
    /// Real (non-empty) batches currently queued in the pipeline.
    real_in_flight: usize,
    /// Completed public results awaiting publication in FIFO retirement order.
    /// Initial pipeline placeholders never consume a public retirement slot.
    completed_public_results: VecDeque<Vec<u32>>,
    result_buffers: Vec<Vec<u32>>,
    initial_public_returns: usize,
    force_native_prefill: bool,

    _a: PhantomData<(A, C)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MlaSplitProfile {
    #[default]
    Fixed,
    DominantPrefix(u8),
    Adaptive,
    SingleRow,
}

#[derive(Clone, Copy, Default)]
pub struct BatchInfo {
    /// Total elements in the batch
    pub size: usize,
    /// True only when the submitted instruction slice is non-empty and every
    /// row is `BatchInstruction::Continue`. Identifies complete decode cohorts
    /// for dispatch and CUDA graph admission.
    pub(crate) all_continue: bool,
    /// Total elements to sample
    pub max_sample: usize,
    pub sample_count: usize,
    /// Output-only view selection. Sparse sampled rows are gathered into
    /// dedicated dense scratch, while identity-dense batches retain the
    /// persistent hidden/params/token fast path.
    pub compact_sampled_rows: bool,
    /// Output-only producer extent, before restricting to sampled rows. The
    /// model body's residual parity/reduction mode depends on this extent, not
    /// on the much smaller LM-head batch. Zero on unmodified model-body views.
    pub(crate) output_source_rows: usize,
    /// The output norm has already resolved the full producer residual before
    /// gathering sampled rows. Both dense and compact parity A contain normed
    /// values, so the LM-head stage must not reduce or normalize them again.
    pub(crate) output_pre_normalized: bool,
    /// Max slot that is not prefill
    pub max_attn: usize,
    /// Number of prefill groups
    pub prefill_groups: usize,
    /// Max attended history length over all prefill groups (`max(position +
    /// len)`); bounds the per-slot page range the Kimi MLA prefill path
    /// materializes. Zero when there are no prefill groups.
    pub prefill_max_cache_len: usize,
    /// Total dense rows the Kimi MLA prefill GEMM materializes: sum of each
    /// distinct prefill slot's attended history (`position + len`). This is the
    /// `M` dimension of the gather/up-projection GEMMs. Zero without prefill.
    pub prefill_dense_total: usize,
    pub prefill_single_slot_contiguous: bool,
    /// The sole prompt slot has submitted its last token.
    pub prefill_final: bool,
    /// The slot this batch will occupy in a pipeline
    pub batch_slot: usize,
    /// True for a public `ModelExecutor::do_forward` submission, including an
    /// empty public batch. Initial placeholders never consume a retirement slot.
    public_submission: bool,
    /// Legacy PP1 merge switch. Server-supported PP>1 rows carry complete
    /// explicit host state and never use the batch-global token relay.
    pub relay_tokens: bool,
    /// PP1 params-table predecessor. It remains in the graph topology even
    /// though explicitly marked PP2+ rows do not read it.
    pub prev_slot: usize,
    /// Kimi MLA WGMMA2 scheduling selected from pure-decode context lengths.
    pub(crate) mla_split_profile: MlaSplitProfile,
}

fn fp8_fa3_prompt_layout(insns: &[BatchInstruction], max_attn: usize) -> (bool, bool) {
    if max_attn > insns.len()
        || insns[..max_attn]
            .iter()
            .any(|insn| matches!(insn, BatchInstruction::Token { .. }))
    {
        return (false, false);
    }
    let mut slot = None;
    let mut previous_position = None;
    let mut token_count = 0;
    let mut ordered = true;
    let mut final_token = false;
    for insn in insns {
        if let BatchInstruction::Token {
            position,
            cache_slot,
            prefill,
            ..
        } = insn
        {
            ordered &= slot.is_none_or(|slot| slot == *cache_slot);
            ordered &= previous_position.is_none_or(|previous| previous == *position as usize + 1);
            slot = Some(*cache_slot);
            previous_position = Some(*position as usize);
            token_count += 1;
            final_token |= !prefill;
        }
    }
    let contiguous = ordered && token_count > 0 && token_count == insns.len() - max_attn;
    (contiguous, contiguous && final_token)
}

#[cfg(test)]
mod fp8_fa3_prompt_layout_test {
    use super::fp8_fa3_prompt_layout;
    use crate::BatchInstruction;

    fn token(position: u32, cache_slot: u16, prefill: bool) -> BatchInstruction {
        BatchInstruction::Token {
            token: 0,
            position,
            prefill,
            temperature: 0.0,
            top_k: 0,
            top_p: 0.0,
            rand: 0.0,
            cache_slot,
            cache_page: None,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            penalty_tokens: None,
        }
    }

    #[test]
    fn requires_single_slot_descending_contiguous_token_suffix() {
        let complete = [token(3, 7, false), token(2, 7, true), token(1, 7, true)];
        assert_eq!(fp8_fa3_prompt_layout(&complete, 0), (true, true));
        assert_eq!(
            fp8_fa3_prompt_layout(&[token(3, 7, true), token(2, 7, true)], 0),
            (true, false)
        );
        assert_eq!(
            fp8_fa3_prompt_layout(
                &[token(3, 7, false), token(1, 7, true), token(2, 7, true)],
                0
            ),
            (false, false)
        );
        assert_eq!(
            fp8_fa3_prompt_layout(
                &[token(3, 7, false), token(2, 8, true), token(1, 7, true)],
                0
            ),
            (false, false)
        );
        let continuation = || BatchInstruction::Continue {
            slot: 0,
            position: 0,
            rand: 0.0,
            cache_page: None,
            penalty_tokens: None,
        };
        assert_eq!(
            fp8_fa3_prompt_layout(&[token(1, 7, false), continuation()], 1),
            (false, false)
        );
        assert_eq!(
            fp8_fa3_prompt_layout(&[continuation(), token(1, 7, false)], 1),
            (true, true)
        );
    }
}

pub(crate) const MLA_DOMINANT_ROWS_CAP: usize = 4;
const MLA_STANDARD_SCRATCH_ROWS: usize = 64;
const MLA_WGMMA_KEY_BLOCK_TOKENS: u64 = 32;

fn mla_asymmetric_fallback(rows: usize) -> MlaSplitProfile {
    if matches!(rows, 16 | 32) {
        MlaSplitProfile::Adaptive
    } else {
        MlaSplitProfile::Fixed
    }
}

pub(crate) fn mla_suffix_scratch_fits(rows: usize) -> bool {
    rows <= MLA_STANDARD_SCRATCH_ROWS
        || crate::cuda::kernels::mla::mla_decode_wgmma_splits(rows) == 1
}

/// Select the Kimi MLA split profile for pure decode.
///
/// Token contexts are quantized to 32-key WGMMA blocks. Near-uniform batches
/// retain fixed scheduling. From four rows onward, an asymmetric longest-first
/// batch uses a separate stream for up to four dominant prefix rows. Broad or
/// unsorted asymmetry uses adaptive scheduling at its validated batch sizes and
/// fixed scheduling elsewhere.
pub(crate) fn mla_split_profile(context_lengths: &[u64]) -> MlaSplitProfile {
    if context_lengths.len() == 1 {
        return MlaSplitProfile::SingleRow;
    }
    if context_lengths.is_empty() {
        return MlaSplitProfile::Fixed;
    }

    let blocks = |tokens: u64| tokens.div_ceil(MLA_WGMMA_KEY_BLOCK_TOKENS);
    let min_blocks = context_lengths.iter().copied().map(blocks).min().unwrap();
    let max_blocks = context_lengths.iter().copied().map(blocks).max().unwrap();
    let uniform_factor = if context_lengths.len() < 4 { 8 } else { 2 };
    if max_blocks <= min_blocks.saturating_mul(uniform_factor) {
        return MlaSplitProfile::Fixed;
    }

    if context_lengths
        .windows(2)
        .any(|pair| blocks(pair[0]) < blocks(pair[1]))
    {
        return mla_asymmetric_fallback(context_lengths.len());
    }

    let dominant_rows = context_lengths
        .iter()
        .take_while(|&&tokens| blocks(tokens).saturating_mul(2) > max_blocks)
        .count();
    if dominant_rows > MLA_DOMINANT_ROWS_CAP
        || !mla_suffix_scratch_fits(context_lengths.len() - dominant_rows)
    {
        mla_asymmetric_fallback(context_lengths.len())
    } else {
        MlaSplitProfile::DominantPrefix(dominant_rows as u8)
    }
}

#[cfg(test)]
mod mla_split_mode_test {
    use super::{
        MLA_WGMMA_KEY_BLOCK_TOKENS, MlaSplitProfile, mla_split_profile, mla_suffix_scratch_fits,
    };

    #[test]
    fn mla_split_profile_handles_small_batches() {
        assert_eq!(mla_split_profile(&[]), MlaSplitProfile::Fixed);
        assert_eq!(mla_split_profile(&[1]), MlaSplitProfile::SingleRow);
        assert_eq!(mla_split_profile(&[32768, 8192]), MlaSplitProfile::Fixed);
        assert_eq!(
            mla_split_profile(&[32768, 8192, 8192]),
            MlaSplitProfile::Fixed
        );
        assert_eq!(
            mla_split_profile(&[262144, 256]),
            MlaSplitProfile::DominantPrefix(1)
        );
        assert_eq!(
            mla_split_profile(&[262144, 256, 256]),
            MlaSplitProfile::DominantPrefix(1)
        );
        assert_eq!(
            mla_split_profile(&[32768, 8192, 8192, 8192]),
            MlaSplitProfile::DominantPrefix(1)
        );
    }

    #[test]
    fn mla_split_profile_profiles_mixed_batch_sizes() {
        for n in [15, 16, 32, 33, 48, 63, 64, 96] {
            let uniform = vec![1024; n];
            assert_eq!(
                mla_split_profile(&uniform),
                MlaSplitProfile::Fixed,
                "uniform bs{n}"
            );
            let fallback = if matches!(n, 16 | 32) {
                MlaSplitProfile::Adaptive
            } else {
                MlaSplitProfile::Fixed
            };

            for dominant_rows in [1, 2, 4].into_iter().filter(|&rows| rows < n) {
                let mut contexts = vec![128; n];
                contexts[..dominant_rows].fill(4096);
                assert_eq!(
                    mla_split_profile(&contexts),
                    MlaSplitProfile::DominantPrefix(dominant_rows as u8),
                    "{dominant_rows} dominant bs{n}"
                );
            }

            let mut five_dominant = vec![128; n];
            five_dominant[..5].fill(4096);
            assert_eq!(mla_split_profile(&five_dominant), fallback, "bs{n}");

            let mut broad = (1..=n)
                .rev()
                .map(|blocks| blocks as u64 * MLA_WGMMA_KEY_BLOCK_TOKENS)
                .collect::<Vec<_>>();
            assert_eq!(mla_split_profile(&broad), fallback, "broad bs{n}");
            broad.swap(0, n - 1);
            assert_eq!(mla_split_profile(&broad), fallback, "unsorted bs{n}");
        }
    }

    #[test]
    fn mla_split_profile_observes_dominant_and_scratch_boundaries() {
        let mut threshold = vec![128; 16];
        threshold[0] = 3200;
        threshold[1] = 1632;
        threshold[2] = 1600;
        assert_eq!(
            mla_split_profile(&threshold),
            MlaSplitProfile::DominantPrefix(2)
        );

        assert!(mla_suffix_scratch_fits(64));
        assert!(!mla_suffix_scratch_fits(65));
        assert!(!mla_suffix_scratch_fits(66));
        assert!(mla_suffix_scratch_fits(67));

        for (suffix_rows, expected) in [
            (64, MlaSplitProfile::DominantPrefix(1)),
            (65, MlaSplitProfile::Fixed),
            (66, MlaSplitProfile::Fixed),
            (67, MlaSplitProfile::DominantPrefix(1)),
        ] {
            let mut contexts = vec![8192; suffix_rows + 1];
            contexts[0] = 32768;
            assert_eq!(
                mla_split_profile(&contexts),
                expected,
                "suffix {suffix_rows}"
            );
        }
    }
}

fn submission_is_all_continue(insns: &[BatchInstruction]) -> bool {
    !insns.is_empty()
        && insns
            .iter()
            .all(|insn| matches!(insn, BatchInstruction::Continue { .. }))
}

fn validate_continuation_states(
    insns: &[BatchInstruction],
    states: &[ContinuationState],
    side_channel_set: bool,
) -> Result<()> {
    let continue_count = insns
        .iter()
        .filter(|insn| matches!(insn, BatchInstruction::Continue { .. }))
        .count();

    if continue_count > 0 && !side_channel_set {
        return Err(InfireError::InvalidExecutionConfig(format!(
            "PP>1 submission has {continue_count} Continue rows but no explicit continuation side channel"
        )));
    }
    if states.len() != continue_count {
        return Err(InfireError::InvalidExecutionConfig(format!(
            "explicit continuation side channel has {} states for {continue_count} Continue rows",
            states.len()
        )));
    }

    for (state_index, state) in states.iter().enumerate() {
        if state.submitted_batch_row >= insns.len() {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "explicit continuation state {state_index} row {} is outside batch size {}",
                state.submitted_batch_row,
                insns.len()
            )));
        }
        if states[..state_index]
            .iter()
            .any(|previous| previous.submitted_batch_row == state.submitted_batch_row)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "duplicate explicit continuation state for batch row {}",
                state.submitted_batch_row
            )));
        }

        match &insns[state.submitted_batch_row] {
            BatchInstruction::Continue { position, .. } if *position == state.position => {}
            BatchInstruction::Continue { position, .. } => {
                return Err(InfireError::InvalidExecutionConfig(format!(
                    "explicit continuation state row {} position {} does not match Continue position {position}",
                    state.submitted_batch_row, state.position
                )));
            }
            BatchInstruction::Token { .. } => {
                return Err(InfireError::InvalidExecutionConfig(format!(
                    "explicit continuation state targets Token row {}",
                    state.submitted_batch_row
                )));
            }
        }
    }

    for (row, insn) in insns.iter().enumerate() {
        if matches!(insn, BatchInstruction::Continue { .. })
            && !states.iter().any(|state| state.submitted_batch_row == row)
        {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "Continue row {row} has no explicit continuation state"
            )));
        }
    }

    Ok(())
}

impl BatchInfo {
    /// Restrict output work to sampled rows without losing the model body's
    /// extent, which determines whether the final TP residual is already
    /// reduced in parity A or still needs a parity-B reduction.
    fn sampled_output_view(self) -> Self {
        Self {
            size: self.sample_count,
            max_sample: self.sample_count,
            compact_sampled_rows: self.sample_count < self.max_sample,
            output_source_rows: self.size,
            ..self
        }
    }

    /// Decode graph admission requires a non-empty all-Continue submission and
    /// no grouped-prefill launch topology.
    fn graph_decode_eligible(&self) -> bool {
        self.size > 0 && self.prefill_groups == 0 && self.all_continue
    }

    /// Use batched GEMMs and shape-selected attention for complete TP8 decode
    /// cohorts and large mixed submissions with a batchable continuation
    /// prefix. Smaller mixed prefixes retain native continuation arithmetic;
    /// the producer's collective/parity geometry is independent of this choice.
    fn tp8_batched_continuations(&self, tp_shards: usize) -> bool {
        let rows = self.max_attn.min(self.size);
        tp_shards == 8
            && ((self.size >= 2 && self.graph_decode_eligible() && rows == self.size)
                || (self.size > 256 && rows >= 8))
    }

    /// Restore all-reduce beyond the peer row cap only for complete, Fixed
    /// TP8 decode cohorts. Kimi FP8 callers opt in explicitly; mixed/prompt
    /// submissions keep fixed-root BF16 reduction regardless of GEMM dispatch.
    fn tp8_large_decode_all_reduce(&self, tp_shards: usize) -> bool {
        tp_shards == 8
            && self.size > kernels::peer_allreduce::PEER_AR_RMS_MAX_ROWS
            && self.graph_decode_eligible()
            && self.max_attn == self.size
            && self.mla_split_profile == MlaSplitProfile::Fixed
    }

    /// Capture additionally requires the batch size to fit the configured cap.
    /// Keys include the batch shape plus the typed MLA and MoE profiles so every
    /// captured stream topology is distinct.
    fn capture_eligible(&self, max_size: usize) -> bool {
        self.graph_decode_eligible() && self.size <= max_size
    }
}

#[cfg(test)]
mod batch_profile_test {
    use super::*;

    fn token(position: u32, prefill: bool) -> BatchInstruction {
        BatchInstruction::Token {
            token: 0,
            position,
            prefill,
            temperature: 0.0,
            top_k: 0,
            top_p: 0.0,
            rand: 0.0,
            cache_slot: 0,
            cache_page: None,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            penalty_tokens: None,
        }
    }

    fn continue_row(position: u32) -> BatchInstruction {
        BatchInstruction::Continue {
            slot: 0,
            position,
            rand: 0.0,
            cache_page: None,
            penalty_tokens: None,
        }
    }

    fn continuation_state(row: usize, position: u32) -> ContinuationState {
        ContinuationState {
            submitted_batch_row: row,
            latest_token: 100 + row as u32,
            position,
            cache_slot: row as u16,
            temperature: 0.5,
            top_k: 17,
            top_p: 0.8,
            presence_penalty: 0.1,
            repetition_penalty: 1.1,
            frequency_penalty: 0.2,
            use_penalties: true,
        }
    }

    #[test]
    fn pp1_direct_retirement_refills_queue_without_placeholder() {
        let mut state = CudaQueueState::PipelineFull;
        let mut queue = VecDeque::from([BatchInfo::default()]);

        // A size-zero entry here is an actual public outer submission, not an
        // internal retirement placeholder; it follows the same refill path.
        for size in [0, 1, 2, 4, 8] {
            state.assert_pending_len(1, queue.len());
            let _retiring = queue.pop_front().unwrap();
            state = CudaQueueState::Pp1PreRetired;
            state.assert_pending_len(1, queue.len());

            queue.push_back(BatchInfo {
                size,
                public_submission: true,
                ..Default::default()
            });
            state = CudaQueueState::PipelineFull;
            state.assert_pending_len(1, queue.len());
            assert_eq!(queue.front().unwrap().size, size);
            assert!(queue.front().unwrap().public_submission);
        }

        let pp2_queue = VecDeque::from([BatchInfo::default(), BatchInfo::default()]);
        CudaQueueState::PipelineFull.assert_pending_len(2, pp2_queue.len());
    }

    #[test]
    #[should_panic(expected = "pre-retirement is PP1-only")]
    fn pre_retired_queue_state_rejects_pp2() {
        CudaQueueState::Pp1PreRetired.assert_pending_len(2, 0);
    }

    #[test]
    fn explicit_continuation_validation_fails_closed_on_bad_lineage() {
        let batch = [continue_row(7), token(0, false), continue_row(19)];
        let states = [continuation_state(0, 7), continuation_state(2, 19)];
        validate_continuation_states(&batch, &states, true).unwrap();

        let error = validate_continuation_states(&batch, &[], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("no explicit continuation side channel"));

        let duplicate = [continuation_state(0, 7), continuation_state(0, 7)];
        let error = validate_continuation_states(&batch, &duplicate, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("duplicate"));

        let token_state = [continuation_state(0, 7), continuation_state(1, 0)];
        let error = validate_continuation_states(&batch, &token_state, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Token row"));

        let wrong_position = [continuation_state(0, 8), continuation_state(2, 19)];
        let error = validate_continuation_states(&batch, &wrong_position, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("does not match Continue position"));

        let out_of_range = [continuation_state(0, 7), continuation_state(3, 19)];
        let error = validate_continuation_states(&batch, &out_of_range, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("outside batch size"));

        validate_continuation_states(&[token(0, false)], &[], false).unwrap();
        let error =
            validate_continuation_states(&[token(0, false)], &[continuation_state(0, 0)], true)
                .unwrap_err()
                .to_string();
        assert!(error.contains("states for 0 Continue rows"));
    }

    #[test]
    fn only_nonempty_all_continue_submissions_are_graph_eligible() {
        let check =
            |name: &str, insns: &[BatchInstruction], prefill_groups: usize, expected: bool| {
                let all_continue = submission_is_all_continue(insns);
                assert_eq!(all_continue, expected, "{name} instruction classification");

                let batch = BatchInfo {
                    size: insns.len(),
                    all_continue,
                    prefill_groups,
                    ..Default::default()
                };
                assert_eq!(batch.capture_eligible(64), expected, "{name} admission");
            };

        check("empty", &[], 0, false);

        let sampling = [token(0, false), token(1, false)];
        check("all-Token sampling", &sampling, 0, false);

        let prefill = [token(0, true), token(1, true)];
        check("all-Token ungrouped prefill", &prefill, 0, false);

        let grouped_prefill = (0..64)
            .map(|position| token(position, true))
            .collect::<Vec<_>>();
        check("grouped prefill", &grouped_prefill, 1, false);

        let mixed = [token(0, false), continue_row(1)];
        check("mixed Token/Continue", &mixed, 0, false);

        let decode = [continue_row(0), continue_row(1)];
        check("all-Continue decode", &decode, 0, true);
    }
}

/// Returns `Some(max_decode_size)` when CUDA graph capture is enabled (the
/// default), else `None`. Pure-decode steps are launch-overhead bound; capturing
/// the whole multi-rank forward into one replayable graph removes the per-kernel
/// CPU launch cost (measured +37% decode throughput, bit-exact).
///
/// Capture is ON by default; set `INFIRE_GRAPH_CAPTURE=0` (or `off`/`false`/`no`)
/// to disable (e.g. to A/B the eager path), or call [`disable_graph_capture`].
/// Dedicated prefill servers retain graphs for their decode-only tails; prefill
/// and mixed submissions remain ineligible. `INFIRE_GRAPH_CAPTURE_MAX_SIZE` caps
/// the decode batch size eligible for capture; it defaults to the configured
/// `max_batch_size`, so every decode shape the engine is sized for is captured.
/// Only non-empty submissions consisting entirely of `Continue` instructions,
/// with no grouped-prefill launch topology, are eligible. The LRU graph cache
/// holds at most `INFIRE_GRAPH_CACHE_MAX_ENTRIES` exact shape/profile keys per
/// pipeline stage (default 256; zero disables capture caching). Eviction
/// synchronizes every stage context before destroying an executable that may
/// have been launched asynchronously. Captured source graphs are destroyed as
/// soon as all executable instances are created successfully.
static GRAPH_CAPTURE_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn disable_graph_capture() {
    GRAPH_CAPTURE_DISABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn graph_capture_max_size(max_batch_size: usize) -> Option<usize> {
    let disabled = GRAPH_CAPTURE_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var("INFIRE_GRAPH_CAPTURE")
            .map(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(false);
    if disabled {
        return None;
    }
    Some(
        std::env::var("INFIRE_GRAPH_CAPTURE_MAX_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(max_batch_size),
    )
}

/// Greatest common divisor (Euclid), used to derive the cache-page alignment
/// from the model's layer / cache-layer counts.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// Controls native prefill execution, which is enabled by default.
#[derive(Clone, Copy, Debug)]
pub struct CudaPrefillPolicy {
    pub enable_native_prefill: bool,
}

impl Default for CudaPrefillPolicy {
    fn default() -> Self {
        Self {
            enable_native_prefill: true,
        }
    }
}

pub fn new_cuda_executor(
    mut model: ModelBundle,
    task_limit: usize,
    max_batch_size: usize,
    tensor_parallelism: Option<usize>,
    pipeline_parallelism: Option<usize>,
    gpu_memory_limit: Option<usize>,
    max_position_embeddings_override: Option<usize>,
    prefill_policy: CudaPrefillPolicy,
) -> Result<Box<dyn ModelExecutor>> {
    let CudaPrefillPolicy {
        enable_native_prefill,
    } = prefill_policy;
    if let Some(max_pos) = max_position_embeddings_override {
        let cur_max_pos = model.config_mut().max_position_embeddings;
        model.config_mut().max_position_embeddings = max_pos.min(cur_max_pos);
    }

    // The peer path is Kimi-specific and requires peer-accessible hidden_state.
    // PP>1 uses owner-only VMM mappings, so retain its NCCL collective path.
    if pipeline_parallelism.unwrap_or(1) > 1 || model.config().model_type != ModelType::KimiK2 {
        crate::cuda::kernels::peer_allreduce::disable_peer_allreduce();
    }

    Ok(
        match (model.config().model_type, model.config().torch_dtype) {
            (ModelType::Llama | ModelType::Mistral, DType::Bfloat16) => {
                Box::new(CudaExecutor::<LLama3, bf16>::new(
                    model,
                    task_limit,
                    max_batch_size,
                    tensor_parallelism,
                    pipeline_parallelism,
                    gpu_memory_limit,
                    enable_native_prefill,
                )?)
            }
            (ModelType::Llama4Text, DType::Bfloat16) => {
                Box::new(CudaExecutor::<LLama4, bf16>::new(
                    model,
                    task_limit,
                    max_batch_size,
                    tensor_parallelism,
                    pipeline_parallelism,
                    gpu_memory_limit,
                    enable_native_prefill,
                )?)
            }
            (ModelType::KimiK2, DType::Bfloat16) => Box::new(CudaExecutor::<KimiK2, bf16>::new(
                model,
                task_limit,
                max_batch_size,
                tensor_parallelism,
                pipeline_parallelism,
                gpu_memory_limit,
                enable_native_prefill,
            )?),
            (ModelType::Qwen2, DType::Bfloat16) => Box::new(CudaExecutor::<Qwen2, bf16>::new(
                model,
                task_limit,
                max_batch_size,
                tensor_parallelism,
                pipeline_parallelism,
                gpu_memory_limit,
                enable_native_prefill,
            )?),
            (arch, dtype) => unimplemented!("Model architecture: {arch:?}; torch dtype: {dtype:?}"),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_sampled_output_rows_to_scratch<C: GpuDTypeSupport>(
    hidden_state: &TensorView<C>,
    hidden_state_b: &TensorView<C>,
    params: &TensorView<PromptParams>,
    compact_hidden_state: &TensorView<C>,
    compact_hidden_state_b: &TensorView<C>,
    compact_params: &TensorView<PromptParams>,
    sample_slots: &[u32],
    stream: &Stream,
) -> Result<()> {
    assert!(
        sample_slots.len() <= compact_params.shape()[0],
        "sample count exceeds compact output scratch"
    );
    assert!(
        sample_slots.len() <= compact_hidden_state.shape()[0]
            && sample_slots.len() <= compact_hidden_state_b.shape()[0],
        "sample count exceeds compact hidden-state scratch"
    );

    // Every destination allocation is disjoint from every source allocation.
    // This remains correct for arbitrary source permutations: no asynchronous
    // copy can overwrite a row that a later copy still needs to read.
    for (dst, &src) in sample_slots.iter().enumerate() {
        let src = src as usize;
        assert!(
            src < params.shape()[0]
                && src < hidden_state.shape()[0]
                && src < hidden_state_b.shape()[0],
            "sample slot exceeds persistent output rows"
        );
        hidden_state
            .slice(src..src + 1)
            .copy_to(&compact_hidden_state.slice(dst..dst + 1), stream)?;
        hidden_state_b
            .slice(src..src + 1)
            .copy_to(&compact_hidden_state_b.slice(dst..dst + 1), stream)?;
        params
            .slice(src..src + 1)
            .copy_to(&compact_params.slice(dst..dst + 1), stream)?;
    }

    Ok(())
}

impl<A, C: GpuDTypeSupport> CudaExecutor<A, C> {
    fn assert_queue_state(&self) {
        self.queue_state
            .assert_pending_len(self.pipeline.stages.len(), self.batch_queue.len());
    }

    fn assert_full_pending_queue(&self) {
        assert_eq!(self.queue_state, CudaQueueState::PipelineFull);
        self.assert_queue_state();
    }

    // Synchronize all devices
    fn sync(&self) -> Result<()> {
        for s in &self.pipeline.stages {
            for d in &s.context {
                d.sync()?;
            }
        }

        Ok(())
    }
}

impl<A, C: GpuDTypeSupport> Drop for CudaExecutor<A, C> {
    fn drop(&mut self) {
        #[cfg(feature = "disagg-pd")]
        self.sync().unwrap_or_else(|error| {
            eprintln!("cannot drain pending CUDA cache imports: {error}");
            std::process::abort();
        });
        #[cfg(not(feature = "disagg-pd"))]
        self.sync().unwrap();
    }
}

#[allow(private_bounds)]
impl<A: Architecture + CudaLoader, C: GpuDTypeSupport> CudaExecutor<A, C> {
    fn estimate_stage_model_size(
        model: &ModelBundle,
        cfg: &ModelConfig,
        stage_layers: &[usize],
        is_output_stage: bool,
        tensor_parallelism: usize,
    ) -> usize {
        let layer_prefix = format!("{}.layers.", A::TENSOR_PREFIX);
        let mut total: usize = model
            .tensors()
            .iter()
            .filter_map(|(name, tensor)| {
                let layer_idx = name
                    .strip_prefix(&layer_prefix)?
                    .split('.')
                    .next()?
                    .parse::<usize>()
                    .ok()?;
                stage_layers
                    .contains(&layer_idx)
                    .then_some(tensor.byte_size())
            })
            .sum::<usize>()
            .div_ceil(tensor_parallelism);

        if stage_layers.first() == Some(&0) {
            let embed_name = format!("{}.embed_tokens.weight", A::TENSOR_PREFIX);
            if let Some(tensor) = model.tensors().get(&embed_name) {
                total += tensor.byte_size();
            }
        }

        if is_output_stage {
            if let Some(tensor) = model.tensors().get(A::lm_head_tensor(cfg)) {
                total += tensor.byte_size().div_ceil(tensor_parallelism);
            }

            let norm_name = format!("{}.norm.weight", A::TENSOR_PREFIX);
            if let Some(tensor) = model.tensors().get(&norm_name) {
                total += tensor.byte_size();
            }
        }

        total
    }

    fn estimate_gpu_output_tensor_size(
        cfg: &ModelConfig,
        max_tasks: usize,
        tensor_parallelism: usize,
        pipeline_parallelism: usize,
    ) -> usize {
        let output =
            OutputPhaseBuilder::<C>::new(cfg, max_tasks, tensor_parallelism, pipeline_parallelism);
        let sample = SamplePhaseBuilder::<C>::new(cfg, max_tasks, tensor_parallelism);

        let mut tensors = output.required_compute_tensors();
        tensors.extend(sample.required_compute_tensors());
        tensors.into_iter().map(|tensor| tensor.byte_len()).sum()
    }

    /// The per-rank size of the forward compute arena's BATCH-PROPORTIONAL
    /// scratch (attention + MLP/MoE + merge buffers, all layer-independent and
    /// shared across layers). Estimated by building one layer's loader with a
    /// ZERO-page cache config so the cache-proportional prefill scratch (sized
    /// `[page_cnt * TOKENS_PER_PAGE, ...]`) collapses to zero -- that scratch
    /// is separately reserved per-page via `cache_scratch_width_per_token`, so
    /// counting it here would double-reserve. Without this the memory solve
    /// under-counts the compute arena and over-sizes the KV cache.
    fn estimate_forward_arena_scratch(
        cfg: &ModelConfig,
        max_batch_size: usize,
        tensor_parallelism: usize,
        enable_native_prefill: bool,
    ) -> usize {
        let zero_cache = CacheLayerConfig {
            cache_layer: 0,
            total_cache_layers: cfg.num_hidden_layers,
            page_cnt: 0,
            enable_native_prefill,
        };
        let layer =
            A::LOADER::<C>::new::<A>(cfg, max_batch_size, 0, tensor_parallelism, zero_cache);
        let merge_params = MergeParamsPhaseBuilder::new(cfg.max_position_embeddings);
        let mut total: usize = layer
            .required_compute_tensors()
            .into_iter()
            .map(|t| t.byte_len())
            .sum();
        total += TransformLoaderInfo::<C>::required_compute_tensors(&merge_params)
            .into_iter()
            .map(|t| t.byte_len())
            .sum::<usize>();
        total
    }

    fn new(
        model: ModelBundle,
        mut task_limit: usize,
        max_batch_size: usize,
        tensor_parallelism: Option<usize>,
        pipeline_parallelism: Option<usize>,
        gpu_memory_limit: Option<usize>,
        enable_native_prefill: bool,
    ) -> Result<Self> {
        let pp = pipeline_parallelism.unwrap_or(1);
        let tp = tensor_parallelism.unwrap_or(1);
        let num_gpus = pp * tp;

        task_limit = (task_limit * tp).min(1024);
        assert!((1..=PrefillInstruction::MAX_LEN).contains(&max_batch_size));

        println!("Max concurrency: {task_limit}; Max batch tokens: {max_batch_size}");

        assert!(num_gpus <= Device::count()?);

        // Get a handle on devices
        let cuda_contexts = (0..pp)
            .map(|p| {
                (0..tp)
                    .map(|t| CudaContext::new(p * tp + t))
                    .collect::<Result<Vec<_>>>()
                    .and_then(|contexts| CudaContextSet::new(contexts.into_boxed_slice()))
            })
            .collect::<Result<Vec<_>>>()?;

        let per_gpu_memory_limit = gpu_memory_limit.map(|limit| limit / num_gpus);
        let stage_memory_available = cuda_contexts
            .iter()
            .map(|contexts| {
                let mut min_mem = usize::MAX;
                for ctx in contexts {
                    min_mem = min_mem.min(ctx.get_mem()?.0);
                }
                Ok(min_mem.min(per_gpu_memory_limit.unwrap_or(usize::MAX)))
            })
            .collect::<Result<Vec<_>>>()?;

        let memory_available = stage_memory_available
            .iter()
            .map(|memory_available| memory_available * tp)
            .sum::<usize>();

        let cfg = model.config();
        let raw_cache = A::cache_key_is_raw(cfg);
        let enable_native_prefill = enable_native_prefill || raw_cache;
        let force_native_prefill = raw_cache;
        let cpu_output = cpu_output_enabled();
        let cpu_output_model_size = if cpu_output {
            let lm_head_size = if cfg.tie_word_embeddings() {
                0
            } else {
                model
                    .tensors()
                    .get(A::lm_head_tensor(cfg))
                    .map(|tensor| tensor.byte_size())
                    .unwrap_or(0)
            };
            let norm_name = format!("{}.norm.weight", A::TENSOR_PREFIX);
            let norm_size = model
                .tensors()
                .get(&norm_name)
                .map(|tensor| tensor.byte_size())
                .unwrap_or(0);
            lm_head_size + norm_size
        } else {
            0
        };
        let model_size = model.size().saturating_sub(cpu_output_model_size);
        let output_tensor_size = if cpu_output {
            0
        } else {
            Self::estimate_gpu_output_tensor_size(cfg, task_limit, tp, pp)
        };

        // The forward compute arena's batch-proportional scratch (attention /
        // MLP / MoE buffers), per rank per stage. Computed from the layer
        // loaders with a zero-page cache config so the cache-proportional
        // prefill scratch (reserved per-page separately) is excluded.
        let forward_arena_scratch =
            Self::estimate_forward_arena_scratch(cfg, max_batch_size, tp, enable_native_prefill);

        let context_size = CudaComputeTensors::<C>::estimate_size(
            cfg,
            max_batch_size,
            task_limit,
            pp,
            tp,
            cpu_output,
            output_tensor_size,
            forward_arena_scratch,
        );

        let gb = |v: usize| (v as f64) / 2f64.powi(30);

        // Device memory that must stay free for allocations NOT accounted for by
        // the model/context/cache estimates below — most importantly NCCL's
        // *lazily* allocated per-collective P2P channel buffers
        // (`ncclCuMemAlloc`, `p2pRecvProxySetup`). These are created the first
        // time a new collective pattern runs (e.g. the sampler's `gather`), and
        // are batch-independent. Without this reserve the greedy cache solve
        // consumes almost all free memory (chunk=16384 left only ~1.9 GiB/GPU),
        // and the first `gather` OOMs with "unhandled cuda error". Reserving a
        // fixed headroom per GPU fixes large-chunk multi-request prefill while
        // costing only a handful of cache pages.
        const COMM_RESERVE_PER_GPU: usize = 4 << 30; // 4 GiB
        let comm_reserve = COMM_RESERVE_PER_GPU * num_gpus;
        let memory_usage_percent = 95;

        let estimated_cache_mem = (memory_available / 100 * memory_usage_percent)
            .checked_sub(model_size)
            .and_then(|s| s.checked_sub(context_size))
            .and_then(|s| s.checked_sub(comm_reserve))
            .unwrap_or_else(|| {
                panic!(
                    "Insufficient memory; have {}; model size {}; context_size {}; comm_reserve {}",
                    gb(memory_available),
                    gb(model_size),
                    gb(context_size),
                    gb(comm_reserve),
                )
            });

        let cache_key_bytes_per_token = A::cache_key_bytes_per_token(cfg);
        let cache_value_bytes_per_token = A::cache_value_width(cfg) * size_of::<C>();
        let cache_kv_bytes_per_token = cache_key_bytes_per_token + cache_value_bytes_per_token;
        let cache_page_size =
            TOKENS_PER_PAGE * cache_kv_bytes_per_token * A::cache_page_layers(cfg);
        let cache_layers_per_stage = A::cache_page_layers(cfg).div_ceil(pp);
        // A replicated (MLA/MQA) cache stores the full latent on every rank, so
        // the per-GPU page size is not divided by the tensor-parallel width.
        let cache_tp_divisor = if A::kv_cache_replicated() { 1 } else { tp };
        let cache_page_size_per_gpu =
            TOKENS_PER_PAGE * cache_kv_bytes_per_token * cache_layers_per_stage / cache_tp_divisor;
        // Architectures whose compute arena holds scratch sized to the whole KV
        // cache (Kimi's MLA prefill fast path) would otherwise oversubscribe:
        // the cache is sized to fill memory, then the cache-proportional scratch
        // is allocated on top. Fold that per-token scratch (a single transient
        // buffer shared across layers, per rank) into the per-page cost so the
        // page-count solve reserves for it. Zero for other architectures.
        let cache_scratch_width_per_token = if enable_native_prefill {
            A::cache_scratch_width_per_token(cfg, tp)
        } else {
            0
        };
        let cache_scratch_page_size =
            TOKENS_PER_PAGE * cache_scratch_width_per_token * size_of::<C>();
        let cache_page_size = cache_page_size + cache_scratch_page_size;
        let cache_page_size_per_gpu = cache_page_size_per_gpu + cache_scratch_page_size;
        let layer_idx: Vec<_> = (0..cfg.num_hidden_layers).collect();
        let l_per_pipe_stage = cfg.num_hidden_layers.div_ceil(pp);
        let aggregate_cache_page_cnt = estimated_cache_mem / cache_page_size;
        let stage_cache_page_cnt = layer_idx
            .rchunks(l_per_pipe_stage)
            .rev()
            .zip(stage_memory_available.iter())
            .enumerate()
            .map(|(stage_idx, (layers, &memory_available))| {
                // In CPU-output mode the sampler consumes the final pipeline
                // stage directly; GPU-output mode keeps lm_head/norm on stage 0.
                let is_output_stage = if cpu_output {
                    stage_idx + 1 == pp
                } else {
                    stage_idx == 0
                };
                let needs_frequencies = !cpu_output && (stage_idx == 0 || is_output_stage);
                let has_gpu_output = is_output_stage && !cpu_output;
                let stage_model_size =
                    Self::estimate_stage_model_size(&model, cfg, layers, has_gpu_output, tp);
                let stage_output_tensor_size = if has_gpu_output {
                    output_tensor_size
                } else {
                    0
                };
                let stage_context_size = CudaComputeTensors::<C>::estimate_per_gpu_size(
                    cfg,
                    max_batch_size,
                    task_limit,
                    pp,
                    needs_frequencies,
                    stage_output_tensor_size,
                    forward_arena_scratch,
                );
                let cache_mem = (memory_available / 100 * memory_usage_percent)
                    .checked_sub(stage_model_size)
                    .and_then(|s| s.checked_sub(stage_context_size))
                    .and_then(|s| s.checked_sub(COMM_RESERVE_PER_GPU))
                    .unwrap_or_else(|| {
                        panic!(
                            "Insufficient memory on pipeline stage {stage_idx}; have {}; model size {}; context_size {}; comm_reserve {}",
                            gb(memory_available),
                            gb(stage_model_size),
                            gb(stage_context_size),
                            gb(COMM_RESERVE_PER_GPU),
                        )
                    });

                cache_mem / cache_page_size_per_gpu
            })
            .min()
            .unwrap_or(aggregate_cache_page_cnt);
        let cache_page_cnt = aggregate_cache_page_cnt.min(stage_cache_page_cnt);
        // The cache buffer is allocated as `cache_page_cnt` pages each spanning
        // `cache_page_layers/pp` cache layers, but the attention kernels reshape
        // the pool as `num_hidden_layers/pp` decoder layers over a page count
        // scaled by `cache_page_layers/num_hidden_layers` (Llama-4 caches only
        // every `nope_interval`-th layer). For the allocation and that reshape
        // to agree, `cache_page_cnt` must be divisible by the layer-reduction
        // factor `num_hidden_layers / gcd(cache_page_layers, num_hidden_layers)`
        // so `cache_page_cnt * cache_page_layers / num_hidden_layers` is exact.
        // For Llama-3/Kimi (cache_page_layers == num_hidden_layers) this factor
        // is 1. The previous `num_hidden_layers` alignment was much coarser and
        // floored tight TP*PP hybrid pools to zero pages.
        let cache_layers = A::cache_page_layers(cfg);
        let num_layers = cfg.num_hidden_layers;
        let page_alignment = num_layers / gcd(cache_layers, num_layers);
        // Cap to a u16-safe upper bound for page addressing, kept aligned.
        let max_cache_pages = (u16::MAX as usize) / page_alignment * page_alignment;
        let cache_page_cnt =
            (cache_page_cnt / page_alignment * page_alignment).min(max_cache_pages);
        let estimated_cache_mem = cache_page_cnt * cache_page_size;

        println!(
            "Available memory {:.2} GiB; model size {:.2} GiB; context size {:.2} GiB; cache memory {:.2} GiB; cache pages {cache_page_cnt}",
            gb(memory_available),
            gb(model_size),
            gb(context_size),
            gb(estimated_cache_mem),
        );
        if cfg.model_type == ModelType::KimiK2 && crate::arch::kimi_fp8_cache_enabled() {
            eprintln!("Kimi KV cache: EXPERIMENTAL full-latent E4M3 with native NVRTC SM90 decode");
        }

        let mut pipeline = A::load::<C>(
            &model,
            cuda_contexts,
            task_limit,
            max_batch_size,
            cache_page_cnt,
            enable_native_prefill,
        )?;

        // hidden_state_in/out are mapped buffers used for inter-stage handoff; on multi-GPU
        // pipelines we grant adjacent devices access so they can directly read/write them (using NVLink).
        if pp > 1 {
            for i in 0..pp {
                let [c0, c1] = pipeline.stages.get_disjoint_mut([i, (i + 1) % pp]).unwrap();

                c0.context[0]
                    .tensors
                    .hidden_state_in
                    .enable_access(&c1.context[0])?;
                c1.context[0]
                    .tensors
                    .hidden_state_in
                    .enable_access(&c0.context[0])?;

                c0.context[0]
                    .tensors
                    .hidden_state_out
                    .enable_access(&c1.context[0])?;
                c1.context[0]
                    .tensors
                    .hidden_state_out
                    .enable_access(&c0.context[0])?;
            }
        }

        let mut sample_slots = Vec::with_capacity(pp);
        for _ in 0..pp {
            let upload_events = pipeline
                .stages
                .iter()
                .map(|stage| {
                    stage
                        .context
                        .iter()
                        .map(|ctx| ctx.new_event().map_err(Into::into))
                        .collect::<Result<Vec<_>>>()
                        .map(Vec::into_boxed_slice)
                })
                .collect::<Result<Vec<_>>>()?;
            sample_slots.push(SampleSlotMap::new(max_batch_size, upload_events));
        }

        let executor = Self {
            params: zeroed_slice(max_batch_size),
            prefill_params: zeroed_slice(max_batch_size),
            tokens: zeroed_slice(max_batch_size),
            continuation_states: Vec::with_capacity(max_batch_size),
            continuation_states_pending: false,
            continuation_states_active: false,
            sample_slots,
            #[cfg(feature = "disagg-pd")]
            cache_imports: std::iter::repeat_with(|| None).take(task_limit).collect(),
            penalty_token_histories: Vec::from_iter(std::iter::repeat_with(Vec::new).take(pp)),
            pipeline,
            batch_queue: VecDeque::from_iter(std::iter::repeat_n(Default::default(), pp)),
            queue_state: CudaQueueState::PipelineFull,

            last_real_slot: 0,
            real_in_flight: 0,
            completed_public_results: VecDeque::with_capacity(pp),
            result_buffers: Vec::from_iter(repeat_with(|| vec![0; max_batch_size]).take(pp + 1)),
            initial_public_returns: pp,
            force_native_prefill,
            cfg: model.config().clone(),
            cache_manager: KVPageManager::new(task_limit, cache_page_cnt),
            next_slot: 0,
            _a: PhantomData,
        };

        executor.sync()?;

        Ok(executor)
    }

    /// Prepare new batch for submission, the batch will first be preprocessed and stored
    /// in internal buffers and then asynchronously copied to the device.
    /// If a pipeline is used then the previous batches will be propagated along the pipeline
    /// stages.
    fn submit_batch(&mut self, insns: &[BatchInstruction], public_submission: bool) -> Result<()> {
        let cpu_output = cpu_output_enabled();
        let mut clear_frequencies = Vec::new();
        let prefill_step = self.pipeline.stages[0].context[0].kernels.prefill_batch();

        let batch_slot = self.next_slot;

        self.assert_queue_state();

        let n = insns.len();
        let all_continue = submission_is_all_continue(insns);

        self.next_slot = (self.next_slot + 1) % self.pipeline_depth();

        if insns.is_empty() {
            self.batch_queue.push_back(BatchInfo {
                batch_slot,
                public_submission,
                all_continue,
                ..Default::default()
            });
            return Ok(());
        }

        let find_max_sampled_slot = |batch: &[BatchInstruction]| {
            for i in (0..batch.len()).rev() {
                if let BatchInstruction::Token { prefill: false, .. } = batch[i] {
                    return i + 1;
                } else if let BatchInstruction::Continue { .. } = batch[i] {
                    return i + 1;
                }
            }
            0
        };

        let max_sample = find_max_sampled_slot(insns);
        let sample_count = insns
            .iter()
            .filter(|insn| {
                matches!(
                    insn,
                    BatchInstruction::Token { prefill: false, .. }
                        | BatchInstruction::Continue { .. }
                )
            })
            .count();
        let mut penalty_token_histories = vec![None; max_sample];

        let find_max_attn_slot = |batch: &[BatchInstruction]| {
            for i in (0..batch.len()).rev() {
                if let BatchInstruction::Continue { .. } = batch[i] {
                    return i + 1;
                }
            }
            0
        };

        let max_attn = find_max_attn_slot(insns);
        let context_lengths = insns
            .iter()
            .map(|insn| match insn {
                BatchInstruction::Continue { position, .. }
                | BatchInstruction::Token {
                    position,
                    prefill: false,
                    ..
                } => Some(u64::from(*position) + 1),
                BatchInstruction::Token { prefill: true, .. } => None,
            })
            .collect::<Option<Vec<_>>>();
        // Pure-decode scheduling depends on context lengths, not cache dtype:
        // the WGMMA2 split profiles support both BF16 and raw (FP8) MLA cache.
        // `force_native_prefill` only affects Token grouping below.
        let mla_profile = context_lengths
            .as_deref()
            .map(mla_split_profile)
            .unwrap_or_default();

        let prefill_groups = || {
            let mut prefill_instructions = Vec::new();
            let mut tokens: Vec<_> = insns
                .iter()
                .enumerate()
                .filter_map(|(pos, insn)| {
                    let BatchInstruction::Token {
                        position,
                        cache_slot,
                        ..
                    } = insn
                    else {
                        return None;
                    };
                    Some(PrefillInstruction {
                        slot: *cache_slot,
                        position: *position,
                        len: PrefillInstruction::encode_len(1),
                        batch_position: pos as u32,
                    })
                })
                .collect();
            if self.force_native_prefill && n < 64 {
                tokens.sort_by_key(|p| (p.slot, p.position));
            } else {
                tokens.reverse();
            }

            for (_, group) in &tokens.into_iter().chunk_by(|p| p.slot) {
                for mut c in group.chunks(prefill_step).into_iter() {
                    let chunk_start = c.next().unwrap();
                    let chunk_end = c.last().unwrap_or(chunk_start);

                    assert_eq!(chunk_start.position as usize % prefill_step, 0);

                    let len = chunk_end.position as usize - chunk_start.position as usize + 1;
                    prefill_instructions.push(PrefillInstruction {
                        slot: chunk_start.slot,
                        position: chunk_start.position,
                        len: PrefillInstruction::encode_len(len),
                        batch_position: chunk_end.batch_position,
                    });
                }
            }

            prefill_instructions
        };

        // Wait until all devices are ready for input, this is when reusing internal buffers is safe
        let main_ctx = &self.pipeline.stages[0].context[0];
        main_ctx.set_current()?;

        // Wait for EVERY rank's merge to be done reading its params_in, not
        // just rank 0's: ranks run at different speeds, and rewriting a slow
        // rank's params_in while its merge is still reading it hands that
        // merge garbage PromptParams (wild cache_slot/position), which then
        // scribbles `alloc_map` at a wild offset (illegal address, surfacing
        // at an unrelated later launch).
        // The host params/prefill_params staging buffers are also shared by
        // submissions and every stage/rank. A later PP stage can still be
        // uploading the latest batch before its merge is submitted, so its
        // ready_for_params event may only cover an older merge. Wait for the
        // latest uploads too before rewriting either host buffer; params_ready
        // is recorded after both HtoD copies on that rank's param_stream.
        for stage in &self.pipeline.stages {
            for ctx in stage.context.iter() {
                main_ctx.param_stream.wait_event(&ctx.ready_for_params)?;
                main_ctx.param_stream.wait_event(&ctx.params_ready)?;
            }
        }
        main_ctx.param_stream.sync()?;

        // Batches with at least 64 PREFILL tokens are grouped for the prefill
        // kernel; smaller batches take the decode path (note: the bound is
        // inclusive of exactly 64 tokens). The grouping asserts each slot's
        // run starts at a prefill_step boundary, which only holds for real
        // prefill runs -- a batch of standalone `prefill: false` (sampling)
        // Token rows is decode work regardless of size and must not be
        // grouped (previously such a batch tripped the alignment assert).
        let any_prefill = insns
            .iter()
            .any(|i| matches!(i, BatchInstruction::Token { prefill: true, .. }));
        let mut prefill_groups = if (n >= 64 || self.force_native_prefill) && any_prefill {
            prefill_groups()
        } else {
            Vec::new()
        };

        // Slot-major, then descending position within a slot: keeps each
        // slot's instructions contiguous so the prefill attention kernel's
        // cooperative-M pairing (adjacent instructions sharing a cache slot
        // share one K/V ring) actually engages, and groups each slot's K/V
        // stream together for dispatch/L2. The descending position order
        // within a slot keeps its FIRST array instruction carrying the full
        // history (`position + len`), which the representative-per-slot dense
        // packing (`mla_dense_base`) relies on.
        prefill_groups.sort_by_key(|e| (e.slot, -(e.position as i64)));

        let explicit_continuation_states =
            if public_submission && self.pipeline_depth() > 1 && self.continuation_states_active {
                &self.continuation_states[..]
            } else {
                &[]
            };
        let params = &mut self.params;
        let prefill_params = &mut self.prefill_params;

        // Copy to persistent inner buffer
        insns.iter().enumerate().for_each(|(i, insn)| match insn {
            BatchInstruction::Token {
                token,
                position,
                prefill,
                temperature,
                top_k,
                top_p,
                rand,
                cache_slot,
                cache_page,

                presence_penalty,
                repetition_penalty,
                frequency_penalty,
                penalty_tokens,
            } => {
                let use_penalties = presence_penalty.is_some()
                    || repetition_penalty.is_some()
                    || frequency_penalty.is_some();

                params[i] = PromptParams {
                    token: *token,
                    position: *position,
                    top_p: *top_p,
                    temperature: *temperature,
                    top_k: *top_k,
                    rand: *rand,
                    new_prompt: true,
                    skip_sampling: *prefill,
                    slot: i as u16,
                    cache_slot: *cache_slot,
                    page: cache_page.map(|v| v.try_into().unwrap()).unwrap_or(-1),

                    presence_penalty: presence_penalty.unwrap_or(0.),
                    repetition_penalty: repetition_penalty.unwrap_or(1.),
                    frequency_penalty: frequency_penalty.unwrap_or(0.),

                    use_penalties,
                    explicit_host_continuation: false,
                };

                if use_penalties && *position == 0 && !cpu_output {
                    // This is a new prompt that uses penalties, we have to clear the frequncies for it
                    clear_frequencies.push(*cache_slot);
                }
                if !*prefill && let Some(tokens) = penalty_tokens {
                    penalty_token_histories[i] = Some(tokens.clone());
                }
            }
            BatchInstruction::Continue {
                slot,
                position: _,
                rand,
                cache_page,
                penalty_tokens,
            } => {
                let page = cache_page.map(|v| v.try_into().unwrap()).unwrap_or(-1);
                if let Some(state) = explicit_continuation_states
                    .iter()
                    .find(|state| state.submitted_batch_row == i)
                {
                    // PP>1 reconstructs this row exclusively from its task's
                    // complete host-owned lineage. No batch-global params slot
                    // or latest-token array participates in this path.
                    params[i] = PromptParams {
                        token: state.latest_token,
                        position: state.position,
                        page,
                        top_p: state.top_p,
                        temperature: state.temperature,
                        top_k: state.top_k,
                        presence_penalty: state.presence_penalty,
                        repetition_penalty: state.repetition_penalty,
                        frequency_penalty: state.frequency_penalty,
                        rand: *rand,
                        slot: i.try_into().unwrap(),
                        cache_slot: state.cache_slot,
                        new_prompt: false,
                        skip_sampling: false,
                        use_penalties: state.use_penalties,
                        explicit_host_continuation: true,
                    };
                } else {
                    // PP1 retains the device-table chain and stream ordering.
                    params[i].new_prompt = false;
                    params[i].explicit_host_continuation = false;
                    params[i].rand = *rand;
                    params[i].slot = *slot as u16;
                    params[i].page = page;
                }
                if let Some(tokens) = penalty_tokens {
                    penalty_token_histories[i] = Some(tokens.clone());
                }
            }
        });

        prefill_params[..prefill_groups.len()].copy_from_slice(&prefill_groups);
        let sample_slot = &mut self.sample_slots[batch_slot];
        sample_slot.replace(insns.iter().enumerate().filter_map(|(i, insn)| match insn {
            BatchInstruction::Token { prefill: false, .. } | BatchInstruction::Continue { .. } => {
                Some(i as u32)
            }
            _ => None,
        }))?;
        debug_assert_eq!(sample_slot.logical_map().len(), sample_count);
        self.penalty_token_histories[batch_slot].clear();
        self.penalty_token_histories[batch_slot].extend(penalty_token_histories);

        // Clear frequencies for old slots. Sample-slot event synchronization
        // above may have left a different stage/rank context current.
        let ctx = &mut self.pipeline.stages[0].context;
        ctx[0].set_current()?;

        for p in clear_frequencies {
            ctx[0]
                .tensors
                .frequencies
                .get(p as usize)
                .clear(&ctx[0].param_stream)?;
        }

        for (stage_idx, stage) in self.pipeline.stages.iter_mut().enumerate() {
            for (rank, ctx) in stage.context.iter_mut().enumerate() {
                ctx.set_current()?;

                let p = prefill_groups.len();

                ctx.tensors.params_in[batch_slot]
                    .slice(..n)
                    .write(&ctx.param_stream, &params[..n])?;

                ctx.tensors.prefill_params_in[batch_slot]
                    .slice(..p)
                    .write(&ctx.param_stream, &prefill_params[..p])?;

                ctx.param_stream.record_event(&ctx.params_ready)?;

                // Keep the sampled-slot table on the context's main stream.
                // A retiring sparse scatter that reads this same circular
                // device slot is already ahead of this HtoD, while all later
                // forward/output work is naturally behind it.
                sample_slot.upload(
                    stage_idx,
                    rank,
                    &ctx.tensors.sample_slots[batch_slot],
                    ctx.main_stream(),
                )?;
            }
        }

        let prefill_max_cache_len = {
            let mut seen = std::collections::HashSet::new();
            prefill_groups
                .iter()
                .filter(|p| seen.insert(p.slot))
                .map(|p| p.position as usize + p.decode_len())
                .max()
                .unwrap_or(0)
        };

        // Dense rows the MLA prefill GEMM materializes: the first (max-position)
        // instruction of each distinct slot contributes its full history; this
        // mirrors the kernels' representative-per-slot packing (`mla_dense_base`).
        let prefill_dense_total = {
            let mut seen = std::collections::HashSet::new();
            prefill_groups
                .iter()
                .filter(|p| seen.insert(p.slot))
                .map(|p| p.position as usize + p.decode_len())
                .sum::<usize>()
        };
        let (prefill_single_slot_contiguous, prefill_final) =
            fp8_fa3_prompt_layout(insns, max_attn);

        self.batch_queue.push_back(BatchInfo {
            size: n,
            all_continue,
            max_sample,
            sample_count,
            compact_sampled_rows: false,
            output_source_rows: 0,
            output_pre_normalized: false,
            max_attn,
            prefill_groups: prefill_groups.len(),
            prefill_max_cache_len,
            prefill_dense_total,
            prefill_single_slot_contiguous,
            prefill_final,
            batch_slot,
            public_submission,
            relay_tokens: false,
            prev_slot: self.last_real_slot,
            mla_split_profile: mla_profile,
        });
        self.real_in_flight += 1;
        self.last_real_slot = batch_slot;

        Ok(())
    }

    /// Copy the staged hidden state coming from a previous pipe stage
    /// `hidden_state_in` to the working copy in `hidden_state`, `n` indicates
    /// the batch size used in the hidden state.
    fn hidden_state_in_to_hidden_state(&mut self, stage: usize, n: usize) -> Result<()> {
        if self.pipeline_depth() == 1 {
            return Ok(());
        }

        let ctx = &mut self.pipeline.stages[stage].context[0];

        ctx.main_stream().wait_event(&ctx.hs_in_ready)?;

        ctx.tensors
            .hidden_state_in
            .slice(..n)
            .copy_to(&ctx.tensors.hidden_state.slice(..n), ctx.main_stream())?;

        ctx.main_stream().record_event(&ctx.ready_for_hs_in)?;
        Ok(())
    }

    /// Copy the working hidden state into `hidden_state_out` to be then copied to the next pipe
    /// stage (device), `n` indicates the batch size used in the hidden state.
    fn hidden_state_to_hidden_state_out(&mut self, stage: usize, n: usize) -> Result<()> {
        if self.pipeline_depth() == 1 {
            return Ok(());
        }

        let ctx = &mut self.pipeline.stages[stage].context[0];

        ctx.main_stream().wait_event(&ctx.ready_for_hs_out)?;

        // Copy hidden state to output buffer
        ctx.tensors
            .hidden_state
            .slice(..n)
            .copy_to(&ctx.tensors.hidden_state_out.slice(..n), ctx.main_stream())?;

        ctx.main_stream().record_event(&ctx.hs_out_ready)?;

        Ok(())
    }

    fn compact_sampled_output_rows(&mut self, batch: BatchInfo) -> Result<()> {
        if batch.sample_count == batch.max_sample {
            return Ok(());
        }

        let sample_slots = self.sample_slots[batch.batch_slot].logical_map();
        debug_assert_eq!(sample_slots.len(), batch.sample_count);

        let stage_idx = self.pipeline.output_stage_idx;
        for ctx in self.pipeline.stages[stage_idx].context.iter_mut() {
            ctx.set_current()?;
            copy_sampled_output_rows_to_scratch(
                &ctx.tensors.hidden_state,
                &ctx.tensors.hidden_state_b,
                &ctx.tensors.params[batch.batch_slot],
                &ctx.tensors.compact_hidden_state,
                &ctx.tensors.compact_hidden_state_b,
                &ctx.tensors.compact_params,
                sample_slots,
                ctx.main_stream(),
            )?;
        }

        Ok(())
    }

    fn wait_results(&mut self) -> Result<()> {
        self.assert_full_pending_queue();

        let mut sampled_batch = self.batch_queue[0];

        let n_sampled = sampled_batch.max_sample;

        if n_sampled == 0 {
            // No results are expected
            return Ok(());
        }
        if cpu_output_enabled() {
            let output_stage_idx = self.pipeline.output_stage_idx;
            let ctx = &self.pipeline.stages[output_stage_idx].context;
            ctx[0].set_current()?;
            ctx[0]
                .output_stream()
                .wait_event(&ctx[0].ready_for_output)?;
            if self.pipeline_depth() == 1 {
                ctx[0].main_stream().record_event(&ctx[0].hs_out_ready)?;
            }
            for output_stage in &mut self.pipeline.output_stage {
                output_stage.set_penalty_token_histories(
                    &self.penalty_token_histories[sampled_batch.batch_slot],
                );
                output_stage.forward(ctx, sampled_batch)?;
            }
            ctx[0].output_stream().record_event(&ctx[0].output_ready)?;
            return Ok(());
        }

        // Copy the hidden state from input buffer to the compute tensor
        self.hidden_state_in_to_hidden_state(0, n_sampled)?;

        let output_stage_idx = self.pipeline.output_stage_idx;
        {
            let ctx = &self.pipeline.stages[output_stage_idx].context;
            ctx[0].set_current()?;
            ctx[0].main_stream().wait_event(&ctx[0].ready_for_output)?;
        }

        // A mixed FP8 producer may defer a small continuation prefix even
        // though its full prompt/decode matrix exceeds the peer row cap. Resolve
        // the output norm on the original rows before a sparse gather loses the
        // persistent peer-pointer geometry.
        {
            let ctx = &self.pipeline.stages[output_stage_idx].context;
            for output_stage in &mut self.pipeline.output_stage {
                sampled_batch.output_pre_normalized |=
                    output_stage.prepare_sampled_output(ctx, sampled_batch)?;
            }
        }
        self.compact_sampled_output_rows(sampled_batch)?;

        let output_batch = sampled_batch.sampled_output_view();

        let ctx = &self.pipeline.stages[output_stage_idx].context;

        for output_stage in &mut self.pipeline.output_stage {
            output_stage.forward(ctx, output_batch)?;
        }

        ctx[0].set_current()?;

        ctx[0].main_stream().record_event(&ctx[0].output_ready)?;

        ctx[0].output_stream().wait_event(&ctx[0].output_ready)?;

        let ctx = &self.pipeline.stages[output_stage_idx].context;
        ctx[0].set_current()?;

        ctx[0]
            .tensors
            .tokens
            .read(ctx[0].output_stream(), &mut self.tokens[..n_sampled])?;

        ctx[0]
            .output_stream()
            .record_event(&ctx[0].ready_for_output)?;

        Ok(())
    }

    fn do_forward(&mut self, has_retiring_submission: bool) -> Result<()> {
        assert_eq!(self.queue_state, CudaQueueState::PipelineFull);
        if !has_retiring_submission {
            assert_eq!(self.pipeline_depth(), 1, "queue refill is PP1-only");
        }
        assert_eq!(
            self.batch_queue.len(),
            self.pipeline_depth() + usize::from(has_retiring_submission)
        );

        for i in (0..self.pipeline_depth()).rev() {
            let batch_info = self.batch_queue[self.batch_queue.len() - 1 - i];

            if batch_info.size == 0 {
                continue;
            }

            // Copy the hidden state from input tensor to the compute tensor
            if i != 0 {
                self.hidden_state_in_to_hidden_state(i, batch_info.size)?;
            }

            self.pipeline.stages[i].forward(batch_info)?;

            self.hidden_state_to_hidden_state_out(i, batch_info.size)?;
        }

        Ok(())
    }

    fn get_results(&mut self, dst: &mut [u32]) -> Result<(usize, bool)> {
        let sampled_batch = self
            .batch_queue
            .pop_front()
            .expect("a pending pipeline slot must exist to retire");

        let n_sampled = sampled_batch.max_sample;

        if sampled_batch.size > 0 {
            self.real_in_flight = self.real_in_flight.saturating_sub(1);
        }
        if n_sampled == 0 {
            return Ok((0, sampled_batch.public_submission));
        }

        let output_stage_idx = self.pipeline.output_stage_idx;
        let ctx = &self.pipeline.stages[output_stage_idx].context;

        if cpu_output_enabled() {
            let mut handled = false;
            for output_stage in &mut self.pipeline.output_stage {
                output_stage.set_penalty_token_histories(
                    &self.penalty_token_histories[sampled_batch.batch_slot],
                );
                handled |= output_stage.finish_output(ctx, sampled_batch, &mut self.tokens)?;
            }
            if handled {
                ctx[0]
                    .output_stream()
                    .record_event(&ctx[0].ready_for_output)?;
                dst.copy_from_slice(&self.tokens[..dst.len()]);
                return Ok((n_sampled, sampled_batch.public_submission));
            }
        }

        ctx[0].output_stream().sync()?;

        dst.copy_from_slice(&self.tokens[..dst.len()]);

        Ok((n_sampled, sampled_batch.public_submission))
    }

    fn collect_retired_result(&mut self) -> Result<()> {
        let mut buffer = self
            .result_buffers
            .pop()
            .expect("public retirement buffering is bounded by pipeline depth");
        debug_assert_eq!(buffer.len(), self.tokens.len());
        let (sampled, public_submission) = self.get_results(&mut buffer)?;
        if public_submission {
            buffer.truncate(sampled);
            self.completed_public_results.push_back(buffer);
        } else {
            self.result_buffers.push(buffer);
        }
        Ok(())
    }

    fn publish_retired_result(&mut self, dst: &mut [u32]) -> Result<usize> {
        if self.initial_public_returns > 0 {
            self.initial_public_returns -= 1;
            debug_assert!(self.completed_public_results.is_empty());
            return Ok(0);
        }

        let mut result = self
            .completed_public_results
            .pop_front()
            .expect("one public submission must retire per public call");
        if result.len() > dst.len() {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "retiring sample extent {} exceeds caller buffer {}",
                result.len(),
                dst.len()
            )));
        }
        let sampled = result.len();
        dst[..sampled].copy_from_slice(&result);
        result.resize(self.tokens.len(), 0);
        self.result_buffers.push(result);
        Ok(sampled)
    }

    fn retire_pending_result_pp1(&mut self, dst: &mut [u32]) -> Result<usize> {
        assert_eq!(self.pipeline_depth(), 1);
        if self.queue_state != CudaQueueState::PipelineFull {
            return Err(InfireError::InvalidExecutionConfig(
                "retire_pending_result requires one pending PP1 submission".to_string(),
            ));
        }
        self.assert_full_pending_queue();
        assert!(self.completed_public_results.is_empty());

        let pending_extent = self.batch_queue.front().unwrap().max_sample;
        if pending_extent > dst.len() {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "retiring sample extent {pending_extent} exceeds caller buffer {}",
                dst.len()
            )));
        }

        // Unlike an empty public `do_forward`, this finishes and removes the
        // sole pending result without staging a params slot or launching another
        // pipeline batch. The next real submission refills the PP1 queue.
        self.wait_results()?;
        self.collect_retired_result()?;
        let sampled = self.publish_retired_result(dst)?;
        assert_eq!(sampled, pending_extent);
        self.queue_state = CudaQueueState::Pp1PreRetired;
        self.assert_queue_state();
        Ok(sampled)
    }

    /// Copy the hidden state to the next device in the pipe
    fn copy_hidden_state_to_next_device(&mut self) -> Result<()> {
        let pipeline_depth = self.pipeline_depth();

        for i in 0..pipeline_depth {
            let batch_info = self.batch_queue[self.batch_queue.len() - 1 - i];

            let p = batch_info.size;

            if p == 0 {
                continue;
            }

            if cpu_output_enabled() && i + 1 == pipeline_depth {
                continue;
            }

            if let Ok([this, next]) = self
                .pipeline
                .stages
                .get_disjoint_mut([i, (i + 1) % pipeline_depth])
            {
                let this = &mut this.context[0];
                let next = &mut next.context[0];

                next.hs_stream.wait_event(&next.ready_for_hs_in)?;
                next.hs_stream.wait_event(&this.hs_out_ready)?;

                this.tensors
                    .hidden_state_out
                    .slice(..p)
                    .copy_to(&next.tensors.hidden_state_in.slice(..p), &next.hs_stream)?;

                next.hs_stream.record_event(&next.hs_in_ready)?;

                this.output_stream().wait_event(&next.hs_in_ready)?;

                this.output_stream().record_event(&this.ready_for_hs_out)?;
            }
        }

        Ok(())
    }

    fn forward(&mut self, new_batch: &[BatchInstruction], tokens_out: &mut [u32]) -> Result<usize> {
        if self.queue_state == CudaQueueState::Pp1PreRetired {
            self.assert_queue_state();
            assert!(self.completed_public_results.is_empty());

            // `retire_pending_result` already synchronized and removed the only
            // PP1 predecessor. Refill the pipeline with this public submission
            // and launch it, without manufacturing an empty entry to collect.
            self.submit_batch(new_batch, true)?;
            self.queue_state = CudaQueueState::PipelineFull;
            self.assert_full_pending_queue();
            self.do_forward(false)?;
            return Ok(0);
        }

        // PP>1 Continue rows carry validated, complete host-owned lineage, not
        // a dependency on the most recent device params/token table. Advance
        // them like independent Token batches instead of draining every other
        // cohort. Per-stage streams and hidden-state/parameter ownership events
        // still order cache writes and buffer reuse; the public FIFO still
        // retires exactly the submission delayed by pipeline_depth() calls.
        self.copy_hidden_state_to_next_device()?;
        self.wait_results()?;
        self.submit_batch(new_batch, true)?;
        self.do_forward(true)?;
        self.collect_retired_result()?;
        self.publish_retired_result(tokens_out)
    }
}

impl<A: Architecture + CudaLoader, C: GpuDTypeSupport> ModelExecutor for CudaExecutor<A, C> {
    fn supports_explicit_continuation_state(&self) -> bool {
        self.pipeline_depth() > 1
    }

    fn set_continuation_state(&mut self, states: &[ContinuationState]) -> Result<()> {
        if self.pipeline_depth() == 1 {
            // PP1 does not advertise or need the side channel; preserve its
            // direct device-table fast path for callers that probe incorrectly.
            return Ok(());
        }
        if self.continuation_states_pending || self.continuation_states_active {
            return Err(InfireError::InvalidExecutionConfig(
                "stale explicit continuation side channel was not consumed".to_string(),
            ));
        }
        if states.len() > self.continuation_states.capacity() {
            return Err(InfireError::InvalidExecutionConfig(format!(
                "explicit continuation state count {} exceeds executor batch capacity {}",
                states.len(),
                self.continuation_states.capacity()
            )));
        }

        self.continuation_states.clear();
        self.continuation_states.extend_from_slice(states);
        self.continuation_states_pending = true;
        Ok(())
    }

    fn retire_pending_result(&mut self, dst: &mut [u32]) -> Result<Option<usize>> {
        if self.pipeline_depth() != 1 {
            return Ok(None);
        }
        self.retire_pending_result_pp1(dst).map(Some)
    }

    fn do_forward(
        &mut self,
        new_batch: &[BatchInstruction],
        prev_result: &mut [u32],
    ) -> Result<usize> {
        let side_channel_set = std::mem::replace(&mut self.continuation_states_pending, false);
        if self.pipeline_depth() > 1 {
            if let Err(error) =
                validate_continuation_states(new_batch, &self.continuation_states, side_channel_set)
            {
                self.continuation_states.clear();
                return Err(error);
            }
            self.continuation_states_active = side_channel_set;
        } else {
            debug_assert!(!self.continuation_states_active);
            self.continuation_states.clear();
        }

        // Keep the already-consumed states active for this exact public batch,
        // then clear them whether submission succeeds or fails. PP>1 never
        // borrows another in-flight cohort's params or token table.
        let result = self.forward(new_batch, prev_result);
        self.continuation_states_active = false;
        self.continuation_states.clear();
        result
    }

    fn is_eos(&self, token: u32) -> bool {
        self.cfg.is_eos(token)
    }

    fn max_task_pages(&self) -> usize {
        self.cfg.max_position_embeddings.div_ceil(TOKENS_PER_PAGE)
    }

    fn max_task_tokens(&self) -> usize {
        self.cfg.max_position_embeddings
    }

    fn pipeline_depth(&self) -> usize {
        self.pipeline.stages.len()
    }

    fn max_batch_sz(&self) -> usize {
        self.params.len()
    }

    fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
        self.cache_manager.reserve_slot()
    }

    fn reserve_page(&mut self, position: usize) -> Option<KVCachePage> {
        assert_eq!(position % TOKENS_PER_PAGE, 0);

        let alignment = A::cache_page_alignment(&self.cfg, position);

        self.cache_manager.reserve_page_with_alignment(alignment)
    }

    /// Exposes page-strided FP8 KV arenas for Mooncake transfers.
    #[cfg(feature = "disagg-pd")]
    fn cache_arenas(&self) -> Result<Vec<KVCacheArena>> {
        // Each stage allocates ceil(total_layers / PP) layer slots per physical
        // page. The early PP2 stage has one unused slot for a 61-layer model;
        // ranks store the replicated latent at their stage-local layer offset.
        let kimi = self.cfg.kimik2_specific.as_ref().ok_or_else(|| {
            InfireError::InvalidExecutionConfig("Kimi MLA cache dimensions are missing".to_string())
        })?;
        let page_bytes = TOKENS_PER_PAGE
            * self.cfg.num_hidden_layers.div_ceil(self.pipeline_depth())
            * (kimi.kv_lora_rank + kimi.qk_rope_head_dim);
        let page_count = self.cache_manager.total_pages();
        let mut arenas = Vec::new();
        for stage in &self.pipeline.stages {
            for ctx in &stage.context {
                let cache = &ctx.tensors.cache.key_cache_raw;
                let length = cache.shape()[0];
                if page_count == 0 || length != page_count * page_bytes {
                    return Err(InfireError::InvalidExecutionConfig(
                        "Kimi FP8 cache allocation does not match the pipeline-stage page stride"
                            .to_string(),
                    ));
                }
                arenas.push(KVCacheArena {
                    rank: ctx.ordinal(),
                    address: cache.device_ptr(),
                    length,
                    page_bytes,
                });
            }
        }
        Ok(arenas)
    }

    /// Fences source GPU cache writes before Mooncake reads exported pages.
    #[cfg(feature = "disagg-pd")]
    fn synchronize_cache_writes(&self) -> Result<()> {
        // Prefill can scatter cache rows on several streams and ranks. A
        // context sync on each device is the host-side producer fence before
        // Mooncake submits any RDMA reads of those cache allocations.
        self.sync()
    }

    /// Rejects decode devices lacking native RDMA write visibility.
    #[cfg(feature = "disagg-pd")]
    fn validate_cache_import_visibility(&self) -> Result<()> {
        if self.pipeline_depth() != 1 {
            return Err(InfireError::InvalidExecutionConfig(
                "disaggregated KV import requires PP1 Kimi FP8 cache".to_string(),
            ));
        }
        for stage in &self.pipeline.stages {
            for ctx in &stage.context {
                if ctx.device().gpudirect_rdma_writes_ordering()? < 100 {
                    return Err(InfireError::InvalidExecutionConfig(format!(
                        "GPU {} requires native GPUDirect RDMA owner write ordering for disaggregated KV import",
                        ctx.ordinal(),
                    )));
                }
            }
        }
        Ok(())
    }

    /// Installs imported physical pages before decode can read their KV.
    #[cfg(feature = "disagg-pd")]
    fn install_cache_pages(&mut self, slot: u16, pages: &[usize]) -> Result<()> {
        if self.pipeline_depth() != 1 {
            return Err(InfireError::InvalidExecutionConfig(
                "imported KV pages require PP1 Kimi FP8 cache".to_string(),
            ));
        }
        let slot = usize::from(slot);
        let alloc_map = &self.pipeline.stages[0].context[0].tensors.alloc_map;
        if slot >= alloc_map.shape()[0] || pages.len() > alloc_map.shape()[1] {
            return Err(InfireError::InvalidExecutionConfig(
                "imported KV pages exceed the allocation map".to_string(),
            ));
        }
        if self.cache_imports[slot].is_none() {
            let complete = self.pipeline.stages[0]
                .context
                .iter()
                .map(|ctx| ctx.new_event().map_err(Into::into))
                .collect::<Result<Vec<_>>>()?
                .into_boxed_slice();
            self.cache_imports[slot] = Some(CachePageImport {
                values: zeroed_slice(pages.len()),
                complete,
                pending: false,
            });
        }
        let upload = self.cache_imports[slot]
            .as_mut()
            .expect("cache import initialized above");
        upload.wait_for_reuse()?;
        if upload.values.len() < pages.len() {
            upload.values = zeroed_slice(pages.len());
        }
        for (index, &page) in pages.iter().enumerate() {
            if page >= self.cache_manager.total_pages() {
                return Err(InfireError::InvalidExecutionConfig(format!(
                    "imported KV page {page} is outside the cache arena",
                )));
            }
            upload.values[index] = page.try_into().map_err(|_| {
                InfireError::InvalidExecutionConfig(format!(
                    "imported KV page {page} does not fit the allocation map",
                ))
            })?;
        }
        let submitted = (|| -> Result<()> {
            for (ctx, complete) in self.pipeline.stages[0].context.iter().zip(&upload.complete) {
                ctx.set_current()?;
                let row = ctx.tensors.alloc_map.get(slot);
                row.write(ctx.main_stream(), &upload.values[..pages.len()])?;
                // The next decode launch on this same stream follows the upload.
                ctx.main_stream().record_event(complete)?;
            }
            Ok(())
        })();
        if let Err(error) = submitted {
            // A failed rank may already have queued a DMA. Keep the pinned
            // source alive until every device is drained before the slot drops.
            if let Err(sync_error) = self.sync() {
                eprintln!("cannot drain failed CUDA cache import: {sync_error}");
                std::process::abort();
            }
            return Err(error);
        }
        self.cache_imports[slot]
            .as_mut()
            .expect("cache import still initialized after upload")
            .pending = true;
        Ok(())
    }

    fn pages_required(&self, position: usize, prompt_len: usize) -> usize {
        A::cache_pages_required(&self.cfg, position, prompt_len)
    }

    fn availabe_pages(&self) -> usize {
        self.cache_manager.pages_avalable()
    }

    fn total_pages(&self) -> usize {
        self.cache_manager.total_pages()
    }
}
