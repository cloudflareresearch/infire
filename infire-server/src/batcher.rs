use std::cell::Cell;
#[cfg(feature = "disagg-pd")]
use std::collections::HashMap;
use std::collections::VecDeque;
use std::iter::repeat_with;
use std::rc::Rc;
use std::time::{Duration, Instant};

use foundations::{BootstrapError, BootstrapResult};
use infire::{
    BatchInstruction, ContinuationState, KVCachePage, KVCacheSlot, ModelExecutor, TOKENS_PER_PAGE,
};
#[cfg(feature = "disagg-pd")]
use infire::{FP8_FA3_MIN_CONTEXT, KVCacheArena};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{Receiver, UnboundedSender};

#[cfg(feature = "disagg-pd")]
use crate::disaggregated::{CacheLayout, ExportedPrefill, PendingDestination, PendingKvExport};
#[cfg(feature = "disagg-pd")]
use crate::mooncake::MooncakeTransferManager;
use crate::service::{BatcherCommand, InfireTask};

const PREFILL_PAGE_HEADROOM: usize = 16;

/// Account for a request's future KV growth without allocating physical pages.
/// The lease follows TaskParams through prefill, decode, and reconstruction, and
/// is released on every completion/cancellation/error drop path.
struct PageReservation {
    pages: usize,
    reserved: Rc<Cell<usize>>,
}

impl Drop for PageReservation {
    fn drop(&mut self) {
        self.reserved.set(
            self.reserved
                .get()
                .checked_sub(self.pages)
                .expect("KV admission reservation underflow"),
        );
    }
}

struct PageBudget {
    capacity: usize,
    reserved: Rc<Cell<usize>>,
}

impl PageBudget {
    fn new(total_pages: usize) -> Self {
        Self {
            capacity: if total_pages > PREFILL_PAGE_HEADROOM {
                total_pages - PREFILL_PAGE_HEADROOM
            } else {
                total_pages
            },
            reserved: Rc::new(Cell::new(0)),
        }
    }

    fn reserve(&self, pages: usize) -> Option<PageReservation> {
        // An individually oversized request must still be able to enter an
        // otherwise idle executor. It retains the existing best-effort cache
        // behavior instead of permanently blocking the admission queue.
        let pages = pages.min(self.capacity);
        let reserved = self.reserved.get().checked_add(pages)?;
        if reserved > self.capacity {
            return None;
        }
        self.reserved.set(reserved);
        Some(PageReservation {
            pages,
            reserved: self.reserved.clone(),
        })
    }
}

#[derive(Default)]
struct BatcherCounters {
    admitted: u64,
    admission_deferrals: u64,
    evictions: u64,
    prefill_tokens: u64,
    replay_tokens: u64,
    decode_rows: u64,
    pure_decode_batches: u64,
    mixed_batches: u64,
    prefill_batches: u64,
    empty_batches: u64,
    peak_used_pages: usize,
}

struct BatcherDiagnostics {
    counters: BatcherCounters,
    last_report: Instant,
}

impl BatcherDiagnostics {
    fn new() -> Self {
        Self {
            counters: BatcherCounters::default(),
            last_report: Instant::now(),
        }
    }
}

// Keep scheduler access private while storing PD code with its protocol.
#[cfg(feature = "disagg-pd")]
#[path = "disaggregated/kv_transfer.rs"]
mod kv_transfer;

pub(crate) struct TaskParams {
    response_sender: UnboundedSender<u32>,
    rng: ChaCha20Rng,
    temperature: f32,

    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    frequency_penalty: Option<f32>,

    top_k: u32,
    top_p: f32,
    tokens_left: usize,
    ignore_eos: bool,

    pos: u32,
    cache_slot: KVCacheSlot,
    page_map: Vec<KVCachePage>,
    // Physical pages are dropped before the admission lease.
    _page_reservation: Option<PageReservation>,

    processed_tokens: Vec<u32>,
    replay_tokens_left: usize,
}
impl TaskParams {
    fn use_penalties(&self) -> bool {
        self.presence_penalty.is_some()
            || self.repetition_penalty.is_some()
            || self.frequency_penalty.is_some()
    }

    fn continuation_state(&self, submitted_batch_row: usize) -> ContinuationState {
        ContinuationState {
            submitted_batch_row,
            latest_token: *self
                .processed_tokens
                .last()
                .expect("a Continue task must own its latest sampled token"),
            position: self.pos,
            cache_slot: self.cache_slot.slot(),
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            use_penalties: self.use_penalties(),
        }
    }

    fn into_replay_prefill(mut self) -> PrefillTask {
        let processed = std::mem::take(&mut self.processed_tokens);
        self.replay_tokens_left = processed.len();
        self.pos = 0;
        self.page_map.clear();
        self.processed_tokens = Vec::with_capacity(processed.len());
        PrefillTask {
            prompt: processed.into(),
            params: self,
            #[cfg(feature = "disagg-pd")]
            pending_kv_export: None,
        }
    }
}

struct PrefillTask {
    prompt: VecDeque<u32>,
    params: TaskParams,
    #[cfg(feature = "disagg-pd")]
    pending_kv_export: Option<PendingKvExport>,
}

impl PrefillTask {
    fn reset_for_replay(&mut self) {
        self.params.replay_tokens_left += self.params.processed_tokens.len();
        self.params.pos = 0;
        self.prompt = self
            .params
            .processed_tokens
            .drain(..)
            .chain(self.prompt.drain(..))
            .collect();
        self.params.page_map.clear();
    }

    #[cfg(feature = "disagg-pd")]
    fn short_direct_export(&self) -> bool {
        self.pending_kv_export.is_some()
            && self.params.pos as usize + self.prompt.len() < FP8_FA3_MIN_CONTEXT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingSample {
    generation: u64,
    slot: u32,
}

struct DecodeTask {
    eos_reached: bool,
    pending_sample: Option<PendingSample>,
    slot: u32,
    params: TaskParams,
    #[cfg(feature = "disagg-pd")]
    pending_kv_export: Option<PendingKvExport>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmissionRecord {
    /// Executor pipeline slots that exist before the first Batcher submission.
    InitialEmpty,
    /// A real outer-iteration submission, which may own pending task samples.
    Real { id: u64, sampled: usize },
}

impl SubmissionRecord {
    fn sampled(self) -> usize {
        match self {
            Self::InitialEmpty => 0,
            Self::Real { sampled, .. } => sampled,
        }
    }
}

struct Pipe {
    /// Currently running decode tasks
    decode_tasks: Vec<DecodeTask>,
}

#[cfg(feature = "disagg-pd")]
enum Wakeup {
    /// Result of `receiver.recv()` on the new-work queue (Generate,
    /// AdmitPrefill, PrepareDecode). `None` means its senders disconnected.
    AdmissionChannel(Option<BatcherCommand>),
    /// Result of `control.recv()` on the PD handoff queue (destination,
    /// transfer completion, decode start/cancel). This queue stays available
    /// while new admissions are blocked; `None` means its senders disconnected.
    ControlChannel(Option<BatcherCommand>),
    /// One-second idle timer while destinations or exports are pending;
    /// return to `forward()` to check for expired or abandoned work.
    CleanupTick,
}

#[cfg(feature = "disagg-pd")]
/// Transfer resources and handoff state; scheduler channels remain on `Batcher`.
struct DisaggState {
    /// Mooncake worker registering and transferring local KV arenas.
    transfer_manager: MooncakeTransferManager,
    /// Rank-local KV allocations shared with Mooncake and destination mapping.
    kv_cache_arenas: Vec<KVCacheArena>,
    /// Local KV format used to validate peer destination descriptors.
    cache_layout: CacheLayout,
    /// Keep completed short FP8 prompts on single-slot direct-attention batches.
    prefer_short_direct: bool,
    /// Completed prefills retaining source pages until transfer settles.
    exported_prefills: HashMap<String, ExportedPrefill>,
    /// Destinations waiting for their prefill export to finish.
    pending_destinations: HashMap<String, PendingDestination>,
    /// Decodes retaining reserved pages until transfer receipt arrives.
    decode_sessions: HashMap<String, TaskParams>,
}

#[cfg(feature = "disagg-pd")]
impl DisaggState {
    fn new(
        transfer_manager: MooncakeTransferManager,
        cache_layout: CacheLayout,
        kv_cache_arenas: Vec<KVCacheArena>,
        prefer_short_direct: bool,
    ) -> Self {
        Self {
            transfer_manager,
            kv_cache_arenas,
            cache_layout,
            prefer_short_direct,
            exported_prefills: HashMap::new(),
            pending_destinations: HashMap::new(),
            decode_sessions: HashMap::new(),
        }
    }
}

pub struct Batcher {
    #[cfg(feature = "disagg-pd")]
    disagg: Option<DisaggState>,

    pipe: Box<[Pipe]>,
    /// Any outstanding prefill task in the queue
    prefill_tasks: VecDeque<PrefillTask>,

    #[cfg(feature = "disagg-pd")]
    /// At most one channel's capacity of skipped admissions can be retained;
    /// further requests stay in the bounded receiver and backpressure senders.
    deferred_admissions: VecDeque<BatcherCommand>,
    #[cfg(feature = "disagg-pd")]
    control: Option<(Receiver<BatcherCommand>, tokio::runtime::Handle)>,
    /// Inner buffer for batch instructions
    batch: Vec<BatchInstruction>,
    /// Complete host-owned state for every Continue row in `batch`. Supporting
    /// executors consume this submission-scoped side channel exactly once. The
    /// capacity is reserved once so decode scheduling performs no allocation.
    continuation_states: Vec<ContinuationState>,
    supports_explicit_continuation_state: bool,
    /// Inner buffer for output tokens
    out_toks: Vec<u32>,
    /// Executor submissions awaiting retirement, including initialized empty
    /// pipeline slots. A task consumes a returned output only when its pending
    /// generation matches a retiring real submission. A direct pre-retirement
    /// removes exactly one record before the next real submission is built.
    generation_queue: VecDeque<SubmissionRecord>,
    next_generation: u64,
    forward_iter: usize,
    separate_prefill_jobs: bool,
    page_budget: Option<PageBudget>,
    /// At most one FIFO head has been received but cannot yet claim KV budget.
    deferred_task: Option<InfireTask>,
    diagnostics: Option<BatcherDiagnostics>,
    total: usize,
    /// Model context must outlive the Mooncake manager and KV page guards.
    executor: Box<dyn ModelExecutor>,
}

impl Batcher {
    pub fn new(executor: Box<dyn ModelExecutor>, separate_prefill_jobs: bool) -> Self {
        Self::new_with_admission(
            executor,
            separate_prefill_jobs,
            std::env::var("INFIRE_KV_ADMISSION").as_deref() == Ok("1"),
        )
    }

    fn new_with_admission(
        executor: Box<dyn ModelExecutor>,
        separate_prefill_jobs: bool,
        kv_admission: bool,
    ) -> Self {
        let batch_sz = executor.max_batch_sz();
        let page_budget = kv_admission.then(|| PageBudget::new(executor.total_pages()));
        let diagnostics = (std::env::var("INFIRE_DECODE_DIAGNOSTICS").as_deref() == Ok("1"))
            .then(BatcherDiagnostics::new);
        let pipeline_depth = executor.pipeline_depth();
        assert!(
            pipeline_depth > 0,
            "executor pipeline depth must be positive"
        );
        let supports_explicit_continuation_state = executor.supports_explicit_continuation_state();

        Batcher {
            #[cfg(feature = "disagg-pd")]
            disagg: None,
            pipe: Vec::from_iter(
                repeat_with(|| Pipe {
                    decode_tasks: Vec::with_capacity(16),
                })
                .take(pipeline_depth),
            )
            .into(),

            prefill_tasks: VecDeque::with_capacity(16),
            #[cfg(feature = "disagg-pd")]
            deferred_admissions: VecDeque::new(),
            #[cfg(feature = "disagg-pd")]
            control: None,

            batch: Vec::with_capacity(batch_sz),
            continuation_states: if supports_explicit_continuation_state {
                Vec::with_capacity(batch_sz)
            } else {
                Vec::new()
            },
            supports_explicit_continuation_state,
            out_toks: vec![0; batch_sz],
            generation_queue: VecDeque::from_iter(
                repeat_with(|| SubmissionRecord::InitialEmpty).take(pipeline_depth),
            ),
            next_generation: 0,

            forward_iter: 0,
            separate_prefill_jobs,
            page_budget,
            deferred_task: None,
            diagnostics,
            total: 0,
            executor,
        }
    }

    fn report_diagnostics(&mut self, force: bool) {
        let Some(diagnostics) = &mut self.diagnostics else {
            return;
        };
        if !force && diagnostics.last_report.elapsed() < Duration::from_secs(2) {
            return;
        }
        diagnostics.last_report = Instant::now();
        let counters = &diagnostics.counters;
        let reserved_pages = self.page_budget.as_ref().map_or(0, |b| b.reserved.get());
        let decode_tasks: usize = self.pipe.iter().map(|p| p.decode_tasks.len()).sum();
        println!(
            "infire_batcher_stats admitted={} retired={} admission_deferrals={} evictions={} prefill_tokens={} replay_tokens={} decode_rows={} pure_decode_batches={} mixed_batches={} prefill_batches={} empty_batches={} peak_used_pages={} used_pages={} reserved_pages={} decode_tasks={} prefill_tasks={}",
            counters.admitted,
            self.total,
            counters.admission_deferrals,
            counters.evictions,
            counters.prefill_tokens,
            counters.replay_tokens,
            counters.decode_rows,
            counters.pure_decode_batches,
            counters.mixed_batches,
            counters.prefill_batches,
            counters.empty_batches,
            counters.peak_used_pages,
            self.executor.total_pages() - self.executor.availabe_pages(),
            reserved_pages,
            decode_tasks,
            self.prefill_tasks.len(),
        );
    }

    #[cfg(feature = "disagg-pd")]
    pub fn with_control_channel(
        mut self,
        receiver: Receiver<BatcherCommand>,
        runtime: tokio::runtime::Handle,
    ) -> Self {
        self.control = Some((receiver, runtime));
        self
    }

    fn is_empty(&self) -> bool {
        self.prefill_tasks.is_empty() && self.pipe.iter().all(|p| p.decode_tasks.is_empty())
    }

    #[cfg(feature = "disagg-pd")]
    fn handle_control(&mut self, command: BatcherCommand) {
        match command {
            BatcherCommand::CancelDecode { request_id } => {
                if let Some(disagg) = self.disagg.as_mut() {
                    disagg.decode_sessions.remove(&request_id);
                }
                self.deferred_admissions.retain(|command| {
                    !matches!(command, BatcherCommand::PrepareDecode { request_id: waiting, .. } if waiting == &request_id)
                });
            }
            BatcherCommand::StartDecode {
                request_id,
                receipt,
                reply,
            } => {
                let _ = reply.send(self.start_decode(&request_id, receipt));
            }
            BatcherCommand::AttachPrefillDestination {
                request_id,
                destination,
                reply,
            } => self.attach_prefill_destination(request_id, destination, reply),
            BatcherCommand::KvTransferFinished { request_id, result } => {
                self.finish_kv_transfer(&request_id, result);
            }
            _ => unreachable!("admissions belong on the admission channel"),
        }
    }

    #[cfg(feature = "disagg-pd")]
    fn drain_control(&mut self) {
        // Snapshot depth so sustained control traffic cannot starve GPU work.
        let Some((receiver, _)) = self.control.as_ref() else {
            return;
        };
        let queued = receiver.len();
        for _ in 0..queued {
            let Some((receiver, _)) = self.control.as_mut() else {
                break;
            };
            let Ok(command) = receiver.try_recv() else {
                break;
            };
            self.handle_control(command);
        }
    }

    fn accept_task(
        &mut self,
        receiver: &mut Receiver<BatcherCommand>,
    ) -> BootstrapResult<Option<PrefillTask>> {
        let blocking = self.is_empty();
        if blocking {
            // Flush the last completed cohort before waiting for another request.
            self.report_diagnostics(true);
        }

        #[cfg(feature = "disagg-pd")]
        let mut budget_blocked = false;
        loop {
            let blocking = self.is_empty();
            let cache_slot = self.executor.reserve_slot();
            #[cfg(not(feature = "disagg-pd"))]
            if cache_slot.is_none() {
                return Ok(None);
            }
            #[cfg(feature = "disagg-pd")]
            let deferred_command = cache_slot.as_ref().and_then(|_| {
                if budget_blocked {
                    return None;
                }
                self.deferred_task
                    .take()
                    .map(BatcherCommand::Generate)
                    .or_else(|| self.deferred_admissions.pop_front())
            });
            #[cfg(feature = "disagg-pd")]
            let command = if let Some(command) = deferred_command {
                command
            } else {
                let backlog_full = self.deferred_admissions.len() >= receiver.max_capacity();
                // An idle PD batcher must respond to controls even when all
                // admission capacity is occupied. A pending unstarted transfer
                // also needs periodic wakeups for expiry cleanup.
                #[cfg(feature = "disagg-pd")]
                let command = if blocking {
                    let expiry_pending = self.disagg.as_ref().is_some_and(|disagg| {
                        !disagg.pending_destinations.is_empty()
                            || !disagg.exported_prefills.is_empty()
                    });
                    if let Some((control, runtime)) = &mut self.control {
                        let wakeup = runtime.block_on(async {
                            tokio::select! {
                                command = control.recv() => Wakeup::ControlChannel(command),
                                command = receiver.recv(), if !backlog_full => Wakeup::AdmissionChannel(command),
                                _ = async {
                                    if expiry_pending {
                                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                                    } else {
                                        std::future::pending::<()>().await;
                                    }
                                } => Wakeup::CleanupTick,
                            }
                        });
                        match wakeup {
                            Wakeup::ControlChannel(Some(command)) => {
                                self.handle_control(command);
                                budget_blocked = false;
                                continue;
                            }
                            Wakeup::ControlChannel(None) => {
                                return Err(BootstrapError::msg("Control sender disconnected"));
                            }
                            Wakeup::AdmissionChannel(Some(command)) => command,
                            Wakeup::AdmissionChannel(None) => {
                                return Err(BootstrapError::msg("Sender disconnected"));
                            }
                            Wakeup::CleanupTick => return Ok(None),
                        }
                    } else if backlog_full {
                        return Ok(None);
                    } else {
                        receiver
                            .blocking_recv()
                            .ok_or(BootstrapError::msg("Sender disconnected"))?
                    }
                } else if backlog_full {
                    return Ok(None);
                } else {
                    match receiver.try_recv() {
                        Ok(command) => command,
                        Err(TryRecvError::Empty) => return Ok(None),
                        Err(TryRecvError::Disconnected) => {
                            Err(BootstrapError::msg("Sender disconnected"))?
                        }
                    }
                };
                command
            };
            #[cfg(not(feature = "disagg-pd"))]
            let command = if let Some(task) = self.deferred_task.take() {
                task
            } else if blocking {
                receiver
                    .blocking_recv()
                    .ok_or(BootstrapError::msg("Sender disconnected"))?
            } else {
                match receiver.try_recv() {
                    Ok(command) => command,
                    Err(TryRecvError::Empty) => return Ok(None),
                    Err(TryRecvError::Disconnected) => {
                        Err(BootstrapError::msg("Sender disconnected"))?
                    }
                }
            };
            let max_ctx_size = self.executor.max_task_tokens();
            #[cfg(not(feature = "disagg-pd"))]
            let task = command;
            #[cfg(feature = "disagg-pd")]
            let task = match command {
                BatcherCommand::Generate(task) => task,
                #[cfg(feature = "disagg-pd")]
                BatcherCommand::AdmitPrefill {
                    request_id,
                    task,
                    reply,
                } => {
                    if reply.is_closed() {
                        continue;
                    }
                    let Some(mut cache_slot) = cache_slot else {
                        self.deferred_admissions
                            .push_back(BatcherCommand::AdmitPrefill {
                                request_id,
                                task,
                                reply,
                            });
                        continue;
                    };
                    if let Some(tokens) =
                        task.prompt
                            .len()
                            .checked_add(task.max_tokens)
                            .filter(|&tokens| {
                                !task.prompt.is_empty()
                                    && task.max_tokens > 0
                                    && tokens <= max_ctx_size
                            })
                    {
                        // Only prompt KV is exported; prefill samples one token.
                        // Keep 16 spare pages for the cold prefill scheduler.
                        let pages = (tokens - task.max_tokens + 1).div_ceil(TOKENS_PER_PAGE) + 16;
                        if pages > self.executor.total_pages() {
                            let _ = reply
                                .send(Err("prefill request exceeds KV page capacity".to_string()));
                            return Ok(None);
                        }
                        if !cache_slot.reserve_capacity(pages) {
                            self.deferred_admissions
                                .push_front(BatcherCommand::AdmitPrefill {
                                    request_id,
                                    task,
                                    reply,
                                });
                            budget_blocked = true;
                            continue;
                        }
                    }
                    if let Some(task) =
                        self.admit_prefill(request_id, task, reply, cache_slot, max_ctx_size)
                    {
                        return Ok(Some(task));
                    }
                    continue;
                }
                #[cfg(feature = "disagg-pd")]
                BatcherCommand::PrepareDecode {
                    request_id,
                    task,
                    reply,
                } => {
                    if reply.is_closed() {
                        continue;
                    }
                    let Some(mut cache_slot) = cache_slot else {
                        self.deferred_admissions
                            .push_back(BatcherCommand::PrepareDecode {
                                request_id,
                                task,
                                reply,
                            });
                        continue;
                    };
                    if let Some(tokens) =
                        task.prompt
                            .len()
                            .checked_add(task.max_tokens)
                            .filter(|&tokens| {
                                !task.prompt.is_empty()
                                    && task.max_tokens > 0
                                    && tokens <= max_ctx_size
                            })
                    {
                        // Reserve for the full request before importing prompt KV.
                        let pages = tokens.div_ceil(TOKENS_PER_PAGE);
                        if pages > self.executor.total_pages() {
                            let _ = reply
                                .send(Err("decode request exceeds KV page capacity".to_string()));
                            return Ok(None);
                        }
                        if !cache_slot.reserve_capacity(pages) {
                            self.deferred_admissions
                                .push_front(BatcherCommand::PrepareDecode {
                                    request_id,
                                    task,
                                    reply,
                                });
                            budget_blocked = true;
                            continue;
                        }
                    }
                    let result = self.prepare_decode(request_id, task, cache_slot);
                    let _ = reply.send(result);
                    return Ok(None);
                }
                #[cfg(feature = "disagg-pd")]
                _ => unreachable!("control commands were handled before admission"),
            };
            let Some(cache_slot) = cache_slot else {
                #[cfg(feature = "disagg-pd")]
                {
                    self.deferred_admissions.push_back(task.into());
                    continue;
                }
                #[cfg(not(feature = "disagg-pd"))]
                return Ok(None);
            };
            if task.prompt.is_empty()
                || task.max_tokens == 0
                || task.prompt.len() >= max_ctx_size
                || task.response_sender.is_closed()
            {
                // API validation rejects these requests. Keep this guard at the
                // scheduling boundary too: an empty PrefillTask has no final
                // token to transition into decode and must never be requeued.
                drop(task);
                continue;
            }

            // The number of tokens a prompt can process is the smaller between what the model support and the user provided max_tokens
            let tokens_left = (max_ctx_size - task.prompt.len()).min(task.max_tokens);
            let page_reservation = if let Some(budget) = &self.page_budget {
                // The final sampled output is returned without being fed back
                // through attention, so it needs no additional KV position.
                let cached_tokens = task.prompt.len() + tokens_left - 1;
                let pages = self.executor.pages_required(0, cached_tokens);
                match budget.reserve(pages) {
                    Some(reservation) => Some(reservation),
                    None => {
                        self.deferred_task = Some(task);
                        if let Some(diagnostics) = &mut self.diagnostics {
                            diagnostics.counters.admission_deferrals += 1;
                        }
                        #[cfg(feature = "disagg-pd")]
                        if self.control.is_some() {
                            budget_blocked = true;
                            continue;
                        }
                        return Ok(None);
                    }
                }
            } else {
                None
            };
            if let Some(diagnostics) = &mut self.diagnostics {
                diagnostics.counters.admitted += 1;
            }
            return Ok(Some(PrefillTask {
                params: TaskParams {
                    pos: 0,
                    response_sender: task.response_sender,
                    temperature: task.temperature,
                    top_k: task.top_k,
                    top_p: task.top_p,
                    rng: match task.seed {
                        Some(seed) => ChaCha20Rng::seed_from_u64(seed),
                        None => ChaCha20Rng::from_os_rng(),
                    },
                    tokens_left,
                    ignore_eos: task.ignore_eos,
                    cache_slot,
                    page_map: Vec::new(),
                    _page_reservation: page_reservation,
                    replay_tokens_left: 0,

                    presence_penalty: task.presence_penalty,
                    repetition_penalty: task.repetition_penalty,
                    frequency_penalty: task.frequency_penalty,

                    processed_tokens: Vec::with_capacity(task.prompt.len() * 2),
                },
                prompt: task.prompt.into(),
                #[cfg(feature = "disagg-pd")]
                pending_kv_export: None,
            }));
        }
    }

    // Reset a task, freeing its allocated pages while preserving its history.
    fn swap_one_task(&mut self) {
        if let Some(diagnostics) = &mut self.diagnostics {
            diagnostics.counters.evictions += 1;
        }
        if let Some(task) = self
            .prefill_tasks
            .iter_mut()
            .rev()
            .find(|task| task.params.pos > 0)
        {
            task.reset_for_replay();
            return;
        }

        let decode_tasks = &mut self.pipe[self.forward_iter].decode_tasks;
        let index = decode_tasks
            .iter()
            .rposition(|task| task.pending_sample.is_none())
            .expect("some non-pending decode task to swap");
        let task = decode_tasks.remove(index);
        self.prefill_tasks
            .push_back(task.params.into_replay_prefill());
    }

    fn append_prefill_tokens(
        &mut self,
        mut task: PrefillTask,
        current_batch: usize,
        max_tokens: usize,
        generation: u64,
    ) -> Option<PrefillTask> {
        if task.prompt.is_empty() {
            // Defensive backstop for internal/tests callers that bypass
            // accept_task. Returning None drops the invalid task instead of
            // placing it back on the prefill queue forever.
            return None;
        }

        let mut available = max_tokens;
        let mut prefill_batch = Vec::with_capacity(available.min(task.prompt.len()));

        while available > 0 {
            let position = task.params.pos;
            let is_last = task.prompt.len() == 1;

            let mut new_page = None;

            if position % (TOKENS_PER_PAGE as u32) == 0
                && task.params.page_map.len() <= position as usize / TOKENS_PER_PAGE
            {
                if available < TOKENS_PER_PAGE && available < task.prompt.len() {
                    // The prefiller can only deal with whole pages, so unless have room for an entire page
                    // don't bother at all.
                    break;
                }

                let Some(page) = self.executor.reserve_page(position as _) else {
                    // Can't reserve a page despite our earlier check (can hapen if can't find aligned pages)
                    break;
                };

                new_page = Some(page.page());
                task.params.page_map.push(page);
            }

            available -= 1;

            let Some(token) = task.prompt.pop_front() else {
                break;
            };
            task.params.pos += 1;

            task.params.processed_tokens.push(token);
            let replay = task.params.replay_tokens_left > 0;
            task.params.replay_tokens_left = task.params.replay_tokens_left.saturating_sub(1);
            if let Some(diagnostics) = &mut self.diagnostics {
                diagnostics.counters.prefill_tokens += 1;
                diagnostics.counters.replay_tokens += u64::from(replay);
            }

            prefill_batch.push(BatchInstruction::Token {
                token,
                position,
                prefill: !is_last,
                temperature: task.params.temperature,
                top_k: task.params.top_k,
                top_p: task.params.top_p,
                rand: task.params.rng.random_range(0.0..=1.),
                cache_slot: task.params.cache_slot.slot(),
                cache_page: new_page,

                presence_penalty: task.params.presence_penalty,
                repetition_penalty: task.params.repetition_penalty,
                frequency_penalty: task.params.frequency_penalty,
                penalty_tokens: (is_last
                    && (task.params.presence_penalty.is_some()
                        || task.params.repetition_penalty.is_some()
                        || task.params.frequency_penalty.is_some()))
                .then(|| task.params.processed_tokens.clone()),
            });

            if is_last {
                // Move task to decode queue, tasks are ordered by decreasing position
                // this helps to even out the tail on the attention pass.
                let ins = self.pipe[current_batch]
                    .decode_tasks
                    .binary_search_by_key(&(-(position as i32)), |t| -(t.params.pos as i32))
                    .unwrap_or_else(|r| r);

                task.params.tokens_left = task.params.tokens_left.saturating_sub(1);
                let sample_slot = self.batch.len() as u32;
                let task = DecodeTask {
                    eos_reached: false,
                    pending_sample: Some(PendingSample {
                        generation,
                        slot: sample_slot,
                    }),
                    slot: sample_slot,
                    params: task.params,
                    #[cfg(feature = "disagg-pd")]
                    pending_kv_export: task.pending_kv_export.take(),
                };

                self.pipe[current_batch].decode_tasks.insert(ins, task);

                self.batch.extend(prefill_batch.into_iter().rev());

                return None;
            }
        }

        self.batch.extend(prefill_batch.into_iter().rev());

        Some(task)
    }

    fn sampled_output_len(batch: &[BatchInstruction]) -> usize {
        batch
            .iter()
            .rposition(|instruction| {
                matches!(
                    instruction,
                    BatchInstruction::Token { prefill: false, .. }
                        | BatchInstruction::Continue { .. }
                )
            })
            .map_or(0, |slot| slot + 1)
    }

    fn next_generation_id(&mut self) -> BootstrapResult<u64> {
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| BootstrapError::msg("batch generation counter exhausted"))?;
        Ok(generation)
    }

    fn pop_retiring_submission(&mut self) -> SubmissionRecord {
        self.generation_queue
            .pop_front()
            .expect("one retirement entry per pipeline stage")
    }

    fn validate_retiring_extent(&self, expected: usize, sampled: usize) -> BootstrapResult<()> {
        if sampled != expected {
            return Err(BootstrapError::msg(format!(
                "executor sample-generation mismatch: expected output extent {expected}, got {sampled}"
            )));
        }
        if sampled > self.out_toks.len() {
            return Err(BootstrapError::msg(format!(
                "executor returned output extent {sampled} larger than output buffer {}",
                self.out_toks.len()
            )));
        }
        Ok(())
    }

    fn retire_submission(
        &mut self,
        retiring: SubmissionRecord,
        sampled: usize,
    ) -> BootstrapResult<()> {
        self.validate_retiring_extent(retiring.sampled(), sampled)?;

        let SubmissionRecord::Real {
            id: retiring_id, ..
        } = retiring
        else {
            return Ok(());
        };

        // Validate the complete retiring generation before mutating any task.
        // This makes a bad executor extent fail closed instead of partially
        // consuming fresh and stale entries from `out_toks`.
        for task in self.pipe.iter().flat_map(|pipe| &pipe.decode_tasks) {
            let Some(pending) = task
                .pending_sample
                .filter(|pending| pending.generation == retiring_id)
            else {
                continue;
            };
            if pending.slot as usize >= sampled {
                return Err(BootstrapError::msg(format!(
                    "executor sample-generation mismatch: generation {retiring_id} task slot {} is outside returned output extent {sampled}",
                    pending.slot
                )));
            }
        }

        for task in self.pipe.iter_mut().flat_map(|pipe| &mut pipe.decode_tasks) {
            let Some(pending) = task
                .pending_sample
                .filter(|pending| pending.generation == retiring_id)
            else {
                continue;
            };
            task.pending_sample = None;

            let token = self.out_toks[pending.slot as usize];
            #[cfg(feature = "disagg-pd")]
            if let Some(export) = task.pending_kv_export.as_mut() {
                export.first_token = Some(token);
                continue;
            }
            let eos = !task.params.ignore_eos && self.executor.is_eos(token);

            if eos {
                task.eos_reached = true;
                continue;
            }

            task.params.processed_tokens.push(token);
            // A closed response channel is harmless: this task is removed on
            // its next scheduling visit after the retiring sample is accounted.
            let _ = task.params.response_sender.send(token);
        }

        Ok(())
    }

    pub fn forward(&mut self, receiver: &mut Receiver<BatcherCommand>) -> BootstrapResult<()> {
        self.batch.clear();
        self.continuation_states.clear();

        let pipeline_depth = self.executor.pipeline_depth();
        let retiring_submission = if pipeline_depth == 1 {
            if let Some(sampled) = self.executor.retire_pending_result(&mut self.out_toks)? {
                // Direct retirement happens before scheduling so tasks unblocked
                // by the prior generation can join the newly built real batch.
                // Pop only after the executor confirms that it consumed one
                // pending result; `None` leaves the normal delayed FIFO intact.
                let retiring = self.pop_retiring_submission();
                self.retire_submission(retiring, sampled)?;

                None
            } else {
                Some(self.pop_retiring_submission())
            }
        } else {
            // The retirement hook is a sole-slot PP1 capability. PP>1 always
            // keeps the normal delayed submission/retirement cadence.
            Some(self.pop_retiring_submission())
        };
        #[cfg(feature = "disagg-pd")]
        self.drain_control();

        #[cfg(feature = "disagg-pd")]
        if self.separate_prefill_jobs {
            self.collect_abandoned_prefills();
        }
        #[cfg(feature = "disagg-pd")]
        self.collect_exported_prefills();
        let submission_generation = self.next_generation_id()?;
        let mut t = 0;
        let current_batch = self.forward_iter;

        // Always attempt to put the decode tasks in the front of the batch
        while t < self.pipe[current_batch].decode_tasks.len() {
            let task = &mut self.pipe[current_batch].decode_tasks[t];

            #[cfg(feature = "disagg-pd")]
            let export_pending = task.pending_kv_export.is_some();
            #[cfg(not(feature = "disagg-pd"))]
            let export_pending = false;

            if task.eos_reached
                || (task.params.tokens_left == 0 && task.pending_sample.is_none())
                || (!export_pending && task.params.response_sender.is_closed())
            {
                self.pipe[current_batch].decode_tasks.remove(t);
                self.total += 1;
                continue;
            }

            if task.pending_sample.is_some() {
                t += 1;
                continue;
            }

            let new_slot = self.batch.len();
            let sample_slot = u32::try_from(new_slot).map_err(|_| {
                BootstrapError::msg(format!("batch row {new_slot} exceeds u32 slot range"))
            })?;
            let mut new_page = None;

            if task.params.pos.is_multiple_of(TOKENS_PER_PAGE as u32)
                && task.params.page_map.len() <= task.params.pos as usize / TOKENS_PER_PAGE
            {
                let Some(page) = self.executor.reserve_page(task.params.pos as _) else {
                    // We don't have suffient pages to keep this task going, so swap something else
                    self.swap_one_task();
                    continue;
                };

                new_page = Some(page.page());
                task.params.page_map.push(page);
            }

            // The last owed token still needs a real Continue submission.
            task.params.tokens_left -= 1;
            if self.supports_explicit_continuation_state {
                self.continuation_states
                    .push(task.params.continuation_state(new_slot));
            }
            self.batch.push(BatchInstruction::Continue {
                slot: task.slot,
                position: task.params.pos,
                rand: task.params.rng.random_range(0.0..=1.),
                cache_page: new_page,
                penalty_tokens: task
                    .params
                    .use_penalties()
                    .then(|| task.params.processed_tokens.clone()),
            });
            task.params.pos += 1;

            task.pending_sample = Some(PendingSample {
                generation: submission_generation,
                slot: sample_slot,
            });
            task.slot = sample_slot;

            t += 1;
        }

        // Keep standalone prefill jobs on separate PP microbatches so stages
        // can overlap requests. Disaggregated prefills may share a microbatch
        // and its producer fence within the existing token budget.
        let separate_prefill_jobs = self.separate_prefill_jobs && self.batch.is_empty();
        if separate_prefill_jobs {
            while self.prefill_tasks.len() < pipeline_depth {
                let Some(task) = self.accept_task(receiver)? else {
                    break;
                };
                self.prefill_tasks.push_back(task);
            }
        }

        // Fill the rest of the batch with prefill tasks
        'prefill_loop: loop {
            let available = self.batch.capacity() - self.batch.len();
            if available == 0 {
                // Batch is already full
                break;
            }

            while self.prefill_tasks.is_empty() {
                let Some(task) = self.accept_task(receiver)? else {
                    break;
                };
                self.prefill_tasks.push_back(task);
            }

            let Some(task) = self.prefill_tasks.pop_front() else {
                // No tasks for prefill
                break;
            };
            #[cfg(feature = "disagg-pd")]
            let export_pending = task.pending_kv_export.is_some();
            #[cfg(not(feature = "disagg-pd"))]
            let export_pending = false;
            if !export_pending && task.params.response_sender.is_closed() {
                continue;
            }

            #[cfg(feature = "disagg-pd")]
            let min_pages_required = if task.prompt.len() == 1
                && task.params.page_map.len() > task.params.pos as usize / TOKENS_PER_PAGE
            {
                0
            } else {
                self.executor
                    .pages_required(task.params.pos as _, task.prompt.len())
            };
            #[cfg(not(feature = "disagg-pd"))]
            let min_pages_required = self
                .executor
                .pages_required(task.params.pos as _, task.prompt.len());
            if self.executor.total_pages() < min_pages_required {
                // Not enough pages exist to run this task, drop it
                println!("Decoding requires more pages than exist");
                continue;
            }

            #[cfg(feature = "disagg-pd")]
            let spare_pages =
                if task.params.pos != 0 && task.params.cache_slot.has_reserved_capacity() {
                    0
                } else {
                    PREFILL_PAGE_HEADROOM
                };
            #[cfg(not(feature = "disagg-pd"))]
            let spare_pages = PREFILL_PAGE_HEADROOM;
            let pages_with_headroom = min_pages_required
                .saturating_add(spare_pages)
                .min(self.executor.total_pages());
            if self.executor.availabe_pages() < pages_with_headroom {
                // Standalone retains decode headroom; PD continuations can use
                // the KV capacity already reserved for their imported pages.
                self.prefill_tasks.push_front(task);
                break;
            }

            #[cfg(feature = "disagg-pd")]
            let prefer_short_direct = self
                .disagg
                .as_ref()
                .is_some_and(|disagg| disagg.prefer_short_direct);
            #[cfg(feature = "disagg-pd")]
            let short_direct_export = prefer_short_direct && task.short_direct_export();
            let task =
                self.append_prefill_tokens(task, current_batch, available, submission_generation);
            if let Some(task) = task {
                // Interleave unfinished prefill jobs across pipeline stages.
                if separate_prefill_jobs && !self.prefill_tasks.is_empty() {
                    self.prefill_tasks.push_back(task);
                } else {
                    self.prefill_tasks.push_front(task);
                }
                break;
            }

            if self.separate_prefill_jobs {
                #[cfg(feature = "disagg-pd")]
                if export_pending
                    && !short_direct_export
                    && self.prefill_tasks.front().is_some_and(|next| {
                        next.pending_kv_export.is_some()
                            && (!prefer_short_direct || !next.short_direct_export())
                    })
                {
                    continue 'prefill_loop;
                }
                break;
            }
            continue 'prefill_loop;
        }

        if let Some(diagnostics) = &mut self.diagnostics {
            let decode_rows = self
                .batch
                .iter()
                .filter(|row| matches!(row, BatchInstruction::Continue { .. }))
                .count();
            let counters = &mut diagnostics.counters;
            counters.decode_rows += decode_rows as u64;
            match (decode_rows, self.batch.len()) {
                (_, 0) => counters.empty_batches += 1,
                (0, _) => counters.prefill_batches += 1,
                (d, n) if d == n => counters.pure_decode_batches += 1,
                _ => counters.mixed_batches += 1,
            }
            counters.peak_used_pages = counters
                .peak_used_pages
                .max(self.executor.total_pages() - self.executor.availabe_pages());
        }

        let submitted = SubmissionRecord::Real {
            id: submission_generation,
            sampled: Self::sampled_output_len(&self.batch),
        };
        if self.supports_explicit_continuation_state {
            // Submission-scoped lineage must stay adjacent to the real public
            // call. Empty slices are intentional and preserve side-channel
            // alignment through empty submissions and executor-internal drains.
            self.executor
                .set_continuation_state(&self.continuation_states)?;
        }
        let sampled = self.executor.do_forward(&self.batch, &mut self.out_toks)?;
        self.generation_queue.push_back(submitted);
        if let Some(retiring) = retiring_submission {
            self.retire_submission(retiring, sampled)?;
        } else {
            // A successful direct retirement consumed the only result that this
            // submission could return; exposing anything here would be stale.
            self.validate_retiring_extent(0, sampled)?;
        }
        #[cfg(feature = "disagg-pd")]
        self.collect_exported_prefills();

        self.forward_iter = (self.forward_iter + 1) % pipeline_depth;
        self.report_diagnostics(false);

        Ok(())
    }
}

#[cfg(test)]
mod test {
    use std::cell::RefCell;
    use std::rc::Rc;

    use infire::{InfireError, KVPageManager, Result};
    use tokio::sync::mpsc::{channel, unbounded_channel};
    #[cfg(feature = "disagg-pd")]
    use tokio::sync::oneshot;

    #[cfg(feature = "disagg-pd")]
    use crate::disaggregated::TransferReceipt;

    use super::*;

    #[derive(Clone)]
    struct MockTrace {
        batches: Rc<RefCell<Vec<Vec<u16>>>>,
        submission_sizes: Rc<RefCell<Vec<usize>>>,
        continuation_states: Rc<RefCell<Vec<Vec<ContinuationState>>>>,
        continuation_rows: Rc<RefCell<Vec<Vec<(usize, u32, Option<usize>)>>>>,
        submitted_samples: Rc<RefCell<Vec<Vec<(usize, u32)>>>>,
        retirement_hook_calls: Rc<RefCell<usize>>,
        direct_retirements: Rc<RefCell<usize>>,
        #[cfg(feature = "disagg-pd")]
        cache_fences: Rc<RefCell<usize>>,
        #[cfg(feature = "disagg-pd")]
        fail_cache_fence: Rc<RefCell<bool>>,
    }

    struct DelayedResult {
        outputs: Vec<Option<u32>>,
    }

    impl DelayedResult {
        fn copy_into(self, dst: &mut [u32]) -> usize {
            let sampled = self.outputs.len();
            assert!(sampled <= dst.len());
            for (slot, token) in self.outputs.into_iter().enumerate() {
                if let Some(token) = token {
                    dst[slot] = token;
                }
            }
            sampled
        }
    }

    /// A contract-accurate executor mock: every public submission enters a
    /// depth-sized FIFO, and `do_forward` returns only the result retiring from
    /// the FIFO's front. Generated tokens encode both submission generation and
    /// sampled row, making request/generation leakage directly observable.
    struct MockExecutor {
        pages: KVPageManager,
        trace: MockTrace,
        pending_results: VecDeque<DelayedResult>,
        generation: u32,
        pipeline_depth: usize,
        pre_retirement_supported: bool,
        pp1_pre_retired: bool,
        fixed_sample_token: Option<u32>,
        supports_explicit_continuation_state: bool,
        pending_continuation_states: Option<Vec<ContinuationState>>,
    }

    impl MockExecutor {
        fn new(pipeline_depth: usize, fixed_sample_token: Option<u32>) -> (Self, MockTrace) {
            Self::with_pre_retirement(pipeline_depth, fixed_sample_token, pipeline_depth == 1)
        }

        fn with_pre_retirement(
            pipeline_depth: usize,
            fixed_sample_token: Option<u32>,
            pre_retirement_supported: bool,
        ) -> (Self, MockTrace) {
            assert!(pipeline_depth > 0);
            assert!(!pre_retirement_supported || pipeline_depth == 1);
            let trace = MockTrace {
                batches: Rc::new(RefCell::new(Vec::new())),
                submission_sizes: Rc::new(RefCell::new(Vec::new())),
                continuation_states: Rc::new(RefCell::new(Vec::new())),
                continuation_rows: Rc::new(RefCell::new(Vec::new())),
                submitted_samples: Rc::new(RefCell::new(Vec::new())),
                retirement_hook_calls: Rc::new(RefCell::new(0)),
                direct_retirements: Rc::new(RefCell::new(0)),
                #[cfg(feature = "disagg-pd")]
                cache_fences: Rc::new(RefCell::new(0)),
                #[cfg(feature = "disagg-pd")]
                fail_cache_fence: Rc::new(RefCell::new(false)),
            };
            (
                Self {
                    pages: KVPageManager::new(16, 1024),
                    trace: trace.clone(),
                    pending_results: VecDeque::from_iter(
                        repeat_with(|| DelayedResult {
                            outputs: Vec::new(),
                        })
                        .take(pipeline_depth),
                    ),
                    generation: 0,
                    pipeline_depth,
                    pre_retirement_supported,
                    pp1_pre_retired: false,
                    fixed_sample_token,
                    supports_explicit_continuation_state: pipeline_depth > 1,
                    pending_continuation_states: None,
                },
                trace,
            )
        }
    }

    fn generated_token(generation: u32, slot: usize) -> u32 {
        1_000_000 + generation * 10_000 + slot as u32
    }

    impl ModelExecutor for MockExecutor {
        fn supports_explicit_continuation_state(&self) -> bool {
            self.supports_explicit_continuation_state
        }

        fn set_continuation_state(&mut self, states: &[ContinuationState]) -> Result<()> {
            if self.pending_continuation_states.is_some() {
                return Err(InfireError::InvalidExecutionConfig(
                    "stale mock continuation state".to_string(),
                ));
            }
            self.pending_continuation_states = Some(states.to_vec());
            Ok(())
        }

        fn retire_pending_result(&mut self, dst: &mut [u32]) -> Result<Option<usize>> {
            *self.trace.retirement_hook_calls.borrow_mut() += 1;
            if !self.pre_retirement_supported {
                return Ok(None);
            }
            assert_eq!(self.pipeline_depth, 1);
            assert!(!self.pp1_pre_retired);
            assert_eq!(self.pending_results.len(), 1);

            let retiring = self.pending_results.pop_front().unwrap();
            let sampled = retiring.copy_into(dst);
            self.pp1_pre_retired = true;
            *self.trace.direct_retirements.borrow_mut() += 1;
            Ok(Some(sampled))
        }

        fn do_forward(
            &mut self,
            new_batch: &[BatchInstruction],
            prev_result: &mut [u32],
        ) -> Result<usize> {
            let continuation_states = self.pending_continuation_states.take();
            if self.supports_explicit_continuation_state {
                let continue_count = new_batch
                    .iter()
                    .filter(|instruction| matches!(instruction, BatchInstruction::Continue { .. }))
                    .count();
                if continue_count > 0 && continuation_states.is_none() {
                    return Err(InfireError::InvalidExecutionConfig(
                        "mock missing continuation side channel".to_string(),
                    ));
                }
                let states = continuation_states.as_deref().unwrap_or_default();
                if states.len() != continue_count {
                    return Err(InfireError::InvalidExecutionConfig(
                        "mock continuation state count mismatch".to_string(),
                    ));
                }
                for (state_index, state) in states.iter().enumerate() {
                    if state.submitted_batch_row >= new_batch.len()
                        || states[..state_index].iter().any(|previous| {
                            previous.submitted_batch_row == state.submitted_batch_row
                        })
                    {
                        return Err(InfireError::InvalidExecutionConfig(
                            "mock invalid continuation state row".to_string(),
                        ));
                    }
                    match &new_batch[state.submitted_batch_row] {
                        BatchInstruction::Continue { position, .. }
                            if *position == state.position => {}
                        _ => {
                            return Err(InfireError::InvalidExecutionConfig(
                                "mock misaligned continuation state".to_string(),
                            ));
                        }
                    }
                }
            }
            self.trace
                .continuation_states
                .borrow_mut()
                .push(continuation_states.unwrap_or_default());
            self.trace.continuation_rows.borrow_mut().push(
                new_batch
                    .iter()
                    .enumerate()
                    .filter_map(|(row, instruction)| match instruction {
                        BatchInstruction::Continue {
                            position,
                            cache_page,
                            ..
                        } => Some((row, *position, *cache_page)),
                        BatchInstruction::Token { .. } => None,
                    })
                    .collect(),
            );

            self.trace
                .submission_sizes
                .borrow_mut()
                .push(new_batch.len());
            self.trace.batches.borrow_mut().push(
                new_batch
                    .iter()
                    .filter_map(|instruction| match instruction {
                        BatchInstruction::Token { cache_slot, .. } => Some(*cache_slot),
                        BatchInstruction::Continue { .. } => None,
                    })
                    .collect(),
            );

            let mut outputs = Vec::new();
            let mut submitted_samples = Vec::new();
            for (index, instruction) in new_batch.iter().enumerate() {
                if matches!(
                    instruction,
                    BatchInstruction::Token { prefill: false, .. }
                        | BatchInstruction::Continue { .. }
                ) {
                    outputs.resize(index + 1, None);
                    let token = self
                        .fixed_sample_token
                        .unwrap_or_else(|| generated_token(self.generation, index));
                    outputs[index] = Some(token);
                    submitted_samples.push((index, token));
                }
            }
            self.trace
                .submitted_samples
                .borrow_mut()
                .push(submitted_samples);
            self.pending_results.push_back(DelayedResult { outputs });
            self.generation += 1;

            if self.pp1_pre_retired {
                assert_eq!(self.pipeline_depth, 1);
                assert_eq!(self.pending_results.len(), 1);
                self.pp1_pre_retired = false;
                return Ok(0);
            }

            let retiring = self
                .pending_results
                .pop_front()
                .expect("mock pipeline always has a retiring generation");
            Ok(retiring.copy_into(prev_result))
        }

        fn is_eos(&self, token: u32) -> bool {
            self.fixed_sample_token == Some(token)
        }

        fn max_task_pages(&self) -> usize {
            1024
        }

        fn max_task_tokens(&self) -> usize {
            1024 * TOKENS_PER_PAGE
        }

        fn max_batch_sz(&self) -> usize {
            TOKENS_PER_PAGE
        }

        fn pipeline_depth(&self) -> usize {
            self.pipeline_depth
        }

        fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
            self.pages.reserve_slot()
        }

        fn reserve_page(&mut self, _position: usize) -> Option<KVCachePage> {
            self.pages.reserve_page_with_alignment(1)
        }

        #[cfg(feature = "disagg-pd")]
        fn synchronize_cache_writes(&self) -> Result<()> {
            *self.trace.cache_fences.borrow_mut() += 1;
            if *self.trace.fail_cache_fence.borrow() {
                return Err(InfireError::InvalidExecutionConfig(
                    "mock producer fence failed".to_string(),
                ));
            }
            Ok(())
        }

        #[cfg(feature = "disagg-pd")]
        fn install_cache_pages(&mut self, _slot: u16, _pages: &[usize]) -> Result<()> {
            Ok(())
        }
        fn pages_required(&self, _position: usize, remaining_prompt_len: usize) -> usize {
            remaining_prompt_len.div_ceil(TOKENS_PER_PAGE)
        }

        fn availabe_pages(&self) -> usize {
            self.pages.pages_avalable()
        }

        fn total_pages(&self) -> usize {
            self.pages.total_pages()
        }
    }

    fn task(token: u32, prompt_len: usize) -> InfireTask {
        let (response_sender, response_receiver) = unbounded_channel();
        std::mem::forget(response_receiver);
        InfireTask {
            prompt: vec![token; prompt_len],
            temperature: 0.0,
            top_k: u32::MAX,
            top_p: 1.0,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            seed: Some(0),
            response_sender,
            max_tokens: 1,
            ignore_eos: false,
        }
    }

    fn mock_batcher(sample_token: Option<u32>) -> (Batcher, MockTrace) {
        let (executor, trace) = MockExecutor::new(2, sample_token);
        (Batcher::new(Box::new(executor), false), trace)
    }
    #[cfg(feature = "disagg-pd")]
    fn test_cache_layout() -> CacheLayout {
        use crate::disaggregated::CacheDtype;

        CacheLayout {
            protocol_version: 1,
            layout_version: 1,
            architecture: "kimi_k2".to_string(),
            cache_dtype: CacheDtype::Fp8E4m3,
            tokens_per_page: TOKENS_PER_PAGE as u32,
            layer_count: 1,
            row_width: 1,
            row_bytes: 1,
            page_bytes: 64,
            tensor_parallel_size: 8,
            pipeline_parallel_size: 1,
        }
    }

    #[cfg(feature = "disagg-pd")]
    fn pd_batcher(executor: MockExecutor, separate_prefill_jobs: bool) -> Batcher {
        let mut batcher = Batcher::new_with_kv_transfer(
            Box::new(executor),
            separate_prefill_jobs,
            test_cache_layout(),
            Vec::new(),
            MooncakeTransferManager::disconnected_for_test(),
        );
        batcher.disagg.as_mut().unwrap().prefer_short_direct = false;
        batcher
    }

    #[cfg(feature = "disagg-pd")]
    fn pd_mock_batcher(sample_token: Option<u32>) -> (Batcher, MockTrace) {
        let (executor, trace) = MockExecutor::new(2, sample_token);
        (pd_batcher(executor, false), trace)
    }
    #[cfg(feature = "disagg-pd")]
    fn queue_prefill(
        batcher: &mut Batcher,
        request_id: &str,
        task: InfireTask,
        reply: oneshot::Sender<std::result::Result<TransferReceipt, String>>,
    ) {
        let slot = batcher.executor.reserve_slot().unwrap();
        let max_tokens = batcher.executor.max_task_tokens();
        let task = batcher
            .admit_prefill(request_id.to_string(), task, reply, slot, max_tokens)
            .unwrap();
        batcher.prefill_tasks.push_back(task);
    }
    #[cfg(feature = "disagg-pd")]
    fn attach_test_destination(batcher: &mut Batcher, request_id: &str) {
        use crate::disaggregated::{AttachDestinationRequest, Destination, MooncakeDestination};

        let (reply, _receipt) = oneshot::channel();
        batcher
            .disagg
            .as_mut()
            .unwrap()
            .pending_destinations
            .insert(
                request_id.to_string(),
                PendingDestination {
                    destination: AttachDestinationRequest {
                        version: 1,
                        destination: Destination {
                            prompt_token_count: 1,
                            prefill_token_count: 1,
                            prompt_token_digest: String::new(),
                            layout: test_cache_layout(),
                            mooncake: MooncakeDestination {
                                endpoint: String::new(),
                                ranks: Vec::new(),
                            },
                        },
                    },
                    reply,
                    expires_at: std::time::Instant::now() + std::time::Duration::from_secs(300),
                },
            );
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn standalone_without_mooncake_rejects_pd_requests_and_still_generates() {
        let (executor, _) = MockExecutor::new(1, Some(42));
        let mut batcher = Batcher::new(Box::new(executor), true);
        assert!(batcher.disagg.is_none());

        let slot = batcher.executor.reserve_slot().unwrap();
        let (reply, mut prefill_result) = oneshot::channel();
        assert!(
            batcher
                .admit_prefill(
                    "prefill".to_string(),
                    task(7, 1),
                    reply,
                    slot,
                    batcher.executor.max_task_tokens(),
                )
                .is_none()
        );
        assert!(matches!(
            prefill_result.try_recv(),
            Ok(Err(error)) if error == "Mooncake transfer manager is not configured"
        ));

        let slot = batcher.executor.reserve_slot().unwrap();
        assert!(matches!(
            batcher.prepare_decode("decode".to_string(), task(7, 1), slot),
            Err(error) if error == "Kimi FP8 cache layout is not configured"
        ));

        let (request, mut output) = request_with_receiver(7, 1);
        let (sender, mut receiver) = channel(2);
        sender.blocking_send(request.into()).unwrap();
        sender.blocking_send(task(8, 1).into()).unwrap();
        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(output.try_recv(), Ok(42));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn disaggregated_prefill_processes_full_prompt_and_samples_first_token() {
        let (executor, trace) = MockExecutor::new(1, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (reply, mut admission) = tokio::sync::oneshot::channel();
        let mut request = task(7, TOKENS_PER_PAGE + 1);
        request.max_tokens = 8;
        queue_prefill(&mut batcher, "request-1", request, reply);

        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();

        assert!(matches!(
            admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        let pending = &batcher.pipe[0].decode_tasks[0];
        assert_eq!(
            pending.params.processed_tokens,
            vec![7; TOKENS_PER_PAGE + 1]
        );
        assert_eq!(pending.params.page_map.len(), 2);
        assert_eq!(trace.submission_sizes.borrow().last(), Some(&1));
        assert_eq!(trace.submitted_samples.borrow().last().unwrap().len(), 1);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn one_token_disaggregated_prefill_writes_one_row_and_samples() {
        let (executor, trace) = MockExecutor::new(1, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (reply, mut admission) = tokio::sync::oneshot::channel();
        let mut request = task(7, 1);
        request.max_tokens = 8;
        queue_prefill(&mut batcher, "request-1", request, reply);

        batcher.forward(&mut receiver).unwrap();

        assert!(matches!(
            admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        let pending = &batcher.pipe[0].decode_tasks[0];
        assert_eq!(pending.params.processed_tokens, [7]);
        assert_eq!(pending.params.page_map.len(), 1);
        assert_eq!(trace.submission_sizes.borrow().last(), Some(&1));
        assert_eq!(trace.submitted_samples.borrow().last().unwrap().len(), 1);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pp2_export_waits_for_owned_first_sample_with_closed_token_channel() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (reply, mut admission) = oneshot::channel();
        queue_prefill(&mut batcher, "export", task(7, 1), reply);
        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        assert!(matches!(
            admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        batcher.forward(&mut receiver).unwrap();

        let exported = batcher
            .disagg
            .as_ref()
            .unwrap()
            .exported_prefills
            .get("export")
            .unwrap();
        assert_eq!(exported.first_token, generated_token(0, 0));
        assert_eq!(exported.params.page_map.len(), 1);
        assert_eq!(exported.params.processed_tokens, [7]);
        assert!(matches!(
            admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pp2_fences_batched_exports_once_before_publishing_pages() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (first_reply, mut first_admission) = oneshot::channel();
        let (second_reply, mut second_admission) = oneshot::channel();
        queue_prefill(&mut batcher, "first", task(7, 1), first_reply);
        queue_prefill(&mut batcher, "second", task(8, 1), second_reply);

        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }

        assert_eq!(trace.submission_sizes.borrow()[0], 2);
        assert_eq!(*trace.cache_fences.borrow(), 1);
        assert_eq!(batcher.disagg.as_ref().unwrap().exported_prefills.len(), 2);
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["first"].first_token,
            generated_token(0, 0),
        );
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["second"].first_token,
            generated_token(0, 1),
        );
        batcher.collect_exported_prefills();
        assert_eq!(*trace.cache_fences.borrow(), 1);
        assert!(matches!(
            first_admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            second_admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pp2_cobatches_disagg_prefills_and_preserves_each_exported_sample() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, true);
        let (_sender, mut receiver) = channel(1);
        let (first_reply, _first_admission) = oneshot::channel();
        let (second_reply, _second_admission) = oneshot::channel();
        queue_prefill(
            &mut batcher,
            "first",
            task(7, TOKENS_PER_PAGE / 2),
            first_reply,
        );
        queue_prefill(
            &mut batcher,
            "second",
            task(8, TOKENS_PER_PAGE / 2),
            second_reply,
        );

        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }

        assert_eq!(trace.submission_sizes.borrow()[0], TOKENS_PER_PAGE);
        assert_eq!(*trace.cache_fences.borrow(), 1);
        assert_eq!(batcher.disagg.as_ref().unwrap().exported_prefills.len(), 2);
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["first"].first_token,
            generated_token(0, 0),
        );
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["second"].first_token,
            generated_token(0, TOKENS_PER_PAGE / 2),
        );
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["first"]
                .params
                .processed_tokens,
            vec![7; TOKENS_PER_PAGE / 2],
        );
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["second"]
                .params
                .processed_tokens,
            vec![8; TOKENS_PER_PAGE / 2],
        );
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pp2_short_fp8_exports_keep_direct_attention_slots_separate() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, true);
        batcher.disagg.as_mut().unwrap().prefer_short_direct = true;
        let (_sender, mut receiver) = channel(1);
        let (first_reply, _first_admission) = oneshot::channel();
        let (second_reply, _second_admission) = oneshot::channel();
        queue_prefill(
            &mut batcher,
            "first",
            task(7, TOKENS_PER_PAGE / 2),
            first_reply,
        );
        queue_prefill(
            &mut batcher,
            "second",
            task(8, TOKENS_PER_PAGE / 2),
            second_reply,
        );

        for _ in 0..4 {
            batcher.forward(&mut receiver).unwrap();
        }

        let batches = trace.batches.borrow();
        assert_eq!(batches[0], vec![0; TOKENS_PER_PAGE / 2]);
        assert_eq!(batches[1], vec![1; TOKENS_PER_PAGE / 2]);
        assert_eq!(batcher.disagg.as_ref().unwrap().exported_prefills.len(), 2);
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["first"].first_token,
            generated_token(0, 0)
        );
        assert_eq!(
            batcher.disagg.as_ref().unwrap().exported_prefills["second"].first_token,
            generated_token(1, 0)
        );
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pd_direct_batching_uses_full_prompt_length_across_chunks() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, true);
        for (request_id, prompt_len) in [
            ("workload", 5_448),
            ("short_edge", FP8_FA3_MIN_CONTEXT - 1),
            ("long_edge", FP8_FA3_MIN_CONTEXT),
        ] {
            let (reply, _admission) = oneshot::channel();
            queue_prefill(&mut batcher, request_id, task(7, prompt_len), reply);
        }
        assert!(batcher.prefill_tasks[0].short_direct_export());
        assert!(batcher.prefill_tasks[1].short_direct_export());
        assert!(!batcher.prefill_tasks[2].short_direct_export());

        let continuing = &mut batcher.prefill_tasks[1];
        continuing.params.pos += TOKENS_PER_PAGE as u32;
        continuing.prompt.drain(..TOKENS_PER_PAGE);
        assert!(continuing.short_direct_export());
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn failed_producer_fence_rejects_entire_batched_export() {
        let (executor, trace) = MockExecutor::new(2, None);
        *trace.fail_cache_fence.borrow_mut() = true;
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (first_reply, mut first_admission) = oneshot::channel();
        let (second_reply, mut second_admission) = oneshot::channel();
        queue_prefill(&mut batcher, "first", task(7, 1), first_reply);
        queue_prefill(&mut batcher, "second", task(8, 1), second_reply);
        attach_test_destination(&mut batcher, "first");

        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }

        assert_eq!(*trace.cache_fences.borrow(), 1);
        assert!(
            batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .is_empty()
        );
        assert!(
            !batcher
                .disagg
                .as_ref()
                .unwrap()
                .pending_destinations
                .contains_key("first")
        );
        assert!(
            first_admission
                .try_recv()
                .unwrap()
                .unwrap_err()
                .contains("mock producer fence failed")
        );
        assert!(
            second_admission
                .try_recv()
                .unwrap()
                .unwrap_err()
                .contains("mock producer fence failed")
        );
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn pp2_admits_next_prefill_before_destination_is_attached() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, true);
        let (first_reply, mut first_admission) = oneshot::channel();
        queue_prefill(&mut batcher, "first", task(7, 1), first_reply);
        let (sender, mut receiver) = channel(1);
        let (second_reply, mut second_admission) = oneshot::channel();
        sender
            .blocking_send(BatcherCommand::AdmitPrefill {
                request_id: "second".to_string(),
                task: task(8, 1),
                reply: second_reply,
            })
            .unwrap();

        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();

        let first = batcher
            .pipe
            .iter()
            .flat_map(|pipe| &pipe.decode_tasks)
            .find(|task| {
                task.pending_kv_export
                    .as_ref()
                    .is_some_and(|export| export.request_id == "first")
            })
            .unwrap();
        assert_eq!(first.params.processed_tokens, [7]);
        let second = batcher
            .pipe
            .iter()
            .flat_map(|pipe| &pipe.decode_tasks)
            .find(|task| {
                task.pending_kv_export
                    .as_ref()
                    .is_some_and(|export| export.request_id == "second")
            })
            .unwrap();
        assert_eq!(second.params.processed_tokens, [8]);
        assert_ne!(
            first.params.cache_slot.slot(),
            second.params.cache_slot.slot()
        );
        assert!(
            batcher
                .disagg
                .as_ref()
                .unwrap()
                .pending_destinations
                .is_empty()
        );
        assert!(matches!(
            first_admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            second_admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn abandoned_export_releases_pages_unless_transfer_is_running() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (reply, admission) = oneshot::channel();
        queue_prefill(&mut batcher, "abandoned", task(7, 1), reply);
        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }
        assert!(
            batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .contains_key("abandoned")
        );
        drop(admission);
        batcher.collect_abandoned_prefills();
        assert!(
            !batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .contains_key("abandoned")
        );
        assert_eq!(batcher.executor.reserve_page(0).unwrap().page(), 0);

        let (reply, admission) = oneshot::channel();
        queue_prefill(&mut batcher, "transferring", task(8, 1), reply);
        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }
        let exported = batcher
            .disagg
            .as_mut()
            .unwrap()
            .exported_prefills
            .get_mut("transferring")
            .unwrap();
        exported.transfer_started = true;
        exported.expires_at = std::time::Instant::now() - std::time::Duration::from_secs(1);
        drop(admission);
        batcher.collect_abandoned_prefills();
        assert!(
            batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .contains_key("transferring")
        );
        assert_ne!(batcher.executor.reserve_page(0).unwrap().page(), 0);
        batcher.finish_kv_transfer("transferring", Err("transfer failed".to_string()));
        assert!(
            !batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .contains_key("transferring")
        );
        assert_eq!(batcher.executor.reserve_page(0).unwrap().page(), 0);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn idle_destination_and_export_expire_with_errors_and_release_pages() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);

        attach_test_destination(&mut batcher, "orphan-destination");
        let (reply, mut destination_response) = oneshot::channel();
        let pending = batcher
            .disagg
            .as_mut()
            .unwrap()
            .pending_destinations
            .get_mut("orphan-destination")
            .unwrap();
        pending.reply = reply;
        pending.expires_at = std::time::Instant::now() - std::time::Duration::from_secs(1);
        batcher.collect_abandoned_prefills();
        assert!(
            matches!(destination_response.try_recv(), Ok(Err(error)) if error == "prefill destination expired")
        );
        assert!(
            !batcher
                .disagg
                .as_ref()
                .unwrap()
                .pending_destinations
                .contains_key("orphan-destination")
        );

        let (reply, mut admission) = oneshot::channel();
        queue_prefill(&mut batcher, "orphan-export", task(7, 1), reply);
        for _ in 0..3 {
            batcher.forward(&mut receiver).unwrap();
        }
        batcher
            .disagg
            .as_mut()
            .unwrap()
            .exported_prefills
            .get_mut("orphan-export")
            .unwrap()
            .expires_at = std::time::Instant::now() - std::time::Duration::from_secs(1);
        attach_test_destination(&mut batcher, "late-template");
        let destination = batcher
            .disagg
            .as_mut()
            .unwrap()
            .pending_destinations
            .remove("late-template")
            .unwrap()
            .destination;
        let (reply, mut late_response) = oneshot::channel();
        batcher.attach_prefill_destination("orphan-export".to_string(), destination, reply);
        assert!(
            matches!(late_response.try_recv(), Ok(Err(error)) if error == "prefill export expired")
        );
        batcher.collect_abandoned_prefills();
        assert!(
            matches!(admission.try_recv(), Ok(Err(error)) if error == "prefill export expired")
        );
        assert!(
            !batcher
                .disagg
                .as_ref()
                .unwrap()
                .exported_prefills
                .contains_key("orphan-export")
        );
        assert_eq!(batcher.executor.reserve_page(0).unwrap().page(), 0);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn duplicate_prefill_id_is_rejected_while_first_sample_is_pending() {
        let (executor, _) = MockExecutor::new(2, None);
        let mut batcher = pd_batcher(executor, false);
        let (_sender, mut receiver) = channel(1);
        let (first_reply, mut first) = oneshot::channel();
        let (duplicate_reply, mut duplicate) = oneshot::channel();
        queue_prefill(&mut batcher, "same-id", task(7, 1), first_reply);
        batcher.forward(&mut receiver).unwrap();
        let slot = batcher.executor.reserve_slot().unwrap();
        let max_tokens = batcher.executor.max_task_tokens();
        assert!(
            batcher
                .admit_prefill(
                    "same-id".to_string(),
                    task(8, 1),
                    duplicate_reply,
                    slot,
                    max_tokens
                )
                .is_none()
        );
        assert_eq!(batcher.pipe[0].decode_tasks.len(), 1);
        assert!(matches!(
            first.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(
            matches!(duplicate.try_recv(), Ok(Err(error)) if error == "duplicate prefill request_id")
        );
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn imported_first_token_uses_explicit_token_step() {
        let (mut batcher, _) = pd_mock_batcher(None);
        let cache_slot = batcher.executor.reserve_slot().unwrap();
        let page = batcher.executor.reserve_page(0).unwrap();
        let (response_sender, mut response_receiver) = unbounded_channel();
        batcher.disagg.as_mut().unwrap().decode_sessions.insert(
            "request-1".to_string(),
            TaskParams {
                pos: 2,
                response_sender,
                temperature: 0.0,
                top_k: u32::MAX,
                top_p: 1.0,
                rng: ChaCha20Rng::seed_from_u64(0),
                tokens_left: 4,
                ignore_eos: false,
                cache_slot,
                page_map: vec![page],
                _page_reservation: None,
                presence_penalty: None,
                repetition_penalty: None,
                frequency_penalty: None,
                processed_tokens: vec![7, 8],
                replay_tokens_left: 0,
            },
        );

        batcher
            .start_decode(
                "request-1",
                TransferReceipt {
                    version: 1,
                    request_id: "request-1".to_string(),
                    status: "completed".to_string(),
                    transferred_tokens: 2,
                    transferred_bytes: 1,
                    first_token: 9,
                    finished: false,
                },
            )
            .unwrap();

        assert_eq!(response_receiver.try_recv(), Ok(9));
        let task = batcher.prefill_tasks.front().unwrap();
        assert_eq!(task.prompt, [9]);
        assert_eq!(task.params.pos, 2);
        assert_eq!(task.params.processed_tokens, [7, 8]);
        assert!(batcher.pipe.iter().all(|pipe| pipe.decode_tasks.is_empty()));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn control_messages_pass_waiting_admissions_when_all_cache_slots_are_held() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (control_sender, control_receiver) = channel(2);
        let (batcher, _) = mock_batcher(None);
        let mut batcher = batcher.with_control_channel(control_receiver, runtime.handle().clone());
        let mut held_slots = Vec::new();
        while let Some(slot) = batcher.executor.reserve_slot() {
            held_slots.push(slot);
        }
        let (sender, mut receiver) = channel(2);
        sender.blocking_send(task(7, 1).into()).unwrap();
        let (reply, mut control) = oneshot::channel();
        control_sender
            .blocking_send(BatcherCommand::StartDecode {
                request_id: "not-prepared".to_string(),
                receipt: TransferReceipt {
                    version: 1,
                    request_id: "not-prepared".to_string(),
                    status: "completed".to_string(),
                    transferred_tokens: 1,
                    transferred_bytes: 1,
                    first_token: 9,
                    finished: false,
                },
                reply,
            })
            .unwrap();

        batcher.drain_control();
        assert!(
            matches!(control.try_recv(), Ok(Err(error)) if error == "decode request is not prepared")
        );
        drop(held_slots);
        let admitted = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(admitted.prompt, VecDeque::from([7]));
    }

    #[cfg(not(feature = "disagg-pd"))]
    #[test]
    fn full_cache_slots_leave_standalone_requests_in_bounded_channel() {
        let (mut batcher, _) = mock_batcher(None);
        let mut held_slots = Vec::new();
        while let Some(slot) = batcher.executor.reserve_slot() {
            held_slots.push(slot);
        }
        let (sender, mut receiver) = channel(1);
        sender.blocking_send(task(7, 1)).unwrap();

        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        assert!(matches!(
            sender.try_send(task(8, 1)),
            Err(tokio::sync::mpsc::error::TrySendError::Full(_))
        ));

        drop(held_slots);
        let admitted = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(admitted.prompt, [7]);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn deferred_admissions_keep_sender_backpressure_and_control_capacity() {
        let (mut batcher, _) = pd_mock_batcher(None);
        let (running_reply, _running_admission) = oneshot::channel();
        queue_prefill(&mut batcher, "running", task(1, 1), running_reply);
        let mut held_slots = Vec::new();
        while let Some(slot) = batcher.executor.reserve_slot() {
            held_slots.push(slot);
        }
        let (sender, mut receiver) = channel(2);
        for token in [10, 11] {
            sender.blocking_send(task(token, 1).into()).unwrap();
        }
        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        for token in [12, 13] {
            sender.blocking_send(task(token, 1).into()).unwrap();
        }
        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        assert_eq!(batcher.deferred_admissions.len(), receiver.max_capacity());
        assert!(matches!(
            sender.try_send(BatcherCommand::Generate(task(14, 1))),
            Err(tokio::sync::mpsc::error::TrySendError::Full(_))
        ));

        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (control_sender, control_receiver) = channel(1);
        let mut batcher = batcher.with_control_channel(control_receiver, runtime.handle().clone());
        let (reply, mut response) = oneshot::channel();
        control_sender
            .blocking_send(BatcherCommand::StartDecode {
                request_id: "not-prepared".to_string(),
                receipt: TransferReceipt {
                    version: 1,
                    request_id: "not-prepared".to_string(),
                    status: "completed".to_string(),
                    transferred_tokens: 1,
                    transferred_bytes: 1,
                    first_token: 9,
                    finished: false,
                },
                reply,
            })
            .unwrap();
        batcher.drain_control();
        assert!(matches!(
            response.try_recv(),
            Ok(Err(error)) if error == "decode request is not prepared"
        ));
        assert_eq!(receiver.len(), receiver.max_capacity());
        drop(held_slots);
        let first = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(first.prompt, [10]);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn idle_batcher_wakes_for_control_before_next_admission() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (control_sender, control_receiver) = channel(1);
        let (batcher, _) = mock_batcher(None);
        let mut batcher = batcher.with_control_channel(control_receiver, runtime.handle().clone());
        let (admission_sender, mut admissions) = channel(1);
        let (reply, mut response) = oneshot::channel();
        let _control_alive = control_sender.clone();
        let producer = std::thread::spawn(move || {
            control_sender
                .blocking_send(BatcherCommand::StartDecode {
                    request_id: "not-prepared".to_string(),
                    receipt: TransferReceipt {
                        version: 1,
                        request_id: "not-prepared".to_string(),
                        status: "completed".to_string(),
                        transferred_tokens: 1,
                        transferred_bytes: 1,
                        first_token: 9,
                        finished: false,
                    },
                    reply,
                })
                .unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let handled = loop {
                match response.try_recv() {
                    Ok(Err(error)) => break error == "decode request is not prepared",
                    Err(oneshot::error::TryRecvError::Empty)
                        if std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    _ => break false,
                }
            };
            admission_sender.blocking_send(task(7, 1).into()).unwrap();
            handled
        });
        let admitted = batcher.accept_task(&mut admissions).unwrap().unwrap();
        assert_eq!(admitted.prompt, [7]);
        assert!(producer.join().unwrap());
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn decode_page_budget_defers_admission_but_accepts_cancellation() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (control_sender, control_receiver) = channel(2);
        let (mut batcher, _) = pd_mock_batcher(None);
        let mut held = batcher.executor.reserve_slot().unwrap();
        assert!(held.reserve_capacity(batcher.executor.total_pages()));
        let (running_reply, _running_admission) = oneshot::channel();
        let max_tokens = batcher.executor.max_task_tokens();
        let running = batcher
            .admit_prefill(
                "running".to_string(),
                task(9, 1),
                running_reply,
                held,
                max_tokens,
            )
            .unwrap();
        batcher.prefill_tasks.push_back(running);
        let mut batcher = batcher.with_control_channel(control_receiver, runtime.handle().clone());
        let (sender, mut receiver) = channel(2);
        let (reply, mut admission) = oneshot::channel();
        sender
            .blocking_send(BatcherCommand::PrepareDecode {
                request_id: "cancelled".to_string(),
                task: task(7, 1),
                reply,
            })
            .unwrap();
        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        control_sender
            .blocking_send(BatcherCommand::CancelDecode {
                request_id: "cancelled".to_string(),
            })
            .unwrap();

        batcher.drain_control();
        assert!(batcher.deferred_admissions.is_empty());
        assert!(matches!(
            admission.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        batcher.prefill_tasks.clear();
        let mut next = batcher.executor.reserve_slot().unwrap();
        assert!(next.reserve_capacity(batcher.executor.total_pages()));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn prefill_page_budget_waits_for_running_request_to_release_pages() {
        let (mut batcher, _) = pd_mock_batcher(None);
        let (sender, mut receiver) = channel(2);
        let prompt_len = 600 * TOKENS_PER_PAGE;
        let (reply, _first_admission) = oneshot::channel();
        let mut slot = batcher.executor.reserve_slot().unwrap();
        assert!(slot.reserve_capacity(600 + 16));
        let max_tokens = batcher.executor.max_task_tokens();
        let first = batcher
            .admit_prefill(
                "first".to_string(),
                task(7, prompt_len),
                reply,
                slot,
                max_tokens,
            )
            .unwrap();
        batcher.prefill_tasks.push_back(first);
        attach_test_destination(&mut batcher, "second");

        let (reply, mut second_admission) = oneshot::channel();
        sender
            .blocking_send(BatcherCommand::AdmitPrefill {
                request_id: "second".to_string(),
                task: task(8, prompt_len),
                reply,
            })
            .unwrap();
        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        assert!(matches!(
            second_admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        batcher.prefill_tasks.clear();
        let second = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(second.prompt.len(), prompt_len);
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn prefill_only_reserves_prompt_kv_not_decode_continuation() {
        let (mut batcher, _) = pd_mock_batcher(None);
        let prompt_len = 128 * TOKENS_PER_PAGE;
        let mut request = task(7, prompt_len);
        request.max_tokens = (1024 - 128) * TOKENS_PER_PAGE;
        attach_test_destination(&mut batcher, "long-output");
        let (sender, mut receiver) = channel(1);
        let (reply, _admission) = oneshot::channel();
        sender
            .blocking_send(BatcherCommand::AdmitPrefill {
                request_id: "long-output".to_string(),
                task: request,
                reply,
            })
            .unwrap();

        let admitted = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(admitted.prompt.len(), prompt_len);
    }

    #[test]
    fn chunked_prefill_keeps_decode_page_floor_until_continuation_finishes() {
        let (mut executor, _) = MockExecutor::new(2, None);
        executor.pages = KVPageManager::new(16, 18);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(1);
        sender
            .blocking_send(task(7, 2 * TOKENS_PER_PAGE).into())
            .unwrap();

        let prefill = batcher.accept_task(&mut receiver).unwrap().unwrap();
        let prefill = batcher
            .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 0)
            .unwrap();
        assert_eq!(prefill.params.pos as usize, TOKENS_PER_PAGE);
        batcher.batch.clear();

        let held_page = batcher.executor.reserve_page(0).unwrap();
        assert_eq!(batcher.executor.availabe_pages(), 16);
        batcher.prefill_tasks.push_back(prefill);
        batcher.forward(&mut receiver).unwrap();
        let waiting = batcher.prefill_tasks.front().unwrap();
        assert_eq!(waiting.params.pos as usize, TOKENS_PER_PAGE);
        assert_eq!(waiting.prompt.len(), TOKENS_PER_PAGE);

        drop(held_page);
        batcher.forward(&mut receiver).unwrap();
        assert!(batcher.prefill_tasks.is_empty());
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn reserved_pd_continuation_uses_its_page_budget_below_spare_floor() {
        let (mut executor, _) = MockExecutor::new(2, None);
        executor.pages = KVPageManager::new(16, 18);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(1);
        sender
            .blocking_send(task(7, 2 * TOKENS_PER_PAGE).into())
            .unwrap();

        let mut prefill = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert!(prefill.params.cache_slot.reserve_capacity(2));
        let prefill = batcher
            .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 0)
            .unwrap();
        batcher.batch.clear();

        let _held_page = batcher.executor.reserve_page(0).unwrap();
        assert_eq!(batcher.executor.availabe_pages(), 16);
        batcher.prefill_tasks.push_back(prefill);
        batcher.forward(&mut receiver).unwrap();
        assert!(batcher.prefill_tasks.is_empty());
    }

    #[test]
    fn kv_admission_preserves_fifo_and_reservation_through_replay() {
        let (mut executor, _) = MockExecutor::new(1, None);
        executor.pages = KVPageManager::new(16, 24);
        let mut batcher = Batcher::new_with_admission(Box::new(executor), false, true);
        let (sender, mut receiver) = channel(4);
        for (token, prompt_len, max_tokens) in [(11, 128, 128), (22, 64, 128), (33, 64, 64)] {
            let mut request = task(token, prompt_len);
            request.max_tokens = max_tokens;
            sender.blocking_send(request.into()).unwrap();
        }

        let first = batcher.accept_task(&mut receiver).unwrap().unwrap();
        let second = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 7);
        assert!(batcher.accept_task(&mut receiver).unwrap().is_none());
        assert_eq!(batcher.deferred_task.as_ref().unwrap().prompt[0], 33);
        sender.blocking_send(task(44, 1).into()).unwrap();

        let mut first = batcher
            .append_prefill_tokens(first, 0, TOKENS_PER_PAGE, 0)
            .unwrap();
        first.reset_for_replay();
        assert_eq!(first.params.replay_tokens_left, TOKENS_PER_PAGE);
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 7);
        drop(first);
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 3);
        assert_eq!(batcher.executor.availabe_pages(), 24);

        let third = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(
            third.prompt[0], 33,
            "a deferred FIFO head cannot be bypassed"
        );
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 5);
        assert_eq!(
            batcher.accept_task(&mut receiver).unwrap().unwrap().prompt[0],
            44
        );
        drop(second);
        drop(third);
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 0);
    }

    #[test]
    fn kv_admission_releases_canceled_work_and_skips_canceled_fifo_head() {
        let (mut executor, _) = MockExecutor::new(1, None);
        executor.pages = KVPageManager::new(16, 24);
        let mut batcher = Batcher::new_with_admission(Box::new(executor), false, true);
        let (sender, mut receiver) = channel(4);
        let (first, first_response) = request_with_receiver(11, 512);
        let (canceled, canceled_response) = request_with_receiver(22, 512);
        let (live, mut live_response) = request_with_receiver(33, 128);
        sender.blocking_send(first.into()).unwrap();
        sender.blocking_send(canceled.into()).unwrap();
        sender.blocking_send(live.into()).unwrap();

        batcher.forward(&mut receiver).unwrap();
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 8);
        assert_eq!(batcher.deferred_task.as_ref().unwrap().prompt[0], 22);
        drop(canceled_response);
        drop(first_response);
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(batcher.total, 1);
        assert!(batcher.deferred_task.is_none());
        assert_eq!(batcher.page_budget.as_ref().unwrap().reserved.get(), 2);
        assert_eq!(
            batcher.pipe[0].decode_tasks[0].params.processed_tokens[0],
            33
        );
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(live_response.try_recv().unwrap(), generated_token(1, 0));
    }

    #[test]
    fn kv_admission_completes_mixed_lengths_with_exact_pp_lineage() {
        for depth in [1, 2, 4] {
            let (mut executor, trace) = MockExecutor::new(depth, None);
            executor.pages = KVPageManager::new(16, 24);
            executor.supports_explicit_continuation_state = true;
            let mut batcher = Batcher::new_with_admission(Box::new(executor), false, true);
            batcher.diagnostics = Some(BatcherDiagnostics::new());
            let reserved = batcher.page_budget.as_ref().unwrap().reserved.clone();
            let (sender, mut receiver) = channel(8);
            let lengths = [63, 65, 128, 193];
            let mut responses = Vec::new();
            for (index, &length) in lengths.iter().enumerate() {
                let (request, response) = request_with_receiver(10 + index as u32, length);
                sender.blocking_send(request.into()).unwrap();
                responses.push(response);
            }
            // A final live request prevents blocking_recv after the tested
            // cohort has retired. Its lease also verifies whole-Batcher drop.
            let (sentinel, _sentinel_response) = request_with_receiver(99, 4096);
            sender.blocking_send(sentinel.into()).unwrap();
            let mut actual = vec![Vec::new(); lengths.len()];
            // The generic mock retires after `depth` submissions and visits
            // each cohort every `depth` calls. Budget for fully serialized
            // request lengths at that 2*depth cadence, including final removal.
            for _ in 0..(lengths.iter().sum::<usize>() + 2) * 2 * depth {
                batcher.forward(&mut receiver).unwrap();
                assert!(reserved.get() <= 8);
                for (output, response) in actual.iter_mut().zip(&mut responses) {
                    while let Ok(token) = response.try_recv() {
                        output.push(token);
                    }
                }
                if batcher.total == lengths.len() {
                    break;
                }
            }
            assert_eq!(batcher.total, lengths.len(), "PP{depth} failed to drain");
            let counters = &batcher.diagnostics.as_ref().unwrap().counters;
            assert_eq!(counters.evictions, 0);
            assert_eq!(counters.replay_tokens, 0);
            assert!(counters.admission_deferrals > 0);

            // Reconstruct ownership from every submitted Token/cache-slot and
            // complete host Continue state, then compare *all* returned tokens.
            // Generation-encoded samples expose stale, cross-request and FIFO
            // errors even when requests retire and reuse cache slots.
            let batches = trace.batches.borrow();
            let sizes = trace.submission_sizes.borrow();
            let states = trace.continuation_states.borrow();
            let samples = trace.submitted_samples.borrow();
            let mut owner_by_slot = [usize::MAX; 16];
            let mut next_owner = 0;
            let mut expected = vec![Vec::new(); lengths.len() + 1];
            for generation in 0..sizes.len() {
                let mut row_owner = vec![usize::MAX; sizes[generation]];
                for state in &states[generation] {
                    let owner = owner_by_slot[state.cache_slot as usize];
                    assert_ne!(owner, usize::MAX);
                    assert_eq!(expected[owner].last(), Some(&state.latest_token));
                    row_owner[state.submitted_batch_row] = owner;
                }
                let first_token_row = sizes[generation] - batches[generation].len();
                for (index, &slot) in batches[generation].iter().enumerate() {
                    owner_by_slot[slot as usize] = next_owner;
                    row_owner[first_token_row + index] = next_owner;
                    next_owner += 1;
                }
                for &(row, token) in &samples[generation] {
                    expected[row_owner[row]].push(token);
                }
            }
            for (index, &length) in lengths.iter().enumerate() {
                assert_eq!(actual[index].len(), length, "request {index}, PP{depth}");
                assert_eq!(actual[index], expected[index], "request {index}, PP{depth}");
            }
            drop(batcher);
            assert_eq!(reserved.get(), 0, "all task leases release on Batcher drop");
        }
    }

    #[test]
    fn prompt_chunking_records_each_consumed_token_once() {
        let (mut batcher, _) = mock_batcher(None);
        let prompt = (0..2 * TOKENS_PER_PAGE as u32).collect::<Vec<_>>();
        let (sender, mut receiver) = channel(1);
        let mut request = task(0, 0);
        request.prompt.clone_from(&prompt);
        sender.blocking_send(request.into()).unwrap();
        let prefill = batcher.accept_task(&mut receiver).unwrap().unwrap();

        let prefill = batcher
            .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 0)
            .unwrap();
        assert_eq!(prefill.params.pos as usize, TOKENS_PER_PAGE);
        assert_eq!(prefill.params.processed_tokens, prompt[..TOKENS_PER_PAGE]);

        batcher.batch.clear();
        assert!(
            batcher
                .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 0)
                .is_none()
        );
        assert_eq!(
            batcher.pipe[0].decode_tasks[0].params.processed_tokens,
            prompt
        );
    }

    #[test]
    fn partial_prefill_and_decode_swaps_reset_before_exact_replay() {
        let (mut batcher, _) = mock_batcher(None);
        let prompt = (10..10 + 2 * TOKENS_PER_PAGE as u32).collect::<Vec<_>>();
        let (sender, mut receiver) = channel(1);
        let mut request = task(0, 0);
        request.prompt.clone_from(&prompt);
        sender.blocking_send(request.into()).unwrap();
        let prefill = batcher.accept_task(&mut receiver).unwrap().unwrap();
        let prefill = batcher
            .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 0)
            .unwrap();
        batcher.prefill_tasks.push_back(prefill);

        batcher.swap_one_task();
        let reset = batcher.prefill_tasks.front().unwrap();
        assert_eq!(reset.params.pos, 0);
        assert!(reset.params.processed_tokens.is_empty());
        assert_eq!(reset.prompt.iter().copied().collect::<Vec<_>>(), prompt);

        let mut replay = batcher.prefill_tasks.pop_front().unwrap();
        while !replay.prompt.is_empty() {
            batcher.batch.clear();
            match batcher.append_prefill_tokens(replay, 0, TOKENS_PER_PAGE, 0) {
                Some(task) => replay = task,
                None => break,
            }
        }
        let decode = batcher.pipe[0].decode_tasks.last_mut().unwrap();
        assert_eq!(decode.params.processed_tokens, prompt);

        let sampled = 777;
        decode.pending_sample = None;
        decode.params.processed_tokens.push(sampled);
        let mut complete_history = prompt.clone();
        complete_history.push(sampled);
        batcher.swap_one_task();

        let reset = batcher.prefill_tasks.back().unwrap();
        assert!(reset.params.processed_tokens.is_empty());
        assert_eq!(
            reset.prompt.iter().copied().collect::<Vec<_>>(),
            complete_history
        );

        let mut replay = batcher.prefill_tasks.pop_back().unwrap();
        loop {
            batcher.batch.clear();
            match batcher.append_prefill_tokens(replay, 0, TOKENS_PER_PAGE, 0) {
                Some(task) => replay = task,
                None => break,
            }
        }
        assert_eq!(
            batcher.pipe[0]
                .decode_tasks
                .last()
                .unwrap()
                .params
                .processed_tokens,
            complete_history
        );
    }

    fn request_with_receiver(
        prompt_token: u32,
        max_tokens: usize,
    ) -> (InfireTask, tokio::sync::mpsc::UnboundedReceiver<u32>) {
        let mut request = task(prompt_token, 1);
        let (response_sender, response_receiver) = unbounded_channel();
        request.response_sender = response_sender;
        request.max_tokens = max_tokens;
        request.ignore_eos = true;
        (request, response_receiver)
    }

    #[test]
    fn batcher_drops_empty_and_zero_token_requests_before_prefill() {
        let (mut batcher, _) = mock_batcher(None);
        let (sender, mut receiver) = channel(3);

        let (empty_sender, mut empty_response) = unbounded_channel();
        let mut empty = task(1, 0);
        empty.prompt.clear();
        empty.response_sender = empty_sender;
        sender.blocking_send(empty.into()).unwrap();

        let (zero_sender, mut zero_response) = unbounded_channel();
        let mut zero = task(2, 1);
        zero.max_tokens = 0;
        zero.response_sender = zero_sender;
        sender.blocking_send(zero.into()).unwrap();

        sender.blocking_send(task(3, 1).into()).unwrap();
        let accepted = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert_eq!(accepted.prompt, VecDeque::from([3]));
        assert_eq!(empty_response.try_recv(), Err(TryRecvError::Disconnected));
        assert_eq!(zero_response.try_recv(), Err(TryRecvError::Disconnected));

        let mut bypassed = accepted;
        bypassed.prompt.clear();
        assert!(
            batcher
                .append_prefill_tokens(bypassed, 0, TOKENS_PER_PAGE, 0)
                .is_none()
        );
        assert!(batcher.prefill_tasks.is_empty());
        assert!(batcher.pipe[0].decode_tasks.is_empty());
    }

    #[test]
    fn batcher_drops_disconnected_prefill_before_processing_more_tokens() {
        let (mut batcher, _) = mock_batcher(None);
        let (sender, mut receiver) = channel(2);
        let (closed_sender, closed_receiver) = unbounded_channel();
        let mut closed = task(11, 128);
        closed.response_sender = closed_sender;
        drop(closed_receiver);
        sender.blocking_send(closed.into()).unwrap();
        let (live, _live_receiver) = request_with_receiver(22, 1);
        sender.blocking_send(live.into()).unwrap();

        batcher.forward(&mut receiver).unwrap();

        assert!(batcher.prefill_tasks.is_empty());
        assert_eq!(batcher.pipe[0].decode_tasks.len(), 1);
        assert_eq!(
            batcher.pipe[0].decode_tasks[0].params.processed_tokens[0],
            22
        );
    }

    fn generation_association_regression(pipeline_depth: usize) {
        let (executor, trace) = MockExecutor::new(pipeline_depth, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(8);

        let (long, mut long_rx) = request_with_receiver(11, 3);
        sender.blocking_send(long.into()).unwrap();
        // Submit the long request and retire only the executor's initialized
        // empty pipeline entries.
        for _ in 0..pipeline_depth {
            batcher.forward(&mut receiver).unwrap();
        }
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));

        let (short_a, mut short_a_rx) = request_with_receiver(21, 1);
        let (short_b, mut short_b_rx) = request_with_receiver(22, 1);
        sender.blocking_send(short_a.into()).unwrap();
        sender.blocking_send(short_b.into()).unwrap();

        // This call admits the shorts into a new generation while returning the
        // long request's older generation. Only the long request may consume it.
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(long_rx.try_recv().unwrap(), generated_token(0, 0));
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_a_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_b_rx.try_recv(), Err(TryRecvError::Empty));

        // Retire the short generation. The active long request submits its next
        // continuation on the last call (the PP2 equivalent of the executor's
        // dependent-pipeline drain), but must not consume either short token.
        for _ in 0..pipeline_depth {
            batcher.forward(&mut receiver).unwrap();
        }
        assert_eq!(
            short_a_rx.try_recv().unwrap(),
            generated_token(pipeline_depth as u32, 0)
        );
        assert_eq!(
            short_b_rx.try_recv().unwrap(),
            generated_token(pipeline_depth as u32, 1)
        );
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));

        let long_task = batcher.pipe[0]
            .decode_tasks
            .iter()
            .find(|task| task.params.processed_tokens[0] == 11)
            .unwrap();
        assert_eq!(
            long_task.params.processed_tokens,
            [11, generated_token(0, 0)]
        );
        for (prompt, token) in [
            (21, generated_token(pipeline_depth as u32, 0)),
            (22, generated_token(pipeline_depth as u32, 1)),
        ] {
            let short_task = batcher.pipe[0]
                .decode_tasks
                .iter()
                .find(|task| task.params.processed_tokens[0] == prompt)
                .unwrap();
            assert_eq!(short_task.params.processed_tokens, [prompt, token]);
        }

        // The long continuation is still delayed by exactly the configured
        // depth and retains its own generation/slot association.
        for _ in 0..pipeline_depth {
            batcher.forward(&mut receiver).unwrap();
        }
        assert_eq!(
            long_rx.try_recv().unwrap(),
            generated_token((pipeline_depth * 2) as u32, 0)
        );
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));

        // Submit and retire the final max_tokens-bounded continuation.
        for _ in 0..pipeline_depth * 2 {
            batcher.forward(&mut receiver).unwrap();
        }
        assert_eq!(
            long_rx.try_recv().unwrap(),
            generated_token(4 * pipeline_depth as u32, 0)
        );
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));
        let long_task = batcher.pipe[0]
            .decode_tasks
            .iter()
            .find(|task| task.params.processed_tokens[0] == 11)
            .unwrap();
        assert_eq!(long_task.params.tokens_left, 0);
        assert!(long_task.pending_sample.is_none());
        assert_eq!(*trace.retirement_hook_calls.borrow(), 0);
        assert_eq!(*trace.direct_retirements.borrow(), 0);
    }

    #[test]
    fn pp1_pre_retirement_sustains_one_real_batch_and_token_per_outer_forward() {
        const STEADY_FORWARDS: usize = 6;

        let (executor, trace) = MockExecutor::new(1, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(1);
        let (request, mut response) = request_with_receiver(11, STEADY_FORWARDS + 2);
        sender.blocking_send(request.into()).unwrap();

        // Startup pre-retires the initialized empty slot without submitting it,
        // then launches exactly one real prefill. That real generation remains
        // delayed until the next outer call.
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(response.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(&*trace.submission_sizes.borrow(), &[1]);
        assert_eq!(*trace.direct_retirements.borrow(), 1);

        let real_before = trace
            .submission_sizes
            .borrow()
            .iter()
            .filter(|&&size| size > 0)
            .count();
        let mut emitted = Vec::new();
        for step in 0..STEADY_FORWARDS {
            batcher.forward(&mut receiver).unwrap();
            emitted.push(response.try_recv().unwrap());
            assert_eq!(response.try_recv(), Err(TryRecvError::Empty));
            assert_eq!(
                emitted[step],
                generated_token(step as u32, 0),
                "one prior real generation must retire on steady outer forward {step}"
            );
        }

        let submission_sizes = trace.submission_sizes.borrow();
        let real_after = submission_sizes.iter().filter(|&&size| size > 0).count();
        // This is the cadence contract: N steady outer forwards launch N real
        // batches and emit N prior generations, rather than ceil(N / 2).
        assert_eq!(real_after - real_before, STEADY_FORWARDS);
        assert_eq!(emitted.len(), STEADY_FORWARDS);
        assert_eq!(submission_sizes.len(), STEADY_FORWARDS + 1);
        assert!(submission_sizes.iter().all(|&size| size == 1));
        assert_eq!(*trace.direct_retirements.borrow(), STEADY_FORWARDS + 1);
    }

    #[test]
    fn pp1_without_pre_retirement_keeps_normal_delayed_cadence() {
        let (executor, trace) = MockExecutor::with_pre_retirement(1, None, false);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(1);
        let (request, mut response) = request_with_receiver(11, 3);
        sender.blocking_send(request.into()).unwrap();

        // A default-None executor gets exactly one normal submission per outer
        // forward. It retains the generic delayed cadence (and its natural empty
        // actual batches) rather than receiving a Batcher-internal placeholder.
        for outer in 1..=4 {
            batcher.forward(&mut receiver).unwrap();
            assert_eq!(trace.submission_sizes.borrow().len(), outer);
        }
        assert_eq!(&*trace.submission_sizes.borrow(), &[1, 0, 1, 0]);
        assert_eq!(*trace.direct_retirements.borrow(), 0);
        assert_eq!(response.try_recv().unwrap(), generated_token(0, 0));
        assert_eq!(response.try_recv().unwrap(), generated_token(2, 0));
        assert_eq!(response.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn pp1_concurrent_admissions_share_each_real_generation() {
        let (executor, trace) = MockExecutor::new(1, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(4);
        let mut responses = Vec::new();
        for prompt in 20..24 {
            let (request, response) = request_with_receiver(prompt, 4);
            sender.blocking_send(request.into()).unwrap();
            responses.push(response);
        }

        batcher.forward(&mut receiver).unwrap();
        assert_eq!(&*trace.submission_sizes.borrow(), &[4]);
        assert_eq!(trace.submitted_samples.borrow()[0].len(), 4);
        let mut pending = batcher.pipe[0]
            .decode_tasks
            .iter()
            .map(|task| task.pending_sample.unwrap().generation);
        let generation = pending.next().unwrap();
        assert!(pending.all(|pending_generation| pending_generation == generation));

        batcher.forward(&mut receiver).unwrap();
        for (slot, response) in responses.iter_mut().enumerate() {
            assert_eq!(response.try_recv().unwrap(), generated_token(0, slot));
            assert_eq!(response.try_recv(), Err(TryRecvError::Empty));
        }
        assert_eq!(&*trace.submission_sizes.borrow(), &[4, 4]);
    }

    #[test]
    fn pp1_active_long_and_new_shorts_join_and_remain_generation_safe() {
        let (executor, trace) = MockExecutor::new(1, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(4);

        let (long, mut long_rx) = request_with_receiver(11, 8);
        sender.blocking_send(long.into()).unwrap();
        batcher.forward(&mut receiver).unwrap();

        let (short_a, mut short_a_rx) = request_with_receiver(21, 4);
        let (short_b, mut short_b_rx) = request_with_receiver(22, 4);
        sender.blocking_send(short_a.into()).unwrap();
        sender.blocking_send(short_b.into()).unwrap();

        // Pre-retirement delivers only the long generation. The unblocked long
        // and both new shorts then converge into the same next real batch.
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(long_rx.try_recv().unwrap(), generated_token(0, 0));
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_a_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_b_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(&*trace.submission_sizes.borrow(), &[1, 3]);
        assert_eq!(
            &*trace.submitted_samples.borrow()[1],
            &[
                (0, generated_token(1, 0)),
                (1, generated_token(1, 1)),
                (2, generated_token(1, 2))
            ]
        );
        let mut pending = batcher.pipe[0]
            .decode_tasks
            .iter()
            .map(|task| task.pending_sample.unwrap().generation);
        let joined_generation = pending.next().unwrap();
        assert!(pending.all(|generation| generation == joined_generation));

        batcher.forward(&mut receiver).unwrap();
        assert_eq!(long_rx.try_recv().unwrap(), generated_token(1, 0));
        assert_eq!(short_a_rx.try_recv().unwrap(), generated_token(1, 1));
        assert_eq!(short_b_rx.try_recv().unwrap(), generated_token(1, 2));

        // Decode-task ordering may change after prefill insertion. Capture each
        // task's generation-safe row and prove the next lockstep result still
        // returns to its owner rather than following vector order.
        let expected = |prompt| {
            let task = batcher.pipe[0]
                .decode_tasks
                .iter()
                .find(|task| task.params.processed_tokens[0] == prompt)
                .unwrap();
            generated_token(2, task.pending_sample.unwrap().slot as usize)
        };
        let expected_long = expected(11);
        let expected_short_a = expected(21);
        let expected_short_b = expected(22);

        batcher.forward(&mut receiver).unwrap();
        assert_eq!(long_rx.try_recv().unwrap(), expected_long);
        assert_eq!(short_a_rx.try_recv().unwrap(), expected_short_a);
        assert_eq!(short_b_rx.try_recv().unwrap(), expected_short_b);
        assert_eq!(long_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_a_rx.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(short_b_rx.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn pp1_max_tokens_and_eos_lifecycles_survive_pre_retirement() {
        // Keep one request active so Batcher does not intentionally block for
        // admission after removing the max_tokens-bounded peer.
        let (executor, _) = MockExecutor::new(1, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(2);
        let (bounded, mut bounded_rx) = request_with_receiver(31, 2);
        let (keeper, _keeper_rx) = request_with_receiver(32, 8);
        sender.blocking_send(bounded.into()).unwrap();
        sender.blocking_send(keeper.into()).unwrap();

        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        let first = bounded_rx.try_recv().unwrap();
        let second = bounded_rx.try_recv().unwrap();
        assert_eq!((first - 1_000_000) / 10_000, 0);
        assert_eq!((second - 1_000_000) / 10_000, 1);
        assert_eq!(bounded_rx.try_recv(), Err(TryRecvError::Disconnected));
        assert!(
            !batcher.pipe[0]
                .decode_tasks
                .iter()
                .any(|task| task.params.processed_tokens[0] == 31)
        );

        // EOS is consumed at pre-retirement before scheduling: the EOS task is
        // removed without a client token, while an ignore_eos peer receives it
        // and keeps the outer call non-blocking.
        let (executor, _) = MockExecutor::new(1, Some(42));
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(2);
        let (mut eos_request, mut eos_rx) = request_with_receiver(41, 8);
        eos_request.ignore_eos = false;
        let (ignore_request, mut ignore_rx) = request_with_receiver(42, 8);
        sender.blocking_send(eos_request.into()).unwrap();
        sender.blocking_send(ignore_request.into()).unwrap();

        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(eos_rx.try_recv(), Err(TryRecvError::Disconnected));
        assert_eq!(ignore_rx.try_recv().unwrap(), 42);
        assert_eq!(ignore_rx.try_recv(), Err(TryRecvError::Empty));
        assert!(
            !batcher.pipe[0]
                .decode_tasks
                .iter()
                .any(|task| task.params.processed_tokens[0] == 41)
        );
    }

    #[test]
    fn pp2_explicit_lineage_survives_interleaved_cohorts_empty_drains_and_removal() {
        fn receive_available(receiver: &mut tokio::sync::mpsc::UnboundedReceiver<u32>) -> Vec<u32> {
            let mut tokens = Vec::new();
            while let Ok(token) = receiver.try_recv() {
                tokens.push(token);
            }
            tokens
        }

        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        assert_eq!(batcher.continuation_states.capacity(), TOKENS_PER_PAGE);
        let reserved_capacity = batcher.continuation_states.capacity();
        let (sender, mut receiver) = channel(8);

        let (mut cohort_a, mut cohort_a_rx) = request_with_receiver(101, 4);
        cohort_a.prompt = vec![101; TOKENS_PER_PAGE];
        cohort_a.temperature = 0.25;
        cohort_a.top_k = 11;
        cohort_a.top_p = 0.71;
        cohort_a.presence_penalty = Some(0.4);
        cohort_a.frequency_penalty = Some(0.6);
        sender.blocking_send(cohort_a.into()).unwrap();
        batcher.forward(&mut receiver).unwrap();

        let (mut cohort_b, mut cohort_b_rx) = request_with_receiver(202, 4);
        cohort_b.prompt = vec![202; TOKENS_PER_PAGE];
        cohort_b.temperature = 1.5;
        cohort_b.top_k = 29;
        cohort_b.top_p = 0.83;
        cohort_b.repetition_penalty = Some(1.2);
        sender.blocking_send(cohort_b.into()).unwrap();
        batcher.forward(&mut receiver).unwrap();

        // Empty submissions retire the two distinct prefill cohorts without
        // manufacturing continuation state for either pending task.
        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        assert_eq!(cohort_a_rx.try_recv().unwrap(), generated_token(0, 0));
        assert_eq!(cohort_b_rx.try_recv().unwrap(), generated_token(1, 0));

        // The next pipe-0 submission mixes A's first Continue with one live
        // Token row. The closed request is removed before prefill starts.
        let (mut mixed, mut mixed_rx) = request_with_receiver(303, 2);
        mixed.temperature = 0.75;
        mixed.top_k = 7;
        mixed.top_p = 0.61;
        let (removed, removed_rx) = request_with_receiver(404, 2);
        drop(removed_rx);
        sender.blocking_send(mixed.into()).unwrap();
        sender.blocking_send(removed.into()).unwrap();

        // Calls 4..15 alternate the two PP cohorts. Their real Continue
        // submissions are separated by empty public drains, matching the
        // delayed FIFO contract that Cuda preserves around its internal drains.
        for _ in 4..=15 {
            batcher.forward(&mut receiver).unwrap();
        }

        assert_eq!(
            receive_available(&mut cohort_a_rx),
            [
                generated_token(4, 0),
                generated_token(8, 0),
                generated_token(12, 0),
            ]
        );
        assert_eq!(
            receive_available(&mut cohort_b_rx),
            [
                generated_token(5, 0),
                generated_token(9, 0),
                generated_token(13, 0),
            ]
        );
        assert_eq!(
            receive_available(&mut mixed_rx),
            [generated_token(4, 1), generated_token(8, 1)]
        );

        let states = trace.continuation_states.borrow();
        let rows = trace.continuation_rows.borrow();
        let sizes = trace.submission_sizes.borrow();
        assert_eq!(states.len(), sizes.len());
        assert_eq!(rows.len(), sizes.len());
        assert_eq!(sizes[4], 2, "Continue + one live Token row");
        assert_eq!(states[4].len(), 1);
        assert_eq!(rows[4].len(), 1);
        assert!(states[2].is_empty() && states[3].is_empty());
        assert!(states[6].is_empty() && states[7].is_empty());

        let assert_state = |state: ContinuationState,
                            row: usize,
                            token: u32,
                            position: u32,
                            cache_slot: u16,
                            temperature: f32,
                            top_k: u32,
                            top_p: f32,
                            presence: f32,
                            repetition: f32,
                            frequency: f32,
                            use_penalties: bool| {
            assert_eq!(state.submitted_batch_row, row);
            assert_eq!(state.latest_token, token);
            assert_eq!(state.position, position);
            assert_eq!(state.cache_slot, cache_slot);
            assert_eq!(state.temperature.to_bits(), temperature.to_bits());
            assert_eq!(state.top_k, top_k);
            assert_eq!(state.top_p.to_bits(), top_p.to_bits());
            assert_eq!(state.presence_penalty.to_bits(), presence.to_bits());
            assert_eq!(state.repetition_penalty.to_bits(), repetition.to_bits());
            assert_eq!(state.frequency_penalty.to_bits(), frequency.to_bits());
            assert_eq!(state.use_penalties, use_penalties);
        };

        let cohort_a_task = batcher.pipe[0]
            .decode_tasks
            .iter()
            .find(|task| task.params.processed_tokens[0] == 101)
            .unwrap();
        let cohort_b_task = batcher.pipe[1]
            .decode_tasks
            .iter()
            .find(|task| task.params.processed_tokens[0] == 202)
            .unwrap();
        let cohort_a_slot = cohort_a_task.params.cache_slot.slot();
        let cohort_b_slot = cohort_b_task.params.cache_slot.slot();

        for (call, latest_token, position) in [
            (4, generated_token(0, 0), 64),
            (8, generated_token(4, 0), 65),
            (12, generated_token(8, 0), 66),
        ] {
            assert_state(
                states[call][0],
                0,
                latest_token,
                position,
                cohort_a_slot,
                0.25,
                11,
                0.71,
                0.4,
                1.0,
                0.6,
                true,
            );
        }
        for (call, latest_token, position) in [
            (5, generated_token(1, 0), 64),
            (9, generated_token(5, 0), 65),
            (13, generated_token(9, 0), 66),
        ] {
            assert_state(
                states[call][0],
                0,
                latest_token,
                position,
                cohort_b_slot,
                1.5,
                29,
                0.83,
                0.0,
                1.2,
                0.0,
                true,
            );
        }
        assert_state(
            states[8][1],
            1,
            generated_token(4, 1),
            1,
            states[8][1].cache_slot,
            0.75,
            7,
            0.61,
            0.0,
            1.0,
            0.0,
            false,
        );

        // Each 64-token prefill allocated page 0 of its task; the first exact
        // position-64 Continue allocated page 1, and later rows reused it.
        assert_eq!(cohort_a_task.params.page_map.len(), 2);
        assert_eq!(cohort_b_task.params.page_map.len(), 2);
        assert_ne!(
            cohort_a_task.params.page_map[0].page(),
            cohort_a_task.params.page_map[1].page()
        );
        assert_ne!(
            cohort_b_task.params.page_map[0].page(),
            cohort_b_task.params.page_map[1].page()
        );
        assert_eq!(
            rows[4],
            [(0, 64, Some(cohort_a_task.params.page_map[1].page()))]
        );
        assert_eq!(
            rows[5],
            [(0, 64, Some(cohort_b_task.params.page_map[1].page()))]
        );
        assert_eq!(rows[8][0], (0, 65, None));
        assert_eq!(rows[9][0], (0, 65, None));

        drop(states);
        drop(rows);
        drop(sizes);
        assert!(
            !batcher.pipe[0]
                .decode_tasks
                .iter()
                .any(|task| matches!(task.params.processed_tokens[0], 303 | 404)),
            "mixed completed and closed-channel tasks must be removed"
        );
        batcher.forward(&mut receiver).unwrap();
        assert!(
            !batcher.pipe[0]
                .decode_tasks
                .iter()
                .any(|task| task.params.processed_tokens[0] == 101),
            "completed cohort A task must be removed without affecting B"
        );
        assert!(
            batcher.pipe[1]
                .decode_tasks
                .iter()
                .any(|task| task.params.processed_tokens[0] == 202)
        );
        assert_eq!(batcher.continuation_states.capacity(), reserved_capacity);
    }

    #[test]
    fn pp2_delayed_results_do_not_leak_during_active_long_and_short_admission() {
        generation_association_regression(2);
    }

    #[test]
    fn closed_sender_removal_cannot_transfer_a_retiring_sample() {
        for pipeline_depth in [1, 2] {
            let (executor, _) = MockExecutor::new(pipeline_depth, None);
            let mut batcher = Batcher::new(Box::new(executor), false);
            let (sender, mut receiver) = channel(4);

            let (abandoned, abandoned_rx) = request_with_receiver(31, 1);
            sender.blocking_send(abandoned.into()).unwrap();
            for _ in 0..pipeline_depth {
                batcher.forward(&mut receiver).unwrap();
            }
            drop(abandoned_rx);

            let (replacement, mut replacement_rx) = request_with_receiver(32, 2);
            sender.blocking_send(replacement.into()).unwrap();
            batcher.forward(&mut receiver).unwrap();
            assert_eq!(replacement_rx.try_recv(), Err(TryRecvError::Empty));
            for _ in 0..pipeline_depth {
                batcher.forward(&mut receiver).unwrap();
            }
            let replacement_generation = if pipeline_depth == 1 { 1 } else { 2 };
            assert_eq!(
                replacement_rx.try_recv().unwrap(),
                generated_token(replacement_generation, 0)
            );
            assert_eq!(replacement_rx.try_recv(), Err(TryRecvError::Empty));
        }
    }

    #[test]
    fn sample_extent_and_pending_slot_mismatches_fail_closed() {
        let (mut batcher, _) = mock_batcher(None);
        batcher
            .retire_submission(SubmissionRecord::InitialEmpty, 0)
            .unwrap();
        assert!(
            batcher
                .retire_submission(SubmissionRecord::InitialEmpty, 1)
                .is_err()
        );
        assert!(
            batcher
                .retire_submission(SubmissionRecord::Real { id: 3, sampled: 1 }, 0)
                .is_err()
        );

        let (sender, mut receiver) = channel(1);
        sender.blocking_send(task(7, 1).into()).unwrap();
        let prefill = batcher.accept_task(&mut receiver).unwrap().unwrap();
        assert!(
            batcher
                .append_prefill_tokens(prefill, 0, TOKENS_PER_PAGE, 7)
                .is_none()
        );
        batcher.pipe[0].decode_tasks[0]
            .pending_sample
            .as_mut()
            .unwrap()
            .slot = 1;
        assert!(
            batcher
                .retire_submission(SubmissionRecord::Real { id: 7, sampled: 1 }, 1)
                .is_err()
        );
    }

    #[test]
    fn pp_prefill_jobs_use_separate_microbatches() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), true);
        let (sender, mut receiver) = channel(4);
        sender
            .blocking_send(task(1, 2 * TOKENS_PER_PAGE).into())
            .unwrap();
        sender
            .blocking_send(task(2, 2 * TOKENS_PER_PAGE).into())
            .unwrap();

        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();

        let batches = trace.batches.borrow();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].len(), TOKENS_PER_PAGE);
        assert_eq!(batches[1].len(), TOKENS_PER_PAGE);
        assert!(batches[0].iter().all(|&slot| slot == 0));
        assert!(batches[1].iter().all(|&slot| slot == 1));
    }

    #[test]
    fn interleaved_prefill_chunks_fill_the_pipeline_and_release_pages() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), true);
        let (sender, mut receiver) = channel(4);
        sender
            .blocking_send(task(1, 2 * TOKENS_PER_PAGE).into())
            .unwrap();
        sender
            .blocking_send(task(2, 2 * TOKENS_PER_PAGE).into())
            .unwrap();

        for _ in 0..4 {
            batcher.forward(&mut receiver).unwrap();
        }
        {
            let batches = trace.batches.borrow();
            assert_eq!(batches.len(), 4);
            for (batch, slot) in batches.iter().zip([0, 1, 0, 1]) {
                assert_eq!(batch.len(), TOKENS_PER_PAGE);
                assert!(batch.iter().all(|&actual| actual == slot));
            }
        }
        // No empty submission was needed between the chunks or the requests.
        assert_eq!(&*trace.submission_sizes.borrow(), &[TOKENS_PER_PAGE; 4]);
        // Keep ingress live while the finite cohort retires: the service waits
        // for fresh work when idle and treats a closed sender as shutdown.
        sender.blocking_send(task(99, 4096).into()).unwrap();
        for _ in 0..8 {
            batcher.forward(&mut receiver).unwrap();
            if batcher.total == 2 {
                break;
            }
        }
        assert_eq!(batcher.total, 2);
        assert!(batcher.pipe.iter().all(|pipe| pipe.decode_tasks.is_empty()));
        assert_eq!(batcher.prefill_tasks.len(), 1);
        let sentinel = batcher.prefill_tasks.front().unwrap();
        assert_eq!(sentinel.params.processed_tokens[0], 99);
        // The completed prompts released every page; only the live sentinel
        // owns pages now. Dropping the batcher releases that final task too.
        assert_eq!(
            batcher.executor.availabe_pages() + sentinel.params.page_map.len(),
            batcher.executor.total_pages()
        );
    }

    #[test]
    fn short_prefill_jobs_use_adjacent_microbatches() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), true);
        let (sender, mut receiver) = channel(4);
        sender
            .blocking_send(task(1, TOKENS_PER_PAGE / 2).into())
            .unwrap();
        sender
            .blocking_send(task(2, TOKENS_PER_PAGE / 2).into())
            .unwrap();
        batcher.forward(&mut receiver).unwrap();
        batcher.forward(&mut receiver).unwrap();
        let batches = trace.batches.borrow();
        assert_eq!(batches.len(), 2);
        for (batch, slot) in batches.iter().zip([0, 1]) {
            assert_eq!(batch.len(), TOKENS_PER_PAGE / 2);
            assert!(batch.iter().all(|&actual| actual == slot));
        }
    }

    #[test]
    fn ignore_eos_controls_task_completion() {
        let run = |ignore_eos: bool| {
            let (executor, _) = MockExecutor::new(2, Some(42));
            let mut batcher = Batcher::new(Box::new(executor), false);
            let (sender, mut receiver) = channel(1);
            let (mut request, _response_receiver) = request_with_receiver(1, 1);
            request.ignore_eos = ignore_eos;
            sender.blocking_send(request.into()).unwrap();

            batcher.forward(&mut receiver).unwrap();
            batcher.forward(&mut receiver).unwrap();
            batcher.forward(&mut receiver).unwrap();
            batcher.pipe[0].decode_tasks[0].eos_reached
        };

        assert!(run(false));
        assert!(!run(true));
    }

    #[test]
    fn separate_prefill_jobs_do_not_merge_with_active_decode() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), true);
        let (sender, mut receiver) = channel(4);
        sender.blocking_send(task(1, 1).into()).unwrap();
        batcher.forward(&mut receiver).unwrap();
        sender
            .blocking_send(task(2, TOKENS_PER_PAGE / 2).into())
            .unwrap();
        sender
            .blocking_send(task(3, TOKENS_PER_PAGE / 2).into())
            .unwrap();

        batcher.forward(&mut receiver).unwrap();

        let batches = trace.batches.borrow();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[1].len(), TOKENS_PER_PAGE / 2);
        assert!(batches[1].iter().all(|&slot| slot == 1));
    }

    #[test]
    fn non_prefill_profile_can_merge_jobs() {
        let (executor, trace) = MockExecutor::new(2, None);
        let mut batcher = Batcher::new(Box::new(executor), false);
        let (sender, mut receiver) = channel(4);
        sender
            .blocking_send(task(1, TOKENS_PER_PAGE / 2).into())
            .unwrap();
        sender
            .blocking_send(task(2, TOKENS_PER_PAGE / 2).into())
            .unwrap();

        batcher.forward(&mut receiver).unwrap();

        let batches = trace.batches.borrow();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), TOKENS_PER_PAGE);
        assert_eq!(
            batches[0].iter().filter(|&&slot| slot == 0).count(),
            TOKENS_PER_PAGE / 2
        );
        assert_eq!(
            batches[0].iter().filter(|&&slot| slot == 1).count(),
            TOKENS_PER_PAGE / 2
        );
    }
}
