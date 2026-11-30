use std::ffi::c_void;
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, Sender as WorkSender, TryRecvError, channel, sync_channel,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use infire::KVCacheArena;
use mooncake::{NicPriorityMatrix, Opcode, TransferEngine, TransferRequest, TransferStatus};
use tokio::sync::mpsc::Sender;
use tokio::sync::oneshot;

use crate::disaggregated::TransferReceipt;
use crate::service::BatcherCommand;

const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(300);
const TRANSFER_DRAIN_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_IN_FLIGHT_TRANSFERS: usize = 4;

pub struct TransferPage {
    pub source: u64,
    pub target: u64,
    pub length: u64,
}

pub struct TransferWork {
    pub request_id: String,
    pub endpoint: String,
    pub pages: Vec<TransferPage>,
    pub receipt: TransferReceipt,
    pub reply: oneshot::Sender<Result<TransferReceipt, String>>,
}

pub struct MooncakeTransferManager {
    sender: Option<WorkSender<TransferWork>>,
    endpoint: String,
    stopped: Receiver<()>,
    thread: Option<JoinHandle<()>>,
}

impl MooncakeTransferManager {
    pub fn start(
        peer_name: String,
        hca: String,
        arenas: Vec<KVCacheArena>,
        model_sender: Sender<BatcherCommand>,
    ) -> Result<Self, String> {
        // Each queued transfer keeps its source slot and pages in Batcher, so
        // the physical KV pool bounds this queue without rejecting a burst.
        let (sender, receiver) = channel::<TransferWork>();
        let (ready_sender, ready_receiver) = sync_channel(1);
        let (stopped_sender, stopped) = channel();
        let thread = thread::spawn(move || {
            let engine = match initialize_engine(&peer_name, &hca, &arenas) {
                Ok(engine) => engine,
                Err(error) => {
                    let _ = ready_sender.send(Err(error));
                    return;
                }
            };
            let endpoint = match engine.get_local_addr() {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    let _ = ready_sender.send(Err(error.to_string()));
                    return;
                }
            };
            if ready_sender.send(Ok(endpoint)).is_err() {
                return;
            }

            run_worker(&engine, receiver, model_sender);

            for arena in arenas {
                // SAFETY: Each address was registered by initialize_engine. The
                // worker drained every queued and in-flight batch, and Batcher
                // retains the CUDA allocations until this manager finishes unregistering.
                if let Err(error) =
                    unsafe { engine.unregister_memory(arena.address as *mut c_void) }
                {
                    eprintln!(
                        "Mooncake failed to unregister cache arena rank {}: {error}; aborting before CUDA allocation release",
                        arena.rank
                    );
                    std::process::abort();
                }
            }
            drop(engine);
            let _ = stopped_sender.send(());
        });
        let endpoint = ready_receiver
            .recv()
            .map_err(|_| "Mooncake manager exited during startup".to_string())??;

        Ok(Self {
            sender: Some(sender),
            endpoint,
            stopped,
            thread: Some(thread),
        })
    }

    #[cfg(test)]
    pub(crate) fn disconnected_for_test() -> Self {
        let (sender, receiver) = channel();
        drop(receiver);
        let (_, stopped) = channel();
        Self {
            sender: Some(sender),
            endpoint: String::new(),
            stopped,
            thread: None,
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn submit(&self, work: TransferWork) -> Result<(), (String, TransferWork)> {
        let Some(sender) = self.sender.as_ref() else {
            return Err(("Mooncake manager is stopped".to_string(), work));
        };
        sender
            .send(work)
            .map_err(|error| ("Mooncake manager stopped".to_string(), error.0))
    }
}

impl Drop for MooncakeTransferManager {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            if matches!(
                self.stopped.recv_timeout(SHUTDOWN_TIMEOUT),
                Err(RecvTimeoutError::Timeout)
            ) {
                eprintln!(
                    "Mooncake worker did not stop within 300 seconds; aborting before CUDA allocation release"
                );
                std::process::abort();
            }
            if thread.join().is_err() {
                eprintln!("Mooncake worker panicked; aborting before CUDA allocation release");
                std::process::abort();
            }
        }
    }
}

fn initialize_engine(
    peer_name: &str,
    hca: &str,
    arenas: &[KVCacheArena],
) -> Result<TransferEngine, String> {
    let engine = TransferEngine::new("P2PHANDSHAKE", peer_name, peer_name, 0)
        .map_err(|error| error.to_string())?;
    engine
        .discover_topology()
        .map_err(|error| error.to_string())?;
    let hcas = parse_hcas(hca, arenas.len())?;
    let mut matrix = NicPriorityMatrix::new();
    for arena in arenas {
        let hca = hcas
            .get(arena.rank)
            .ok_or_else(|| format!("cache arena rank {} has no Mooncake HCA", arena.rank))?;
        matrix = matrix.pin(format!("cuda:{}", arena.rank), hca);
    }
    engine
        .install_transport_with_matrix("rdma", &matrix)
        .map_err(|error| error.to_string())?;
    for arena in arenas {
        // SAFETY: cache_arenas describes plain CUDA allocations owned by the
        // live executor. They remain valid until the worker drains, unregisters
        // every arena, and exits before Batcher drops the executor.
        unsafe {
            engine
                .register_memory(
                    arena.address as *mut c_void,
                    arena.length,
                    &format!("cuda:{}", arena.rank),
                )
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(engine)
}

fn parse_hcas(value: &str, rank_count: usize) -> Result<Vec<String>, String> {
    let hcas: Vec<_> = value
        .split(',')
        .map(str::trim)
        .filter(|hca| !hca.is_empty())
        .map(str::to_string)
        .collect();
    match hcas.len() {
        0 => Err("--mooncake-hca must name at least one HCA".to_string()),
        1 => Ok(vec![hcas[0].clone(); rank_count]),
        count if count == rank_count => Ok(hcas),
        count => Err(format!(
            "--mooncake-hca names {count} HCAs for {rank_count} cache ranks"
        )),
    }
}

fn abort_on_unresolved_transfer(request_id: &str, error: mooncake::MooncakeError) -> ! {
    eprintln!(
        "Mooncake transfer {request_id} cannot be proven drained: {error}; aborting to avoid releasing cache pages"
    );
    // Returning could release source pages while RDMA may still read them.
    // Aborting avoids the worker park that would deadlock manager shutdown.
    std::process::abort()
}

fn run_worker(
    engine: &TransferEngine,
    receiver: Receiver<TransferWork>,
    model_sender: Sender<BatcherCommand>,
) {
    let mut active: Vec<ActiveTransfer> = Vec::with_capacity(MAX_IN_FLIGHT_TRANSFERS);
    let mut accepting = true;
    loop {
        // Fill the available slots before polling. Once there is work in
        // flight, never wait on the queue instead of polling its batches.
        // Bound immediate failures/disconnections too, so they cannot starve
        // polling an already submitted batch.
        let mut intake_attempts = 0;
        while accepting
            && active.len() < MAX_IN_FLIGHT_TRANSFERS
            && intake_attempts < MAX_IN_FLIGHT_TRANSFERS
        {
            let next = if active.is_empty() {
                receiver.recv().ok()
            } else {
                match receiver.try_recv() {
                    Ok(work) => Some(work),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => None,
                }
            };
            let Some(work) = next else {
                accepting = false;
                break;
            };
            intake_attempts += 1;
            let result = if work.reply.is_closed() {
                Err("prefill destination disconnected".to_string())
            } else {
                match submit_batch(engine, &work) {
                    Ok(Some(batch)) => {
                        active.push(ActiveTransfer { work, batch });
                        continue;
                    }
                    Ok(None) => Ok(()),
                    Err(error) => Err(error.to_string()),
                }
            };
            finish_work(&model_sender, work, result);
        }

        if active.is_empty() {
            if !accepting {
                break;
            }
            continue;
        }

        let mut index = 0;
        let mut retired = false;
        while index < active.len() {
            let transfer = &mut active[index];
            if transfer.batch.poll(engine, &transfer.work.request_id) {
                let transfer = active.swap_remove(index);
                let result = transfer
                    .batch
                    .finish(engine, &transfer.work.request_id)
                    .map_err(|error| error.to_string());
                finish_work(&model_sender, transfer.work, result);
                retired = true;
            } else {
                index += 1;
            }
        }
        if !retired {
            thread::sleep(Duration::from_micros(100));
        }
    }
}

fn finish_work(
    model_sender: &Sender<BatcherCommand>,
    work: TransferWork,
    result: Result<(), String>,
) {
    let TransferWork {
        request_id,
        receipt,
        reply,
        ..
    } = work;
    let result = result.map(|()| receipt);
    // Batcher owns the source slot until it handles this command. The
    // destination cannot observe completion before that notification is sent.
    let _ = model_sender.blocking_send(BatcherCommand::KvTransferFinished {
        request_id,
        result: result.clone(),
    });
    let _ = reply.send(result);
}

struct ActiveTransfer {
    work: TransferWork,
    batch: ActiveBatch,
}

struct ActiveBatch {
    segment: i32,
    batch: u64,
    progress: BatchProgress,
    started_at: Instant,
    reported_timeout: bool,
}

struct BatchProgress {
    complete: Vec<bool>,
    remaining: usize,
    failed: bool,
}

impl BatchProgress {
    fn new(task_count: usize) -> Self {
        Self {
            complete: vec![false; task_count],
            remaining: task_count,
            failed: false,
        }
    }

    fn observe(&mut self, task_id: usize, status: i32) -> mooncake::Result<()> {
        if self.complete[task_id] {
            return Ok(());
        }
        if status == TransferStatus::Completed as i32 {
            self.complete[task_id] = true;
            self.remaining -= 1;
        } else if status == TransferStatus::Failed as i32
            || status == TransferStatus::Canceled as i32
        {
            self.complete[task_id] = true;
            self.remaining -= 1;
            self.failed = true;
        } else if status == TransferStatus::Timeout as i32 {
            // A timeout is not proof that an RDMA write has stopped.
            self.failed = true;
        } else if status != TransferStatus::Waiting as i32
            && status != TransferStatus::Pending as i32
        {
            return Err(mooncake::MooncakeError::Transfer(format!(
                "unexpected transfer status {status} for task {task_id}"
            )));
        }
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.remaining == 0
    }
}

impl ActiveBatch {
    fn is_overdue(&self, now: Instant) -> bool {
        !self.progress.is_drained() && now.duration_since(self.started_at) >= TRANSFER_DRAIN_TIMEOUT
    }

    fn poll(&mut self, engine: &TransferEngine, request_id: &str) -> bool {
        for task_id in 0..self.progress.complete.len() {
            if self.progress.complete[task_id] {
                continue;
            }
            let (status, _) = match engine.get_transfer_status(self.batch, task_id) {
                Ok(status) => status,
                Err(error) => abort_on_unresolved_transfer(request_id, error),
            };
            if status == TransferStatus::Timeout as i32 && !self.reported_timeout {
                eprintln!(
                    "Mooncake transfer {request_id} task {task_id} timed out; waiting for terminal status before releasing cache pages"
                );
                self.reported_timeout = true;
            }
            if let Err(error) = self.progress.observe(task_id, status) {
                abort_on_unresolved_transfer(request_id, error);
            }
        }
        if self.is_overdue(Instant::now()) {
            eprintln!(
                "Mooncake transfer {request_id} has not drained in 300 seconds; aborting before cache page release"
            );
            std::process::abort();
        }
        self.progress.is_drained()
    }

    fn finish(self, engine: &TransferEngine, request_id: &str) -> mooncake::Result<()> {
        if !self.progress.is_drained() {
            abort_on_unresolved_transfer(
                request_id,
                mooncake::MooncakeError::Transfer("batch still has active writes".to_string()),
            );
        }
        // Neither the native batch nor its peer segment may be released until
        // every task is terminal, including tasks in a failed batch.
        if let Err(error) = engine.free_batch_id(self.batch) {
            abort_on_unresolved_transfer(request_id, error);
        }
        engine.close_segment(self.segment)?;
        if self.progress.failed {
            return Err(mooncake::MooncakeError::Transfer(
                "one or more RDMA writes failed".to_string(),
            ));
        }
        Ok(())
    }
}

fn submit_batch(
    engine: &TransferEngine,
    work: &TransferWork,
) -> mooncake::Result<Option<ActiveBatch>> {
    if work.pages.is_empty() {
        return Ok(None);
    }

    let segment = engine.open_segment(&work.endpoint)?;
    let mut requests: Vec<_> = work
        .pages
        .iter()
        .map(|page| TransferRequest {
            opcode: Opcode::Write as i32,
            source: page.source as *mut c_void,
            target_id: segment,
            target_offset: page.target,
            length: page.length,
        })
        .collect();
    let batch = match engine.allocate_batch_id(requests.len()) {
        Ok(batch) => batch,
        Err(error) => {
            // No requests can have entered the transport yet.
            engine.close_segment(segment)?;
            return Err(error);
        }
    };
    if let Err(error) = engine.submit_transfer(batch, &mut requests) {
        // A failed submit may have queued a subset of the requests. Native
        // status cannot reliably distinguish unsubmitted tasks from writes in
        // flight, so neither freeing the batch nor replying is safe here.
        abort_on_unresolved_transfer(&work.request_id, error);
    }

    Ok(Some(ActiveBatch {
        segment,
        batch,
        progress: BatchProgress::new(requests.len()),
        started_at: Instant::now(),
        reported_timeout: false,
    }))
}

#[cfg(test)]
mod tests {
    use super::{ActiveBatch, BatchProgress, TRANSFER_DRAIN_TIMEOUT, parse_hcas};
    use mooncake::TransferStatus;

    #[test]
    fn single_hca_applies_to_every_rank() {
        assert_eq!(parse_hcas("ibp0", 2).unwrap(), ["ibp0", "ibp0"]);
    }

    #[test]
    fn one_hca_per_rank_is_preserved() {
        assert_eq!(parse_hcas("ibp0, ibp1", 2).unwrap(), ["ibp0", "ibp1"]);
    }

    #[test]
    fn hca_count_must_match_cache_rank_count() {
        assert!(parse_hcas("ibp0,ibp1", 3).is_err());
    }

    #[test]
    fn timeout_cannot_release_batch_even_after_other_tasks_complete() {
        let mut progress = BatchProgress::new(2);
        progress
            .observe(0, TransferStatus::Completed as i32)
            .unwrap();
        progress.observe(1, TransferStatus::Timeout as i32).unwrap();
        assert!(!progress.is_drained());
        assert_eq!(progress.remaining, 1);

        progress.observe(1, TransferStatus::Pending as i32).unwrap();
        assert!(!progress.is_drained());
        progress
            .observe(1, TransferStatus::Completed as i32)
            .unwrap();
        assert!(progress.is_drained());
        assert!(progress.failed);
    }

    #[test]
    fn stalled_batch_expires_without_releasing_unresolved_writes() {
        let now = std::time::Instant::now();
        let mut batch = ActiveBatch {
            segment: 0,
            batch: 0,
            progress: BatchProgress::new(2),
            started_at: now - TRANSFER_DRAIN_TIMEOUT,
            reported_timeout: false,
        };
        batch
            .progress
            .observe(0, TransferStatus::Completed as i32)
            .unwrap();
        batch
            .progress
            .observe(1, TransferStatus::Timeout as i32)
            .unwrap();
        assert!(!batch.is_overdue(now - std::time::Duration::from_nanos(1)));
        assert!(batch.is_overdue(now));
        batch
            .progress
            .observe(1, TransferStatus::Completed as i32)
            .unwrap();
        assert!(!batch.is_overdue(now));
    }

    #[test]
    fn failed_or_canceled_task_cannot_release_other_writes() {
        for status in [TransferStatus::Failed, TransferStatus::Canceled] {
            let mut progress = BatchProgress::new(3);
            progress.observe(0, status as i32).unwrap();
            progress
                .observe(2, TransferStatus::Completed as i32)
                .unwrap();
            progress.observe(1, TransferStatus::Waiting as i32).unwrap();
            assert!(!progress.is_drained());
            assert_eq!(progress.remaining, 1);
            assert!(progress.failed);

            progress
                .observe(1, TransferStatus::Completed as i32)
                .unwrap();
            assert!(progress.is_drained());
        }
    }

    #[test]
    fn unrecognized_status_does_not_prove_batch_drained() {
        let mut progress = BatchProgress::new(1);
        assert!(progress.observe(0, TransferStatus::Invalid as i32).is_err());
        assert!(!progress.is_drained());
    }
}
