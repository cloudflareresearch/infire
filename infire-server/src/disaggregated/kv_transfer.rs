use std::collections::VecDeque;
use std::time::{Duration, Instant};

use infire::{KVCacheArena, KVCachePage, KVCacheSlot, ModelExecutor, TOKENS_PER_PAGE};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use tokio::sync::oneshot;

use super::{Batcher, DisaggState, ExportedPrefill, PendingDestination, PrefillTask, TaskParams};
use crate::disaggregated::{
    AttachDestinationRequest, CacheLayout, Destination, DestinationPage, DestinationRank,
    MooncakeDestination, TransferReceipt, prompt_token_digest, transfer_pages,
};
use crate::mooncake::{MooncakeTransferManager, TransferWork};

// Only idle, pre-submit state expires; RDMA source pages remain pinned until terminal status.
const IDLE_TRANSFER_TIMEOUT: Duration = Duration::from_secs(300);

// Prefill transfers its sampled token, not RNG state; skip its prompt-token draws on decode.
fn rng_after_prefill(seed: u64, prompt_tokens: usize) -> ChaCha20Rng {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    // Each prompt token consumes one f32 draw (one u32 ChaCha word).
    rng.set_word_pos(prompt_tokens as u128);
    rng
}

impl Batcher {
    pub fn new_with_kv_transfer(
        executor: Box<dyn ModelExecutor>,
        separate_prefill_jobs: bool,
        cache_layout: CacheLayout,
        kv_cache_arenas: Vec<KVCacheArena>,
        transfer_manager: MooncakeTransferManager,
    ) -> Self {
        let mut batcher = Self::new(executor, separate_prefill_jobs);
        let prefer_short_direct = separate_prefill_jobs
            && std::env::var("INFIRE_MLA_PREFILL_FP8_FA3").as_deref() != Ok("0");
        batcher.disagg = Some(DisaggState::new(
            transfer_manager,
            cache_layout,
            kv_cache_arenas,
            prefer_short_direct,
        ));
        batcher
    }

    pub(super) fn admit_prefill(
        &self,
        request_id: String,
        task: crate::service::InfireTask,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
        cache_slot: KVCacheSlot,
        max_ctx_size: usize,
    ) -> Option<PrefillTask> {
        if self.disagg.is_none() {
            let _ = reply.send(Err(
                "Mooncake transfer manager is not configured".to_string()
            ));
            return None;
        }
        let total_tokens = task.prompt.len().checked_add(task.max_tokens);
        let seed = match task.seed {
            Some(seed)
                if !task.prompt.is_empty()
                    && task.max_tokens != 0
                    && total_tokens.is_some_and(|tokens| tokens <= max_ctx_size)
                    && task.presence_penalty.is_none()
                    && task.repetition_penalty.is_none()
                    && task.frequency_penalty.is_none() =>
            {
                seed
            }
            _ => {
                let _ = reply.send(Err(
                    "disaggregated prefill requires a seed, no penalties, and must fit the model context"
                        .to_string(),
                ));
                return None;
            }
        };
        if self.contains_prefill_request(&request_id) {
            let _ = reply.send(Err("duplicate prefill request_id".to_string()));
            return None;
        }

        let prompt_len = task.prompt.len();
        let params = TaskParams {
            pos: 0,
            response_sender: task.response_sender,
            temperature: task.temperature,
            top_k: task.top_k,
            top_p: task.top_p,
            rng: ChaCha20Rng::seed_from_u64(seed),
            tokens_left: task.max_tokens,
            ignore_eos: task.ignore_eos,
            cache_slot,
            page_map: Vec::new(),
            _page_reservation: None,
            replay_tokens_left: 0,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            processed_tokens: Vec::with_capacity(prompt_len),
        };

        Some(PrefillTask {
            prompt: task.prompt.into(),
            params,
            pending_kv_export: Some(super::PendingKvExport {
                request_id,
                completion: reply,
                first_token: None,
            }),
        })
    }

    // An admitted prefill may be queued, awaiting a pipeline sample, or exported.
    pub(super) fn contains_prefill_request(&self, request_id: &str) -> bool {
        self.disagg
            .as_ref()
            .is_some_and(|disagg| disagg.exported_prefills.contains_key(request_id))
            || self.prefill_tasks.iter().any(|task| {
                task.pending_kv_export
                    .as_ref()
                    .is_some_and(|export| export.request_id == request_id)
            })
            || self
                .pipe
                .iter()
                .flat_map(|pipe| &pipe.decode_tasks)
                .any(|task| {
                    task.pending_kv_export
                        .as_ref()
                        .is_some_and(|export| export.request_id == request_id)
                })
    }

    pub(super) fn prepare_decode(
        &mut self,
        request_id: String,
        task: crate::service::InfireTask,
        cache_slot: KVCacheSlot,
    ) -> Result<Destination, String> {
        let Some(disagg) = self.disagg.as_mut() else {
            return Err("Kimi FP8 cache layout is not configured".to_string());
        };
        if disagg.decode_sessions.contains_key(&request_id) {
            return Err("duplicate decode request_id".to_string());
        }
        if task.presence_penalty.is_some()
            || task.repetition_penalty.is_some()
            || task.frequency_penalty.is_some()
        {
            return Err("penalties are not supported for disaggregated decode".to_string());
        }
        let total_tokens = task
            .prompt
            .len()
            .checked_add(task.max_tokens)
            .ok_or_else(|| "disaggregated decode token count overflows".to_string())?;
        let seed = match task.seed {
            Some(seed)
                if !task.prompt.is_empty()
                    && task.max_tokens != 0
                    && total_tokens <= self.executor.max_task_tokens() =>
            {
                seed
            }
            _ => {
                return Err(
                    "disaggregated decode requires a seed and must fit the model context"
                        .to_string(),
                );
            }
        };
        let layout = &disagg.cache_layout;
        let endpoint = disagg.transfer_manager.endpoint();

        let page_count = task.prompt.len().div_ceil(TOKENS_PER_PAGE);
        let mut pages = Vec::with_capacity(page_count);
        for logical_page in 0..page_count {
            pages.push(
                self.executor
                    .reserve_page(logical_page * TOKENS_PER_PAGE)
                    .ok_or_else(|| "not enough KV cache pages for decode request".to_string())?,
            );
        }
        let prefill_tokens = task.prompt.len();
        let destination = build_decode_destination(
            &task.prompt,
            &pages,
            &disagg.kv_cache_arenas,
            layout,
            endpoint,
        )?;

        let rng = rng_after_prefill(seed, prefill_tokens);
        let params = TaskParams {
            response_sender: task.response_sender,
            rng,
            temperature: task.temperature,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            top_k: task.top_k,
            top_p: task.top_p,
            tokens_left: task.max_tokens,
            ignore_eos: task.ignore_eos,
            pos: prefill_tokens as u32,
            cache_slot,
            page_map: pages,
            _page_reservation: None,
            replay_tokens_left: 0,
            processed_tokens: task.prompt,
        };
        disagg.decode_sessions.insert(request_id, params);
        Ok(destination)
    }

    pub(super) fn attach_prefill_destination(
        &mut self,
        request_id: String,
        destination: AttachDestinationRequest,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
    ) {
        let Some(disagg) = self.disagg.as_mut() else {
            let _ = reply.send(Err(
                "Mooncake transfer manager is not configured".to_string()
            ));
            return;
        };
        if let Some(exported) = disagg.exported_prefills.get(&request_id) {
            if exported.transfer_started {
                let _ = reply.send(Err("duplicate prefill destination".to_string()));
                return;
            }
            if Instant::now() >= exported.expires_at {
                let _ = reply.send(Err("prefill export expired".to_string()));
                return;
            }
        } else {
            if disagg.pending_destinations.contains_key(&request_id) {
                let _ = reply.send(Err("duplicate prefill destination".to_string()));
                return;
            }
            disagg.pending_destinations.insert(
                request_id,
                PendingDestination {
                    destination,
                    reply,
                    expires_at: Instant::now() + IDLE_TRANSFER_TIMEOUT,
                },
            );
            return;
        }
        self.start_attached_transfer(request_id, destination, reply);
    }

    pub(super) fn finish_kv_transfer(
        &mut self,
        request_id: &str,
        result: Result<TransferReceipt, String>,
    ) {
        if let Some(exported) = self
            .disagg
            .as_mut()
            .and_then(|disagg| disagg.exported_prefills.remove(request_id))
        {
            let _ = exported.completion.send(result);
        }
    }

    pub(super) fn collect_abandoned_prefills(&mut self) {
        let Some(disagg) = self.disagg.as_mut() else {
            return;
        };
        let now = Instant::now();
        for (_, pending) in disagg
            .pending_destinations
            .extract_if(|_, pending| pending.reply.is_closed() || now >= pending.expires_at)
        {
            let _ = pending
                .reply
                .send(Err("prefill destination expired".to_string()));
        }
        for (_, exported) in disagg.exported_prefills.extract_if(|_, exported| {
            !exported.transfer_started
                && (exported.completion.is_closed() || now >= exported.expires_at)
        }) {
            let _ = exported
                .completion
                .send(Err("prefill export expired".to_string()));
        }
        self.prefill_tasks.retain(|task| {
            task.pending_kv_export
                .as_ref()
                .is_none_or(|export| !export.completion.is_closed())
        });
        for pipe in &mut self.pipe {
            pipe.decode_tasks.retain(|task| {
                task.pending_kv_export.as_ref().is_none_or(|export| {
                    !export.completion.is_closed() || task.pending_sample.is_some()
                })
            });
        }
    }

    fn start_attached_transfer(
        &mut self,
        request_id: String,
        destination: AttachDestinationRequest,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
    ) {
        if let Err(error) = self.start_kv_transfer(request_id.clone(), destination, reply) {
            self.finish_kv_transfer(&request_id, Err(error));
        }
    }

    fn start_kv_transfer(
        &mut self,
        request_id: String,
        destination: AttachDestinationRequest,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
    ) -> Result<(), String> {
        let Some(disagg) = self.disagg.as_mut() else {
            let error = "Mooncake transfer manager is not configured".to_string();
            let _ = reply.send(Err(error.clone()));
            return Err(error);
        };
        let Some(exported) = disagg.exported_prefills.get_mut(&request_id) else {
            let error = "prefill request is not ready".to_string();
            let _ = reply.send(Err(error.clone()));
            return Err(error);
        };
        let prepared = (|| -> Result<_, String> {
            let layout = &disagg.cache_layout;
            destination.validate(&exported.params.processed_tokens, layout)?;

            let pages = transfer_pages(
                &disagg.kv_cache_arenas,
                &exported.params.page_map,
                &destination,
                layout,
            )?;
            let transferred_bytes = pages.iter().try_fold(0_u64, |bytes, page| {
                bytes
                    .checked_add(page.length)
                    .ok_or_else(|| "transfer byte count overflows".to_string())
            })?;
            let receipt = TransferReceipt {
                version: 1,
                request_id: request_id.clone(),
                status: "completed".to_string(),
                transferred_tokens: destination.destination.prefill_token_count,
                transferred_bytes,
                first_token: exported.first_token,
                finished: exported.finished,
            };
            Ok((pages, receipt))
        })();
        let (pages, receipt) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                let _ = reply.send(Err(error.clone()));
                return Err(error);
            }
        };
        let manager = &disagg.transfer_manager;
        match manager.submit(TransferWork {
            request_id,
            endpoint: destination.destination.mooncake.endpoint,
            pages,
            receipt,
            reply,
        }) {
            Ok(()) => {
                exported.transfer_started = true;
                Ok(())
            }
            Err((error, work)) => {
                let _ = work.reply.send(Err(error.clone()));
                Err(error)
            }
        }
    }

    pub(super) fn start_decode(
        &mut self,
        request_id: &str,
        receipt: TransferReceipt,
    ) -> Result<(), String> {
        if receipt.version != 1 || receipt.request_id != request_id || receipt.status != "completed"
        {
            return Err("prefill returned an invalid transfer receipt".to_string());
        }
        let disagg = self
            .disagg
            .as_mut()
            .ok_or_else(|| "decode request is not prepared".to_string())?;
        let session = disagg
            .decode_sessions
            .remove(request_id)
            .ok_or_else(|| "decode request is not prepared".to_string())?;
        if receipt.transferred_tokens != session.pos as usize {
            disagg
                .decode_sessions
                .insert(request_id.to_string(), session);
            return Err("KV transfer receipt has the wrong token count".to_string());
        }
        self.install_decode_cache(&session)?;
        self.commit_first_token(session, receipt.first_token, receipt.finished);
        Ok(())
    }

    fn install_decode_cache(&mut self, params: &TaskParams) -> Result<(), String> {
        let pages: Vec<_> = params.page_map.iter().map(KVCachePage::page).collect();
        self.executor
            .install_cache_pages(params.cache_slot.slot(), &pages)
            .map_err(|error| error.to_string())
    }

    fn commit_first_token(
        &mut self,
        mut params: TaskParams,
        first_token: u32,
        prefill_finished: bool,
    ) {
        params.tokens_left = params.tokens_left.saturating_sub(1);
        let _ = params.response_sender.send(first_token);
        if prefill_finished
            || (!params.ignore_eos && self.executor.is_eos(first_token))
            || params.tokens_left == 0
        {
            return;
        }

        self.prefill_tasks.push_back(PrefillTask {
            prompt: VecDeque::from([first_token]),
            params,
            pending_kv_export: None,
        });
    }

    pub(super) fn collect_exported_prefills(&mut self) {
        if self.disagg.is_none() {
            return;
        }
        let mut completed = Vec::new();
        for pipe in &mut self.pipe {
            let mut index = 0;
            while index < pipe.decode_tasks.len() {
                let ready = pipe.decode_tasks[index]
                    .pending_kv_export
                    .as_ref()
                    .is_some_and(|export| export.first_token.is_some())
                    && pipe.decode_tasks[index].pending_sample.is_none();
                if !ready {
                    index += 1;
                    continue;
                }
                let task = pipe.decode_tasks.remove(index);
                let export = task
                    .pending_kv_export
                    .expect("ready prefill must have a pending KV export");
                let first_token = export
                    .first_token
                    .expect("ready prefill must have a sampled token");
                if !export.completion.is_closed() {
                    completed.push((task.params, export, first_token));
                }
            }
        }

        if completed.is_empty() {
            return;
        }
        // Every ready export has retired its sampled result. Fence all producer
        // streams once before publishing any pages to a Mooncake worker. This
        // also covers destinations that attach after this collection.
        if let Err(error) = self.executor.synchronize_cache_writes() {
            let error = error.to_string();
            for (_, export, _) in completed {
                if let Some(pending) = self
                    .disagg
                    .as_mut()
                    .expect("PD state required")
                    .pending_destinations
                    .remove(&export.request_id)
                {
                    let _ = pending.reply.send(Err(error.clone()));
                }
                let _ = export.completion.send(Err(error.clone()));
            }
            return;
        }

        for (params, export, first_token) in completed {
            let finished = params.tokens_left == 0
                || (!params.ignore_eos && self.executor.is_eos(first_token));
            let request_id = export.request_id;
            self.disagg
                .as_mut()
                .expect("PD state required")
                .exported_prefills
                .insert(
                    request_id.clone(),
                    ExportedPrefill {
                        params,
                        completion: export.completion,
                        first_token,
                        finished,
                        transfer_started: false,
                        expires_at: Instant::now() + IDLE_TRANSFER_TIMEOUT,
                    },
                );
            if let Some(pending) = self
                .disagg
                .as_mut()
                .expect("PD state required")
                .pending_destinations
                .remove(&request_id)
            {
                self.start_attached_transfer(request_id, pending.destination, pending.reply);
            }
        }
    }
}

fn build_decode_destination(
    prompt_tokens: &[u32],
    pages: &[KVCachePage],
    arenas: &[KVCacheArena],
    layout: &CacheLayout,
    endpoint: &str,
) -> Result<Destination, String> {
    let prefill_tokens = prompt_tokens.len();
    let ranks = arenas
        .iter()
        .map(|arena| {
            let pages = pages
                .iter()
                .enumerate()
                .map(|(logical_page, page)| {
                    let address = arena
                        .page_address(page.page())
                        .ok_or_else(|| "decode cache page address is invalid".to_string())?;
                    Ok(DestinationPage {
                        logical_page: logical_page as u32,
                        physical_page: page
                            .page()
                            .try_into()
                            .map_err(|_| "physical page does not fit u32".to_string())?,
                        address: format!("0x{address:x}"),
                        valid_tokens: (prefill_tokens - logical_page * TOKENS_PER_PAGE)
                            .min(TOKENS_PER_PAGE) as u32,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(DestinationRank {
                rank: arena.rank as u32,
                pages,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Destination {
        prompt_token_count: prompt_tokens.len(),
        prefill_token_count: prefill_tokens,
        prompt_token_digest: prompt_token_digest(prompt_tokens),
        layout: layout.clone(),
        mooncake: MooncakeDestination {
            endpoint: endpoint.to_string(),
            ranks,
        },
    })
}

#[cfg(test)]
mod tests {
    use rand::Rng;

    use super::*;

    #[test]
    fn decode_rng_matches_prompt_draw_replay_at_block_boundaries() {
        for seed in [0, u64::MAX] {
            for prompt_tokens in [1, 15, 16, 17, 63, 64, 65, 16_385, 262_144] {
                let mut replay = ChaCha20Rng::seed_from_u64(seed);
                for _ in 0..prompt_tokens {
                    let _: f32 = replay.random_range(0.0..=1.);
                }

                let mut skipped = rng_after_prefill(seed, prompt_tokens);
                assert_eq!(skipped.get_word_pos(), replay.get_word_pos());
                for _ in 0..8 {
                    assert_eq!(
                        skipped.random_range(0.0..=1.),
                        replay.random_range(0.0..=1.)
                    );
                }
            }
        }
    }
}
