use std::collections::VecDeque;

use infire_crate::{
    BatchInstruction, ContinuationState, KVCachePage, KVCacheSlot, TOKENS_PER_PAGE,
};
use pyo3::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha20Rng;

use crate::ACTIVE_STREAM;
use crate::LLM;
use crate::types::Usage;

/// Internal state for token generation.
pub(crate) struct TokenGenState {
    pub prompt: VecDeque<u32>,
    pub prompt_len: usize,
    pub rng: ChaCha20Rng,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub tokens_left: usize,
    pub pos: u32,
    pub cache_slot: KVCacheSlot,
    pub page_map: Vec<KVCachePage>,
    pub processed_tokens: Vec<u32>,
    pub eos_reached: bool,
    pub prefill_complete: bool,
    pub out_toks: Vec<u32>,
    pub batch: Vec<BatchInstruction>,
}

/// A handle to an active generation that Python can poll
#[pyclass(unsendable)]
pub struct GenerationStream {
    pub(crate) state: Option<TokenGenState>,
}

#[pymethods]
impl GenerationStream {
    /// Get unique ID for this stream (for locking)
    fn stream_id(&self) -> u64 {
        self as *const Self as u64
    }

    /// Release the global lock if this stream holds it.
    /// Call this when done with the stream, especially if breaking early from poll loop.
    pub fn close(&mut self) {
        ACTIVE_STREAM.with(|lock| {
            if lock.get() == Some(self.stream_id()) {
                lock.set(None);
            }
        });
        // Clean up state to release KV cache
        self.state = None;
    }

    /// Poll for the next token.
    ///
    /// IMPORTANT: Only one stream can poll at a time. The executor has internal
    /// state (batch_queue) that gets corrupted by concurrent access. This method
    /// will return an error if another stream is currently active.
    pub fn poll(&mut self, py: Python<'_>, llm: &mut LLM) -> PyResult<Option<String>> {
        // Check for concurrent access using global lock
        let stream_id = self.stream_id();
        let is_active = ACTIVE_STREAM.with(|lock| match lock.get() {
            Some(active_id) if active_id != stream_id => false,
            _ => {
                lock.set(Some(stream_id));
                true
            }
        });

        if !is_active {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Another generation stream is currently active. Only one stream can use the LLM at a time.",
            ));
        }

        // Clean up lock when stream completes
        let result = self.poll_internal(py, llm);
        if self.is_done() {
            ACTIVE_STREAM.with(|lock| {
                if lock.get() == Some(stream_id) {
                    lock.set(None);
                }
            });
        }
        result
    }

    fn poll_internal(&mut self, py: Python<'_>, llm: &mut LLM) -> PyResult<Option<String>> {
        if self.is_done() {
            return Ok(None);
        }

        let state = match self.state.as_mut() {
            Some(s) => s,
            None => return Ok(None),
        };

        // Handle prefill phase
        if !state.prefill_complete {
            let mut sampled = 0;
            while !state.prompt.is_empty() {
                state.batch.clear();
                let mut available = llm.batch_sz;

                while available > 0 && !state.prompt.is_empty() {
                    let position = state.pos;
                    let is_last = state.prompt.len() == 1;
                    let mut new_page = None;

                    if position % (TOKENS_PER_PAGE as u32) == 0 {
                        // Allocate a new page

                        if available < TOKENS_PER_PAGE && available < state.prompt.len() {
                            break;
                        }
                        let Some(page) = llm.executor.reserve_page(position as usize) else {
                            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                                "Insufficient KV cache pages available for prompt",
                            ));
                        };
                        new_page = Some(page.page());
                        state.page_map.push(page);
                    }

                    available -= 1;
                    let token = state
                        .prompt
                        .pop_front()
                        .expect("prompt queue should not be empty while in prefill loop");
                    state.pos += 1;
                    state.processed_tokens.push(token);

                    state.batch.push(BatchInstruction::Token {
                        token,
                        position,
                        prefill: !is_last,
                        temperature: state.temperature,
                        top_k: state.top_k,
                        top_p: state.top_p,
                        rand: state.rng.random_range(0.0..=1.),
                        cache_slot: state.cache_slot.slot(),
                        cache_page: new_page,
                        presence_penalty: state.presence_penalty,
                        repetition_penalty: state.repetition_penalty,
                        frequency_penalty: state.frequency_penalty,
                        penalty_tokens: (is_last
                            && (state.presence_penalty.is_some()
                                || state.repetition_penalty.is_some()
                                || state.frequency_penalty.is_some()))
                        .then(|| state.processed_tokens.clone()),
                    });

                    if is_last {
                        break;
                    }
                }

                state.batch.reverse();
                if llm.executor.supports_explicit_continuation_state() {
                    llm.executor.set_continuation_state(&[]).map_err(|e| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                    })?;
                }
                let result =
                    py.allow_threads(|| llm.executor.do_forward(&state.batch, &mut state.out_toks));
                match result {
                    Ok(extent) => sampled = extent,
                    Err(e) => {
                        self.state = None;
                        return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                            "{e}"
                        )));
                    }
                }
            }
            if llm.executor.supports_explicit_continuation_state() {
                while sampled == 0 {
                    llm.executor.set_continuation_state(&[]).map_err(|e| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                    })?;
                    sampled = py
                        .allow_threads(|| llm.executor.do_forward(&[], &mut state.out_toks))
                        .map_err(|e| {
                            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                        })?;
                }
            }
            state.prefill_complete = true;
            let token = state.out_toks[0];
            if sampled > 0 && !llm.executor.is_eos(token) {
                state.processed_tokens.push(token);
                let text = llm.tokenizer.decode(&[token], true).map_err(|e| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                })?;
                return Ok(Some(text));
            }
            return Ok(None);
        }

        // Generate one token per poll()
        state.batch.clear();
        let position = state.pos as usize;
        let mut new_page = None;

        if state.pos % (TOKENS_PER_PAGE as u32) == 0 {
            let Some(page) = llm.executor.reserve_page(position) else {
                return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                    "Insufficient KV cache pages available for generation",
                ));
            };
            new_page = Some(page.page());
            state.page_map.push(page);
        }

        // NOTE: Single-stream generation uses batch size of 1 to enable the poll() API.
        // This is simpler for now but may be optimized in the future for higher throughput.
        let position = state.pos;
        let use_penalties = state.presence_penalty.is_some()
            || state.repetition_penalty.is_some()
            || state.frequency_penalty.is_some();
        state.batch.push(BatchInstruction::Continue {
            slot: state.cache_slot.slot() as u32,
            position,
            rand: state.rng.random_range(0.0..=1.),
            cache_page: new_page,
            penalty_tokens: use_penalties.then(|| state.processed_tokens.clone()),
        });
        if llm.executor.supports_explicit_continuation_state() {
            let token = *state.processed_tokens.last().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                    "Continue has no owned latest token",
                )
            })?;
            llm.executor
                .set_continuation_state(&[ContinuationState {
                    submitted_batch_row: 0,
                    latest_token: token,
                    position,
                    cache_slot: state.cache_slot.slot(),
                    temperature: state.temperature,
                    top_k: state.top_k,
                    top_p: state.top_p,
                    presence_penalty: state.presence_penalty.unwrap_or(0.0),
                    repetition_penalty: state.repetition_penalty.unwrap_or(1.0),
                    frequency_penalty: state.frequency_penalty.unwrap_or(0.0),
                    use_penalties,
                }])
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        }
        state.tokens_left -= 1;
        state.pos += 1;

        let mut sampled = py
            .allow_threads(|| llm.executor.do_forward(&state.batch, &mut state.out_toks))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        if llm.executor.supports_explicit_continuation_state() {
            while sampled == 0 {
                llm.executor.set_continuation_state(&[]).map_err(|e| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                })?;
                sampled = py
                    .allow_threads(|| llm.executor.do_forward(&[], &mut state.out_toks))
                    .map_err(|e| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                    })?;
            }
        }

        if sampled > 0 {
            let token = state.out_toks[0];

            if llm.executor.is_eos(token) {
                state.eos_reached = true;
                Ok(None)
            } else {
                state.processed_tokens.push(token);
                let text = llm.tokenizer.decode(&[token], true).map_err(|e| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}"))
                })?;
                Ok(Some(text))
            }
        } else {
            Ok(None)
        }
    }

    /// Check if generation is complete
    pub fn is_done(&self) -> bool {
        match &self.state {
            None => true,
            Some(state) => state.eos_reached || state.tokens_left == 0,
        }
    }

    /// Get usage statistics for the completed generation
    pub fn usage(&self) -> Option<Usage> {
        self.state.as_ref().map(|state| Usage {
            prompt_tokens: state.prompt_len,
            generated_tokens: state.pos as usize - state.prompt_len,
            cached_tokens: 0,
        })
    }

    /// Enter context manager - returns self
    fn __enter__<'a>(slf: PyRef<'a, Self>) -> PyRef<'a, Self> {
        slf
    }

    /// Exit context manager - automatically releases the lock
    fn __exit__(
        &mut self,
        _exc_type: Option<PyObject>,
        _exc_value: Option<PyObject>,
        _traceback: Option<PyObject>,
    ) -> bool {
        self.close();
        false // Don't suppress exceptions
    }
}
