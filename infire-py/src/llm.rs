use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use infire_crate::{CudaPrefillPolicy, new_cuda_executor};

use crate::inference::GenerationStream;
use crate::inference::TokenGenState;
use crate::types::{ChatResponse, SamplingParams, Usage};
use crate::{MAX_BATCH_SIZE, MAX_TASKS, SendableExecutor};

use infire_model_bundle::ModelBundle;
use pyo3::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use tokenizers::Tokenizer;

/// Chat-based LLM inference.
///
/// IMPORTANT: Only one GenerationStream can use the LLM at a time.
/// The executor has internal state (batch_queue) that gets corrupted if
/// multiple streams interleave do_forward() calls. This is different from
/// infire-server which uses a Batcher to build proper multi-task batches.
///
/// A global lock enforces this - attempting to poll a different stream while
/// one is active will raise an error. Use context manager or call close().
#[pyclass(unsendable)]
pub struct LLM {
    pub(crate) executor: SendableExecutor,
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) raw_tokenizer: Arc<Tokenizer>,
    pub(crate) max_context_window: usize,
    pub(crate) batch_sz: usize,
}

#[pymethods]
impl LLM {
    #[staticmethod]
    #[pyo3(signature = (model_path, max_model_len = None, pipeline_parallel_size = None))]
    fn load(
        model_path: PathBuf,
        max_model_len: Option<usize>,
        pipeline_parallel_size: Option<usize>,
    ) -> PyResult<Self> {
        let model_bundle = ModelBundle::open(&model_path)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;

        let tokenizer = model_bundle.tokenizer();
        let mut raw_tokenizer = (*tokenizer).clone();
        raw_tokenizer.set_encode_special_tokens(false);
        let raw_tokenizer = Arc::new(raw_tokenizer);

        let config = model_bundle.config();
        let max_context_window = max_model_len.unwrap_or(config.max_position_embeddings);

        let executor = new_cuda_executor(
            model_bundle,
            MAX_TASKS,
            MAX_BATCH_SIZE,
            None,
            pipeline_parallel_size,
            None,
            max_model_len,
            CudaPrefillPolicy::default(),
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;

        let batch_sz = executor.max_batch_sz();

        Ok(Self {
            executor: SendableExecutor(executor),
            tokenizer,
            raw_tokenizer,
            max_context_window,
            batch_sz,
        })
    }

    #[pyo3(signature = (prompt, sampling_params = None))]
    fn generate(
        &mut self,
        prompt: &str,
        sampling_params: Option<SamplingParams>,
    ) -> PyResult<GenerationStream> {
        let sampling_params = sampling_params.unwrap_or_default();

        // Encode prompt directly using raw tokenizer (no special tokens)
        let prompt_tokens: Vec<u32> = self
            .raw_tokenizer
            .encode(prompt, false)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?
            .get_ids()
            .to_vec();

        if prompt_tokens.len() >= self.max_context_window {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Prompt length {} exceeds max context window {}",
                prompt_tokens.len(),
                self.max_context_window
            )));
        }

        let tokens_left =
            (self.max_context_window - prompt_tokens.len()).min(sampling_params.max_tokens);

        let cache_slot = self.executor.reserve_slot().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("No available cache slots")
        })?;

        let rng = match sampling_params.seed {
            Some(seed) => ChaCha20Rng::seed_from_u64(seed),
            None => ChaCha20Rng::from_os_rng(),
        };

        let prompt_tokens_vec: VecDeque<u32> = prompt_tokens.clone().into_iter().collect();
        let prompt_len = prompt_tokens.len();
        let state = TokenGenState {
            prompt: prompt_tokens_vec,
            prompt_len,
            rng,
            temperature: sampling_params.temperature,
            top_k: sampling_params.top_k,
            top_p: sampling_params.top_p,
            presence_penalty: sampling_params.presence_penalty,
            repetition_penalty: sampling_params.repetition_penalty,
            frequency_penalty: sampling_params.frequency_penalty,
            tokens_left,
            pos: 0,
            cache_slot,
            page_map: Vec::new(),
            processed_tokens: Vec::with_capacity(prompt_len * 2),
            eos_reached: false,
            prefill_complete: false,
            out_toks: vec![0u32; self.batch_sz],
            batch: Vec::with_capacity(self.batch_sz),
        };

        Ok(GenerationStream { state: Some(state) })
    }

    #[pyo3(signature = (prompt, sampling_params = None))]
    fn chat(
        &mut self,
        py: Python<'_>,
        prompt: &str,
        sampling_params: Option<SamplingParams>,
    ) -> PyResult<ChatResponse> {
        let mut stream = self.generate(prompt, sampling_params)?;
        let mut full_text = String::new();

        while !stream.is_done() {
            if let Some(token) = stream.poll(py, self)? {
                full_text.push_str(&token);
            }
        }

        let usage = stream.usage().unwrap_or(Usage {
            prompt_tokens: 0,
            generated_tokens: 0,
            cached_tokens: 0,
        });

        Ok(ChatResponse {
            text: full_text,
            usage,
        })
    }
}
