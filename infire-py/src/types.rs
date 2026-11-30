use pyo3::prelude::*;

/// Sampling parameters for text generation.
#[pyclass]
#[derive(Clone, Debug)]
pub struct SamplingParams {
    #[pyo3(get, set)]
    pub temperature: f32,
    #[pyo3(get, set)]
    pub top_k: u32,
    #[pyo3(get, set)]
    pub top_p: f32,
    #[pyo3(get, set)]
    pub max_tokens: usize,
    #[pyo3(get, set)]
    pub presence_penalty: Option<f32>,
    #[pyo3(get, set)]
    pub repetition_penalty: Option<f32>,
    #[pyo3(get, set)]
    pub frequency_penalty: Option<f32>,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl SamplingParams {
    #[new]
    #[pyo3(signature = (
        temperature = 0.6,
        top_k = None,
        top_p = None,
        max_tokens = 256,
        presence_penalty = None,
        repetition_penalty = None,
        frequency_penalty = None,
        seed = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        temperature: f32,
        top_k: Option<u32>,
        top_p: Option<f32>,
        max_tokens: usize,
        presence_penalty: Option<f32>,
        repetition_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        seed: Option<u64>,
    ) -> Self {
        Self {
            temperature,
            top_k: top_k.unwrap_or(u32::MAX),
            top_p: top_p.unwrap_or(1.0),
            max_tokens,
            presence_penalty,
            repetition_penalty,
            frequency_penalty,
            seed,
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: u32::MAX,
            top_p: 1.0,
            max_tokens: 256,
            presence_penalty: None,
            repetition_penalty: None,
            frequency_penalty: None,
            seed: None,
        }
    }
}

/// Usage statistics for a generation.
#[pyclass]
#[derive(Clone)]
pub struct Usage {
    #[pyo3(get)]
    pub prompt_tokens: usize,
    #[pyo3(get)]
    pub generated_tokens: usize,
    #[pyo3(get)]
    pub cached_tokens: usize,
}

/// Response from chat() containing text and usage metrics.
#[pyclass]
#[derive(Clone)]
pub struct ChatResponse {
    #[pyo3(get)]
    pub text: String,
    #[pyo3(get)]
    pub usage: Usage,
}
