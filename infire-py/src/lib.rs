use std::cell::Cell;
use std::sync::Once;

use infire_crate::ModelExecutor;
use pyo3::prelude::*;

pub(crate) const MAX_TASKS: usize = 512;
pub(crate) const MAX_BATCH_SIZE: usize = 1536;

// Global lock to track active generation stream
// Only one stream can use the executor at a time due to internal batch_queue state
thread_local! {
    pub(crate) static ACTIVE_STREAM: Cell<Option<u64>> = const { Cell::new(None) };
}

mod inference;
mod llm;
mod types;

pub use inference::GenerationStream;
pub use llm::LLM;
pub use types::{ChatResponse, SamplingParams, Usage};

/// Wrapper to make executor Send for Python allow_threads() compatibility.
pub(crate) struct SendableExecutor(Box<dyn ModelExecutor>);

// SAFETY: This is safe because:
// 1. The executor is only accessed through &mut LLM, ensuring exclusive access
// 2. LLM is marked #[pyclass(unsendable)], preventing cross-thread sharing from Python
// 3. The Send bound is only needed for allow_threads() which releases GIL during CUDA ops
// 4. All executor operations are synchronized internally (CUDA streams/events)
unsafe impl Send for SendableExecutor {}

impl std::ops::Deref for SendableExecutor {
    type Target = dyn ModelExecutor;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl std::ops::DerefMut for SendableExecutor {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut *self.0
    }
}

fn install_panic_hook() {
    static HOOK_INSTALLED: Once = Once::new();
    HOOK_INSTALLED.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.clone()
            } else {
                "panic occurred".to_string()
            };

            eprintln!("Rust panic in infire: {}", payload);
            // Try to set the error on the Python side, the GIL might not be available.
            Python::with_gil(|py| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "Rust panic: {}",
                    payload
                ))
                .restore(py);
            });
        }));
    });
}

#[pymodule]
fn infire(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    install_panic_hook();
    m.add_class::<LLM>()?;
    m.add_class::<SamplingParams>()?;
    m.add_class::<GenerationStream>()?;
    m.add_class::<Usage>()?;
    m.add_class::<ChatResponse>()?;
    Ok(())
}
