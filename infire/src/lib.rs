mod arch;
mod cache;
mod cuda;
mod rope;

pub use arch::kimi_fp8_cache_enabled;
pub use cache::{KVCachePage, KVCacheSlot, KVPageManager};
pub use cuda::{
    CudaPrefillPolicy, FP8_FA3_MIN_CONTEXT, disable_graph_capture, new_cuda_executor,
    validate_kimi_h200_profile,
};

use thiserror::Error;

pub const TOKENS_PER_PAGE: usize = 64;

pub type Result<T> = std::result::Result<T, InfireError>;

#[cfg(feature = "disagg-pd")]
/// Describes one GPU KV-cache allocation registered with Mooncake for disaggregated transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KVCacheArena {
    pub rank: usize,
    pub address: u64,
    pub length: usize,
    pub page_bytes: usize,
}

#[cfg(feature = "disagg-pd")]
impl KVCacheArena {
    pub fn page_count(self) -> usize {
        if self.page_bytes == 0 {
            return 0;
        }
        self.length / self.page_bytes
    }

    pub fn page_address(self, physical_page: usize) -> Option<u64> {
        if physical_page >= self.page_count() {
            return None;
        }

        let offset = physical_page.checked_mul(self.page_bytes)?;
        self.address.checked_add(offset.try_into().ok()?)
    }
}

#[derive(Error, Debug)]
pub enum InfireError {
    #[error("Model bundle error {0}")]
    ModelBundleError(#[from] infire_model_bundle::Error),
    #[error("Compilation error {0}")]
    CompilationError(#[from] cuda_jit::CudaJitError),
    #[error("FA3 direct error {0}")]
    Fa3DirectError(String),
    #[error("Invalid execution configuration: {0}")]
    InvalidExecutionConfig(String),
}

pub enum BatchInstruction {
    Token {
        token: u32,
        position: u32,
        prefill: bool,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        rand: f32,
        cache_slot: u16,
        cache_page: Option<usize>,

        presence_penalty: Option<f32>,
        repetition_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        penalty_tokens: Option<Vec<u32>>,
    },
    Continue {
        slot: u32,
        /// Current sequence position, used only by host-side batch scheduling.
        position: u32,
        rand: f32,
        cache_page: Option<usize>,
        penalty_tokens: Option<Vec<u32>>,
    },
}

/// Complete host-owned lineage for one [`BatchInstruction::Continue`] row.
///
/// This is an additive submission side channel rather than part of
/// [`BatchInstruction`], keeping existing instruction construction source-compatible.
/// Executors that advertise support use `submitted_batch_row` to associate this
/// scalar with exactly one row of the next public submission. All values describe
/// the state that row must process now: `position` is exact (not a predecessor
/// position), and `latest_token` is the latest sampled token owned by that task.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuationState {
    pub submitted_batch_row: usize,
    pub latest_token: u32,
    pub position: u32,
    pub cache_slot: u16,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub use_penalties: bool,
}

pub trait ModelExecutor {
    /// Whether this executor requires complete host-owned state for every
    /// [`BatchInstruction::Continue`] row. The default is false for source and
    /// behavior compatibility with existing third-party executors.
    ///
    /// A capable direct caller must call [`ModelExecutor::set_continuation_state`]
    /// immediately before each public `do_forward` submission, including with an
    /// empty slice for empty or Token-only submissions. The side channel is
    /// submission-scoped: every Continue row must have exactly one state with a
    /// unique in-range `submitted_batch_row`, and Token rows must have none.
    fn supports_explicit_continuation_state(&self) -> bool {
        false
    }

    /// Copy complete host-owned continuation state for the next public
    /// [`ModelExecutor::do_forward`] call. Implementations that do not advertise
    /// support may ignore it. Supporting implementations must consume it exactly
    /// once and should fail closed on stale, missing, duplicate, or misaligned
    /// state instead of reconstructing a Continue row from unrelated device state.
    fn set_continuation_state(&mut self, _states: &[ContinuationState]) -> Result<()> {
        Ok(())
    }

    /// Try to retire the oldest pending public submission before the caller
    /// constructs its next batch, without enqueuing or launching a replacement.
    /// This capability is defined only for `pipeline_depth() == 1`, where that
    /// result is the executor's sole pending slot. Callers must not invoke it at
    /// larger pipeline depths, and implementations must return `Ok(None)` at
    /// larger depths if called directly. The default implementation is the
    /// backward-compatible PP1 opt-out (`Ok(None)`); supporting implementations
    /// use this only as direct retirement of their sole pending slot.
    ///
    /// `Ok(Some(extent))` means exactly one caller-visible retirement was
    /// synchronized as needed, copied into `dst`, and removed from the executor's
    /// public result FIFO. `extent` has the same exclusive sampled-slot semantics
    /// as [`ModelExecutor::do_forward`]. The next `do_forward` must not return that
    /// retirement again; when this hook consumed the only delayed slot, that call
    /// submits its batch normally and returns zero for the now-absent prior output.
    /// This hook must not consume submission-scoped hints such as the pending MoE
    /// profile.
    ///
    /// `Ok(None)` means the implementation does not support direct retirement in
    /// its current configuration. It must leave executor state and `dst` unchanged,
    /// allowing the caller to retain the normal `do_forward` delayed-retirement
    /// cadence. Implementations should return an error, rather than `None`, if they
    /// support the hook but are called without a pending retirement.
    fn retire_pending_result(&mut self, _dst: &mut [u32]) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Forward the inference pipe, submit a new batch of tasks, and read the results
    /// for the retiring previous submission. Returns the exclusive output-slot extent
    /// populated by that submission (zero when it sampled no rows); sampled rows may be
    /// sparse below that extent. The result is delayed by `pipeline_depth()` public
    /// submissions, including initial/empty submissions. Callers must associate output
    /// slots with that retiring submission rather than with newly submitted work.
    fn do_forward(
        &mut self,
        new_batch: &[BatchInstruction],
        prev_result: &mut [u32],
    ) -> Result<usize>;
    fn is_eos(&self, token: u32) -> bool;

    fn max_task_pages(&self) -> usize;

    fn max_task_tokens(&self) -> usize;

    fn max_batch_sz(&self) -> usize;

    fn pipeline_depth(&self) -> usize;

    fn reserve_slot(&mut self) -> Option<KVCacheSlot>;

    fn reserve_page(&mut self, position: usize) -> Option<KVCachePage>;

    /// Exposes GPU KV cache arenas for direct transfer.
    #[cfg(feature = "disagg-pd")]
    fn cache_arenas(&self) -> Result<Vec<KVCacheArena>> {
        Err(InfireError::InvalidExecutionConfig(
            "executor does not expose disaggregated KV cache arenas".to_string(),
        ))
    }

    /// Completes cache writes before RDMA reads exported pages.
    #[cfg(feature = "disagg-pd")]
    fn synchronize_cache_writes(&self) -> Result<()> {
        Err(InfireError::InvalidExecutionConfig(
            "executor does not support disaggregated KV cache export".to_string(),
        ))
    }

    /// Requires native owner-context ordering for imported RDMA writes at startup.
    #[cfg(feature = "disagg-pd")]
    fn validate_cache_import_visibility(&self) -> Result<()> {
        Err(InfireError::InvalidExecutionConfig(
            "executor does not support imported GPUDirect cache visibility".to_string(),
        ))
    }

    /// Installs imported physical cache pages for a decode slot.
    #[cfg(feature = "disagg-pd")]
    fn install_cache_pages(&mut self, _slot: u16, _pages: &[usize]) -> Result<()> {
        Err(InfireError::InvalidExecutionConfig(
            "executor does not support imported KV cache pages".to_string(),
        ))
    }

    fn pages_required(&self, position: usize, remaining_prompt_len: usize) -> usize;

    fn availabe_pages(&self) -> usize;

    fn total_pages(&self) -> usize;
}

#[cfg(test)]
pub mod test {
    use infire_model_bundle::{
        ActivationType, DType, Llama3SpecificConfig, ModelConfig, ModelType, RopeScalingConfig,
        RopeScalingLLama3,
    };

    pub fn llama_3_mock_cfg() -> ModelConfig {
        ModelConfig {
            model_type: ModelType::Llama,
            attention_dropout: 0.0,
            bos_token_id: 128000,
            eos_token_id: vec![128001, 128008, 128009],
            hidden_act: ActivationType::Silu,
            hidden_size: 4096,
            initializer_range: 0.02,
            intermediate_size: 14336,
            max_position_embeddings: 131072,
            mlp_bias: Some(false),
            num_attention_heads: 32,
            num_hidden_layers: 32,
            num_key_value_heads: 8,
            rms_norm_eps: 1e-05,
            rope_scaling: Some(RopeScalingConfig::Llama3(RopeScalingLLama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            })),
            rope_theta: 500000.0,
            torch_dtype: DType::Bfloat16,
            use_cache: true,
            vocab_size: 128256,
            head_dim: None,
            llama3_specific: Some(Llama3SpecificConfig {
                tie_word_embeddings: false,
            }),
            llama4_specific: None,
            kimik2_specific: None,
        }
    }
}
