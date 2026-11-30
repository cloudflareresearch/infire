pub mod batcher;
#[cfg(feature = "disagg-pd")]
#[path = "disaggregated/lib.rs"]
pub mod disaggregated;
#[cfg(feature = "disagg-pd")]
#[path = "disaggregated/mooncake.rs"]
pub mod mooncake;
pub mod schema;
pub mod service;
pub mod sse;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{fs, thread};

use anyhow::anyhow;
use async_trait::async_trait;
use clap::{Parser, ValueEnum};
use foundations::BootstrapResult;
use infire::{
    CudaPrefillPolicy, kimi_fp8_cache_enabled, new_cuda_executor, validate_kimi_h200_profile,
};
use infire_model_bundle::{ModelBundle, ModelType};
use tokenizers::Tokenizer;
#[cfg(not(feature = "disagg-pd"))]
use tokio::sync::mpsc::Sender;
use tokio::sync::mpsc::channel;
use tokio::sync::oneshot;

use self::batcher::Batcher;
#[cfg(feature = "disagg-pd")]
use self::disaggregated::{KimiCacheLayout, kimi_fp8_layout};
#[cfg(feature = "disagg-pd")]
use self::mooncake::MooncakeTransferManager;
use self::service::BatcherCommand;
use crate::schema::ChatTemplate;

pub mod reexports {
    pub use async_trait;
    pub use clap;
    pub use foundations;
    pub use http_body_util;
    pub use tokenizers;
    pub use tokio;
    pub use tokio_util;
}

// Prefill chunk size: 4096 measured best at 8k-context n=32 serving (302.9
// vs 254.4 tok/s at 2048; 8192 is no better). Bigger chunks amortize the
// per-layer prefill cost (latent re-materialization + kernel launches);
// decode rows riding along pay the chunk's latency either way.
const MAX_BATCH_TOKENS: usize = 4096;
const TASK_LIMIT: usize = 512;

#[cfg(not(feature = "disagg-pd"))]
pub type BatcherSenders = Sender<service::InfireTask>;

#[cfg(feature = "disagg-pd")]
pub use self::disaggregated::BatcherSenders;

#[async_trait]
pub trait InfireServer {
    type ServerArgs: clap::Args;

    async fn start(
        args: Self::ServerArgs,
        #[cfg(feature = "disagg-pd")] execution_mode: ExecutionMode,
        chat_template: Arc<ChatTemplate<'static>>,
        tokenizer: Arc<Tokenizer>,
        raw_tokenizer: Arc<Tokenizer>,
        senders: BatcherSenders,
        max_context_window: usize,
        ready: Option<oneshot::Sender<SocketAddr>>,
    ) -> BootstrapResult<()>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum ExecutionMode {
    Prefill,
    #[default]
    Decode,
}

struct KimiExecutionPolicy {
    separate_prefill_jobs: bool,
    enable_native_prefill: bool,
}

fn kimi_execution_policy(
    model_type: ModelType,
    execution_mode: ExecutionMode,
    kimi_fp8: bool,
) -> KimiExecutionPolicy {
    // Even with FP8 KV, decode mode merges short prompts so their generated
    // tokens form one cohort. FP8 independently enables the native prefill
    // kernel; only dedicated prefill mode separates jobs across PP stages.
    KimiExecutionPolicy {
        separate_prefill_jobs: model_type == ModelType::KimiK2
            && execution_mode == ExecutionMode::Prefill,
        enable_native_prefill: model_type != ModelType::KimiK2
            || execution_mode == ExecutionMode::Prefill
            || kimi_fp8,
    }
}

#[cfg(feature = "disagg-pd")]
fn validate_disaggregated_cache(
    is_disaggregated: bool,
    fp8_cache: bool,
    bf16_fa3_override: bool,
) -> BootstrapResult<()> {
    if !is_disaggregated {
        return Ok(());
    }
    if !fp8_cache {
        return Err(anyhow!(
            "disaggregated KV transfer requires INFIRE_KIMI_FP8_KV_CACHE=1"
        ));
    }
    if bf16_fa3_override {
        return Err(anyhow!(
            "disaggregated KV transfer requires INFIRE_MLA_PREFILL_BF16_FA3=0 or unset"
        ));
    }
    Ok(())
}

fn valid_kimi_profile(
    execution_mode: ExecutionMode,
    tensor_parallelism: usize,
    pipeline_parallelism: usize,
    max_batch_tokens: usize,
) -> bool {
    match execution_mode {
        ExecutionMode::Prefill => matches!(
            (tensor_parallelism, pipeline_parallelism, max_batch_tokens),
            (8, 1, 49_152) | (8, 1, 50_176) | (4, 2, 16_384) | (4, 2, 32_768)
        ),
        ExecutionMode::Decode => {
            (tensor_parallelism, pipeline_parallelism, max_batch_tokens) == (8, 1, 4_096)
        }
    }
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub(crate) struct Args<S: clap::Args> {
    /// Path to the model files, typically a HF repo.
    #[arg(long, env = "MODEL_PATH")]
    pub(crate) model_path: PathBuf,

    #[arg(long, env = "MAX_MODEL_LEN")]
    pub(crate) max_model_len: Option<usize>,

    #[command(flatten)]
    pub(crate) service_args: S,

    #[arg(long, env = "PIPELINE_PARALLEL_SIZE")]
    pub(crate) pipeline_parallel_size: Option<usize>,

    #[arg(long, env = "TENSOR_PARALLEL_SIZE")]
    pub(crate) tensor_parallel_size: Option<usize>,

    #[arg(long, env = "INFIRE_EXECUTION_MODE", value_enum, default_value_t)]
    pub(crate) execution_mode: ExecutionMode,
    #[cfg(feature = "disagg-pd")]
    /// Private address advertised to the other Mooncake node
    #[arg(long)]
    pub(crate) mooncake_peer_name: Option<String>,

    #[cfg(feature = "disagg-pd")]
    /// HCA for Mooncake RDMA transfers (one name or one per GPU rank)
    #[arg(long, default_value = "ibp0")]
    pub(crate) mooncake_hca: String,

    #[arg(long, env = "CHAT_TEMPLATE")]
    pub(crate) chat_template: Option<PathBuf>,
}

pub async fn bootstrap_with_args<S: InfireServer>(
    model_path: PathBuf,
    max_model_len: Option<usize>,
    tensor_parallelism: Option<usize>,
    pipeline_parallelism: Option<usize>,
    execution_mode: ExecutionMode,
    #[cfg(feature = "disagg-pd")] mooncake_peer_name: Option<String>,
    #[cfg(feature = "disagg-pd")] mooncake_hca: String,
    chat_template: Option<String>,
    service_args: S::ServerArgs,
    ready_on_port: Option<oneshot::Sender<SocketAddr>>,
) -> BootstrapResult<()> {
    let (model_bundle, parse_time) = measure_time(|| ModelBundle::open(&model_path));

    let model_bundle = model_bundle
        .map_err(|err| anyhow!("failed to parse model files {:?}: {err}", model_path))?;

    let config = model_bundle.config();
    #[cfg(feature = "disagg-pd")]
    assert_eq!(
        config.model_type,
        ModelType::KimiK2,
        "disagg-pd requires a Kimi K2 model"
    );
    let kimi_fp8 = config.model_type == ModelType::KimiK2 && kimi_fp8_cache_enabled();
    #[cfg(feature = "disagg-pd")]
    validate_disaggregated_cache(
        mooncake_peer_name.is_some(),
        kimi_fp8,
        std::env::var_os("INFIRE_MLA_PREFILL_BF16_FA3").is_some_and(|value| value != "0"),
    )?;

    println!("Model parsed in {parse_time:#?}");

    let tokenizer = model_bundle.tokenizer();

    let mut raw_tokenizer = (*tokenizer).clone();
    raw_tokenizer.set_encode_special_tokens(false);
    let raw_tokenizer = Arc::new(raw_tokenizer);

    let max_context_window = max_model_len
        .unwrap_or(config.max_position_embeddings)
        .min(config.max_position_embeddings);

    let bos_str = raw_tokenizer
        .id_to_token(config.bos_token_id as _)
        .expect("bos token present in tokenizer");

    let chat_template = if let Some(template) = chat_template {
        template
    } else {
        model_bundle.chat_template().to_string()
    };

    let chat_template = Arc::new(ChatTemplate::new(
        chat_template,
        bos_str,
        config.model_type,
    )?);

    let (admission_sender, mut receiver) = channel::<BatcherCommand>(256);
    #[cfg(feature = "disagg-pd")]
    let (control_sender, control_receiver) = channel::<BatcherCommand>(256);

    let (ready, is_ready) = oneshot::channel::<()>();

    let max_batch_tokens = match std::env::var("INFIRE_MAX_BATCH_TOKENS") {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|err| anyhow!("invalid INFIRE_MAX_BATCH_TOKENS={value:?}: {err}"))?,
        Err(std::env::VarError::NotPresent) => MAX_BATCH_TOKENS,
        Err(err) => return Err(anyhow!("invalid INFIRE_MAX_BATCH_TOKENS: {err}")),
    };
    let task_limit = match std::env::var("INFIRE_TASK_LIMIT") {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|err| anyhow!("invalid INFIRE_TASK_LIMIT={value:?}: {err}"))?,
        Err(std::env::VarError::NotPresent) => TASK_LIMIT,
        Err(err) => return Err(anyhow!("invalid INFIRE_TASK_LIMIT: {err}")),
    };

    // Prefill and mixed submissions are already excluded by exact CUDA graph
    // admission. Keep decode-only graph replay for standalone prefill tails.
    #[cfg(feature = "disagg-pd")]
    let is_disaggregated = mooncake_peer_name.is_some();
    let KimiExecutionPolicy {
        separate_prefill_jobs,
        enable_native_prefill,
    } = kimi_execution_policy(config.model_type, execution_mode, kimi_fp8);
    #[cfg(feature = "disagg-pd")]
    let kimi_layout = KimiCacheLayout::from_model_config(config).map_err(anyhow::Error::msg)?;
    if config.model_type == ModelType::KimiK2 {
        let tp = tensor_parallelism.unwrap_or(1);
        let pp = pipeline_parallelism.unwrap_or(1);
        #[cfg(feature = "disagg-pd")]
        if is_disaggregated
            && !matches!(
                (execution_mode, pp),
                (ExecutionMode::Prefill, 2) | (ExecutionMode::Decode, 1)
            )
        {
            return Err(anyhow!(
                "disaggregated Kimi requires prefill PP2 and decode PP1; got {execution_mode:?} pp={pp}"
            ));
        }
        if !valid_kimi_profile(execution_mode, tp, pp, max_batch_tokens) {
            return Err(anyhow!(
                "Kimi {execution_mode:?} mode requires TP8/PP1 with INFIRE_MAX_BATCH_TOKENS=49152 or 50176, TP4/PP2 with INFIRE_MAX_BATCH_TOKENS=16384 or 32768 for prefill, or TP8/PP1 with INFIRE_MAX_BATCH_TOKENS=4096 for decode; got tp={tp}, pp={pp}, max_batch_tokens={max_batch_tokens}",
            ));
        }
        validate_kimi_h200_profile(tp * pp, execution_mode == ExecutionMode::Decode)
            .map_err(|err| anyhow!(err))?;
        println!("Execution mode: {execution_mode:?}");
    }
    #[cfg(feature = "disagg-pd")]
    let model_sender = control_sender.clone();
    #[cfg(feature = "disagg-pd")]
    let runtime_handle = tokio::runtime::Handle::current();
    let model_thread = {
        thread::spawn(move || -> BootstrapResult<()> {
            let (executor, model_load_time) = measure_time(|| {
                new_cuda_executor(
                    model_bundle,
                    task_limit,
                    max_batch_tokens,
                    tensor_parallelism,
                    pipeline_parallelism,
                    None,
                    max_model_len,
                    CudaPrefillPolicy {
                        enable_native_prefill,
                    },
                )
            });
            let executor = executor?;

            println!("Model loaded in {model_load_time:#?};");

            #[cfg(feature = "disagg-pd")]
            let batcher = match mooncake_peer_name {
                Some(peer_name) => {
                    let arenas = executor.cache_arenas()?;
                    if execution_mode == ExecutionMode::Decode {
                        executor.validate_cache_import_visibility()?;
                    }
                    let layout =
                        kimi_fp8_layout(kimi_layout, &arenas, pipeline_parallelism.unwrap_or(1))
                            .map_err(anyhow::Error::msg)?;
                    let manager = MooncakeTransferManager::start(
                        peer_name,
                        mooncake_hca,
                        arenas.clone(),
                        model_sender,
                    )
                    .map_err(anyhow::Error::msg)?;
                    println!("Mooncake endpoint: {}", manager.endpoint());
                    Batcher::new_with_kv_transfer(
                        executor,
                        separate_prefill_jobs,
                        layout,
                        arenas,
                        manager,
                    )
                }
                None => Batcher::new(executor, separate_prefill_jobs),
            };
            #[cfg(not(feature = "disagg-pd"))]
            let mut batcher = Batcher::new(executor, separate_prefill_jobs);

            ready
                .send(())
                .map_err(|_| anyhow!("model readiness receiver dropped"))?;

            // At this point everything needed was allocated and we sent a signal to the main thread that everything is Ok
            #[cfg(feature = "disagg-pd")]
            let mut batcher = batcher.with_control_channel(control_receiver, runtime_handle);

            loop {
                if let Err(err) = batcher.forward(&mut receiver) {
                    eprintln!("Batcher forward failed: {err:?}");
                    return Err(err);
                }
            }
        })
    };

    match is_ready.await {
        Ok(_) => println!("Ready to handle requests"),
        Err(_) => {
            return join_model_thread(model_thread);
        }
    };

    S::start(
        service_args,
        #[cfg(feature = "disagg-pd")]
        execution_mode,
        chat_template,
        tokenizer,
        raw_tokenizer,
        #[cfg(feature = "disagg-pd")]
        BatcherSenders {
            admission: admission_sender,
            #[cfg(feature = "disagg-pd")]
            control: control_sender,
        },
        #[cfg(not(feature = "disagg-pd"))]
        admission_sender,
        max_context_window,
        ready_on_port,
    )
    .await?;

    join_model_thread(model_thread)
}

pub async fn bootstrap<S: InfireServer>() -> BootstrapResult<()> {
    let args = Args::<S::ServerArgs>::parse();

    let chat_template = args.chat_template.map(fs::read_to_string).transpose()?;

    bootstrap_with_args::<S>(
        args.model_path,
        args.max_model_len,
        args.tensor_parallel_size,
        args.pipeline_parallel_size,
        args.execution_mode,
        #[cfg(feature = "disagg-pd")]
        args.mooncake_peer_name,
        #[cfg(feature = "disagg-pd")]
        args.mooncake_hca,
        chat_template,
        args.service_args,
        None,
    )
    .await
}

fn join_model_thread(model_thread: thread::JoinHandle<BootstrapResult<()>>) -> BootstrapResult<()> {
    model_thread.join().map_err(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic payload");
        anyhow!("model thread panicked: {message}")
    })?
}

fn measure_time<T, F: FnOnce() -> T>(f: F) -> (T, Duration) {
    let start = Instant::now();

    let r = f();

    (r, start.elapsed())
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn panicking_model_thread_returns_bootstrap_error() {
        let model_thread = thread::spawn(|| -> BootstrapResult<()> {
            std::panic::panic_any(String::from("model load panicked"));
        });

        let error = join_model_thread(model_thread).unwrap_err();
        assert_eq!(
            error.to_string(),
            "model thread panicked: model load panicked"
        );
    }

    #[test]
    fn kimi_profiles_are_locked() {
        assert!(valid_kimi_profile(ExecutionMode::Prefill, 8, 1, 49_152));
        assert!(valid_kimi_profile(ExecutionMode::Prefill, 8, 1, 50_176));
        assert!(valid_kimi_profile(ExecutionMode::Prefill, 4, 2, 16_384));
        assert!(valid_kimi_profile(ExecutionMode::Prefill, 4, 2, 32_768));
        assert!(!valid_kimi_profile(ExecutionMode::Prefill, 4, 2, 24_576));
        assert!(valid_kimi_profile(ExecutionMode::Decode, 8, 1, 4_096));
        assert!(!valid_kimi_profile(ExecutionMode::Prefill, 4, 2, 49_152));
        assert!(!valid_kimi_profile(ExecutionMode::Prefill, 8, 1, 32_768));
        assert!(!valid_kimi_profile(ExecutionMode::Decode, 4, 2, 4_096));
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn disaggregated_cache_rejects_bf16_without_restricting_standalone() {
        assert!(validate_disaggregated_cache(true, true, false).is_ok());
        assert!(validate_disaggregated_cache(true, false, false).is_err());
        assert!(validate_disaggregated_cache(true, true, true).is_err());
        assert!(validate_disaggregated_cache(false, false, true).is_ok());
    }

    #[test]
    fn kimi_decode_merges_short_prefill_jobs_even_with_fp8_cache() {
        let prefill = kimi_execution_policy(ModelType::KimiK2, ExecutionMode::Prefill, false);
        assert!(prefill.separate_prefill_jobs);
        assert!(prefill.enable_native_prefill);

        let bf16_decode = kimi_execution_policy(ModelType::KimiK2, ExecutionMode::Decode, false);
        assert!(!bf16_decode.separate_prefill_jobs);
        assert!(!bf16_decode.enable_native_prefill);

        let fp8_decode = kimi_execution_policy(ModelType::KimiK2, ExecutionMode::Decode, true);
        assert!(!fp8_decode.separate_prefill_jobs);
        assert!(fp8_decode.enable_native_prefill);
    }
}
