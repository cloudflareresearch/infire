mod kimi_k2;
mod llama3;
mod llama4;
mod qwen2;

use std::collections::HashSet;

use cuda_jit::{DevicePtr, Stream};
use infire_model_bundle::{ModelBundle, ModelConfig};

use super::context::CudaContextSet;
use crate::arch::Architecture;
use crate::cuda::compute_tensors::CudaComputeTensors;
use crate::cuda::graph_handler::GraphHandler;
use crate::cuda::kernels::peer_allreduce::peer_allreduce_enabled;
use crate::cuda::kernels::{KernelCompiler, KernelLauncher};
use crate::cuda::tensor::{GpuDTypeSupport, TensorView};
use crate::cuda::transforms::cpu_output::CpuOutputPhaseBuilder;
use crate::cuda::transforms::embeddings::EmbeddingPhaseBuilder;
use crate::cuda::transforms::merge_params::MergeParamsPhaseBuilder;
use crate::cuda::transforms::output::OutputPhaseBuilder;
use crate::cuda::transforms::sample::SamplePhaseBuilder;
use crate::cuda::transforms::{TensorDescriptor, Transform, TransformLoader};
use crate::cuda::{CudaPipeStage, CudaPipeline, cpu_output_enabled};
use crate::{Result, TOKENS_PER_PAGE};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CacheLayerConfig {
    pub cache_layer: usize,
    pub total_cache_layers: usize,
    pub page_cnt: usize,
    pub enable_native_prefill: bool,
}

pub trait LayerLoader<C>: Sized {
    #[allow(clippy::new_ret_no_self)]
    fn new<A: CudaLoader>(
        config: &ModelConfig,
        max_batch_size: usize,
        layer_idx: usize,
        tensor_parallelism: usize,
        cache_config: CacheLayerConfig,
    ) -> Box<dyn TransformLoader<C, A>>;
}

fn get_required_kernels<'a, C: GpuDTypeSupport, A: CudaLoader>(
    pipeline_loaders: &'a [Vec<Box<dyn TransformLoader<C, A>>>],
    output_loaders: &'a [Box<dyn TransformLoader<C, A>>],
    compile_only_loaders: &'a [Box<dyn TransformLoader<C, A>>],
) -> HashSet<&'a dyn KernelLauncher> {
    pipeline_loaders
        .iter()
        .flatten()
        .chain(output_loaders.iter())
        .chain(compile_only_loaders.iter())
        .flat_map(|loader| loader.required_kernels())
        .collect()
}

fn get_required_tensors<C: GpuDTypeSupport, A: CudaLoader>(
    loaders: &[Box<dyn TransformLoader<C, A>>],
) -> HashSet<&TensorDescriptor> {
    loaders
        .iter()
        .flat_map(|loader| loader.required_compute_tensors())
        .collect()
}

fn load_stage_onto_device<C: GpuDTypeSupport, A: CudaLoader>(
    stage: Vec<Box<dyn TransformLoader<C, A>>>,
    bundle: &ModelBundle,
    device: &CudaContextSet<CudaComputeTensors<C>, ()>,
) -> Result<Vec<Box<dyn Transform<C>>>> {
    stage
        .into_iter()
        .map(|step| step.load(bundle, device))
        .collect()
}

pub trait CudaLoader: Architecture + Sized {
    type LOADER<C: GpuDTypeSupport>: LayerLoader<C> + 'static;

    const TENSOR_PREFIX: &str;

    fn load<C: GpuDTypeSupport>(
        bundle: &ModelBundle,
        pipe_contexts: Vec<CudaContextSet<(), ()>>,
        max_tasks: usize,
        max_batch_size: usize,
        cache_page_cnt: usize,
        enable_native_prefill: bool,
    ) -> Result<CudaPipeline<C>> {
        let cfg = bundle.config();
        let num_layers = cfg.num_hidden_layers;
        let pipeline_depth = pipe_contexts.len();
        let l_per_pipe_stage = num_layers.div_ceil(pipeline_depth);
        let output_tp_shards = pipe_contexts.first().map(CudaContextSet::len).unwrap_or(1);

        let cache_pages_per_stage = cache_page_cnt
            * Self::cache_page_layers(cfg).div_ceil(pipeline_depth)
            * TOKENS_PER_PAGE;
        let key_cache_bytes = cache_pages_per_stage * Self::cache_key_bytes_per_token(cfg);
        let value_cache_len = cache_pages_per_stage * Self::cache_value_width(cfg);

        // Logits + candidate buffers are indexed by *sample slot* (one row per
        // sequence being sampled), bounded by `max_tasks`, not by the per-forward
        // token chunk (`max_batch_size`). Sizing them by `max_batch_size` wastes
        // ~vocab*batch memory (e.g. ~5 GB/rank at chunk=16384) and leaves no
        // headroom for NCCL's lazy P2P channel allocation, causing OOM at the
        // first `gather`. `max_sample <= max_tasks` is already an invariant.
        let cpu_output = cpu_output_enabled();
        let read_cpu_output_from_hidden_state_out = pipeline_depth > 1;
        let gpu_output_loaders = || -> Vec<Box<dyn TransformLoader<C, Self>>> {
            vec![
                Box::new(OutputPhaseBuilder::new(
                    cfg,
                    max_tasks,
                    output_tp_shards,
                    pipeline_depth,
                )),
                Box::new(SamplePhaseBuilder::new(cfg, max_tasks, output_tp_shards)),
            ]
        };
        let (output_loaders, compile_only_loaders): (
            Vec<Box<dyn TransformLoader<C, Self>>>,
            Vec<Box<dyn TransformLoader<C, Self>>>,
        ) = if cpu_output {
            (
                vec![Box::new(CpuOutputPhaseBuilder::new(
                    cfg,
                    max_tasks,
                    read_cpu_output_from_hidden_state_out,
                ))],
                gpu_output_loaders(),
            )
        } else {
            (gpu_output_loaders(), Vec::new())
        };

        let mut pipeline_loaders: Vec<Vec<Box<dyn TransformLoader<C, Self>>>> = Vec::new();

        // If the number of layers cannot be equally spread between devices, the first device gets fewer layers,
        // as it has more work to do anyway
        for (layers, pipe_stage_ctx) in Vec::from_iter(0..num_layers)
            .rchunks(l_per_pipe_stage)
            .rev()
            .zip(pipe_contexts.iter().rev())
        {
            let tensor_parallel = pipe_stage_ctx.len();

            // Every device needs own params copy for each pipeline stage
            let mut pipe_stage_loaders: Vec<Box<dyn TransformLoader<C, Self>>> = vec![Box::new(
                MergeParamsPhaseBuilder::new(cfg.max_position_embeddings),
            )];

            // The first stage gets to do embeddings
            if pipeline_loaders.is_empty() {
                pipe_stage_loaders.push(Box::new(EmbeddingPhaseBuilder::new(cfg, !cpu_output)));
            }

            for (cache_layer_idx, &layer_idx) in layers.iter().enumerate() {
                let layer_loader = Self::LOADER::<C>::new::<Self>(
                    cfg,
                    max_batch_size,
                    layer_idx,
                    tensor_parallel,
                    CacheLayerConfig {
                        cache_layer: cache_layer_idx,
                        total_cache_layers: l_per_pipe_stage,
                        page_cnt: cache_page_cnt,
                        enable_native_prefill,
                    },
                );

                pipe_stage_loaders.push(layer_loader);
            }

            pipeline_loaders.push(pipe_stage_loaders);
        }

        // Get the list of kernels required by all layers
        let required_kernels =
            get_required_kernels(&pipeline_loaders, &output_loaders, &compile_only_loaders);

        let kernel_compiler = KernelCompiler::new(required_kernels);

        let output_stage_idx = if cpu_output { pipeline_depth - 1 } else { 0 };

        let mut stage_contexts = pipeline_loaders
            .iter()
            .enumerate()
            .zip(pipe_contexts)
            .map(|((stage_idx, stage_loader), dev_set)| {
                let output_loader = (stage_idx == output_stage_idx).then_some(&output_loaders);
                let stage_tp = dev_set.len();
                // MLA (Kimi) caches a single shared latent (MQA) that every rank
                // reads in full, so it is replicated rather than head-sharded:
                // each GPU stores the entire `*_cache_len`. Head-sharded MHA/GQA
                // splits the cache across ranks.
                let cache_shards = if Self::kv_cache_replicated() {
                    1
                } else {
                    stage_tp
                };
                assert_eq!(
                    key_cache_bytes % cache_shards,
                    0,
                    "key cache bytes must be divisible by tensor parallel shards"
                );
                assert_eq!(
                    value_cache_len % cache_shards,
                    0,
                    "value cache length must be divisible by tensor parallel shards"
                );
                let stage_key_cache_bytes = key_cache_bytes / cache_shards;
                let stage_value_cache_len = value_cache_len / cache_shards;

                let needs_frequencies = !cpu_output && (stage_idx == 0 || output_loader.is_some());
                let required_tensors = get_required_tensors(stage_loader);
                let required_output_tensors = output_loader.map(|l| get_required_tensors(l));

                let mut devs = dev_set.into_iter();

                let primary_dev = devs
                    .next()
                    .expect("CudaContextSet must contain at least one context");

                let tensors = CudaComputeTensors::<C>::new(
                    &primary_dev,
                    cfg,
                    max_batch_size,
                    max_tasks,
                    pipeline_depth,
                    stage_key_cache_bytes,
                    Self::cache_key_is_raw(cfg),
                    stage_value_cache_len,
                    needs_frequencies,
                    required_tensors.clone(),
                    required_output_tensors.clone(),
                    cpu_output,
                )?;

                let load_context = primary_dev.with_tensors(tensors);

                let mut contexts = vec![load_context];

                for dev in devs {
                    let tensors = CudaComputeTensors::<C>::new(
                        &dev,
                        cfg,
                        max_batch_size,
                        max_tasks,
                        pipeline_depth,
                        stage_key_cache_bytes,
                        Self::cache_key_is_raw(cfg),
                        stage_value_cache_len,
                        needs_frequencies,
                        required_tensors.clone(),
                        required_output_tensors.clone(),
                        cpu_output,
                    )?;

                    contexts.push(dev.with_tensors(tensors));
                }

                CudaContextSet::new(contexts.into_boxed_slice())
            })
            .collect::<Result<Vec<_>>>()?;

        let (compiled_kernels, loaded_stages) = std::thread::scope(|s| -> Result<_> {
            // Compile in a separate thread
            let compilation_thread = s.spawn(|| kernel_compiler.compile());

            // Load tensors/transforms while kernels compile
            let mut output_loaders = Some(output_loaders);
            let stage_threads = pipeline_loaders
                .into_iter()
                .enumerate()
                .zip(stage_contexts.iter_mut())
                .map(|((stage_idx, stage_loader), context_set)| {
                    let output_loader = if stage_idx == output_stage_idx {
                        output_loaders.take()
                    } else {
                        None
                    };
                    s.spawn(move || -> Result<_> {
                        let output_stage = output_loader
                            .map(|l| load_stage_onto_device(l, bundle, context_set))
                            .transpose()?;

                        let loaded_stage =
                            load_stage_onto_device(stage_loader, bundle, context_set)?;

                        Ok((loaded_stage, output_stage))
                    })
                })
                .collect::<Vec<_>>();

            let loaded_stages = stage_threads
                .into_iter()
                .map(|h| h.join().expect("stage load thread panicked"))
                .collect::<Result<Vec<_>>>()?;

            // Wait for all threads to finish
            let compiled_kernels = compilation_thread.join().unwrap()?;

            Ok((compiled_kernels, loaded_stages))
        })?;

        let mut stages = Vec::new();

        let mut output_stage = None;

        for (stage_idx, (context, (stage, out))) in
            stage_contexts.into_iter().zip(loaded_stages).enumerate()
        {
            let context = context
                .into_iter()
                .map(|context| {
                    let kernels = compiled_kernels.load_onto_device(&context)?;
                    Ok(context.with_kernels(kernels))
                })
                .collect::<Result<Vec<_>>>()?;
            let context = CudaContextSet::new(context.into_boxed_slice())?;

            // Build the device-side peer-allreduce state eagerly: tensors exist
            // now, and doing it here keeps the runtime-API peer-enable calls out
            // of any later CUDA-graph capture (they are not capturable).
            if peer_allreduce_enabled() {
                let vas: Vec<u64> = context
                    .iter()
                    .map(|c| c.tensors.hidden_state.device_ptr())
                    .collect();
                let vas_b: Vec<u64> = context
                    .iter()
                    .map(|c| c.tensors.hidden_state_b.device_ptr())
                    .collect();
                let width = context
                    .iter()
                    .next()
                    .map(|c| c.tensors.hidden_state.stride()[0])
                    .unwrap_or(0);
                let _ = context.peer_allreduce(256, width, || vas.clone());
                // Eagerly build the fused allreduce+RMSNorm barrier state:
                // lazy init would run HtoD table uploads during graph capture
                // ("operation not permitted").
                let _ = context.peer_ar_rms(|| vas.clone(), || vas_b.clone());
                // Same for the push-based (Lamport-marker) fused
                // allreduce+RMSNorm state: its mailbox allocation is not
                // capture-safe either.
                let _ = context.peer_ar_rms_push(width);
                // And the two-shot pull collective's round-2 barrier state.
                let _ = context.peer_ar_2sp();
            }

            output_stage = output_stage.or(out);

            stages.push(CudaPipeStage {
                // Only non-first stages in PP>1 need entry broadcast; first stage
                // and all TP-only stages get identical hidden_state from embeddings
                // or all_reduce.
                needs_entry_broadcast: stage_idx > 0,
                steps: stage,
                captured_graphs: GraphHandler::default(),
                context,
                xrank_events: Vec::new(),
                root_event: None,
                capture_max_size: super::graph_capture_max_size(max_batch_size),
            })
        }

        Ok(CudaPipeline {
            stages,
            output_stage: output_stage.unwrap(),
            output_stage_idx,
        })
    }

    fn lm_head_tensor(cfg: &ModelConfig) -> &str;

    fn get_prefixed_tensor<S>(
        bundle: &ModelBundle,
        name: S,
        shape: &[usize],
    ) -> Result<infire_model_bundle::Tensor>
    where
        S: AsRef<str>,
    {
        let name = format!("{}.{}", Self::TENSOR_PREFIX, name.as_ref());
        bundle.get_checked_tensor(name, shape).map_err(Into::into)
    }

    fn calloc_tensor<C>(shape: &[usize], stream: &Stream) -> Result<TensorView<C>>
    where
        C: GpuDTypeSupport,
    {
        TensorView::calloc(stream, shape)
    }

    #[track_caller]
    fn load_tensor<S, C>(
        bundle: &ModelBundle,
        name: S,
        shape: &[usize],
        stream: &Stream,
    ) -> Result<TensorView<C>>
    where
        S: AsRef<str>,
        C: GpuDTypeSupport,
    {
        let tensor = Self::get_prefixed_tensor(bundle, name, shape)?;
        TensorView::load(stream, tensor.data()?, shape)
    }
}
