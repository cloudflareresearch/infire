//! Explicit, test-only fixed-state Kimi decode dispatch experiment.
//!
//! Real model prefills populate the histories. Timings replay all-Continue
//! graphs with complete position-exact input state: no admission, prefill, or
//! output projection is timed. Independent graph caches keep forced policies
//! apart. All cache rows that any case overwrites are restored before a trial.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::*;

static MOE: AtomicUsize = AtomicUsize::new(0);
static SHARED: AtomicUsize = AtomicUsize::new(0);
static SPLITS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn moe_override(batch: BatchInfo) -> usize {
    if batch.graph_decode_eligible() {
        MOE.load(Ordering::Relaxed)
    } else {
        0
    }
}

pub(super) fn shared_override() -> usize {
    SHARED.load(Ordering::Relaxed)
}

pub(super) fn split_override() -> Option<usize> {
    let splits = SPLITS.load(Ordering::Relaxed);
    (splits > 0).then_some(splits)
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    moe: usize,
    shared: usize,
    splits: usize,
}

impl Candidate {
    fn select(self) {
        MOE.store(self.moe, Ordering::Relaxed);
        SHARED.store(self.shared, Ordering::Relaxed);
        SPLITS.store(self.splits, Ordering::Relaxed);
    }
}

fn values(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .map(|value| value.parse().unwrap())
        .collect()
}

fn candidates() -> Vec<Candidate> {
    let default = std::iter::once("0:0:0".to_owned())
        .chain((1..=8).flat_map(|moe| (1..=2).map(move |shared| format!("{moe}:{shared}:0"))))
        .chain(
            [1, 2, 4, 8, 16, 32, 64]
                .into_iter()
                .map(|splits| format!("0:0:{splits}")),
        )
        .collect::<Vec<_>>()
        .join(",");
    std::env::var("INFIRE_DISPATCH_BENCH_CONFIGS")
        .unwrap_or(default)
        .split(',')
        .map(|value| {
            let fields = value
                .split(':')
                .map(|field| field.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(fields.len(), 3);
            // 9: native singleton, 10/11: singleton-exact group2/group4.
            assert!(fields[0] <= 11 && fields[1] <= 2);
            assert!(fields[2] == 0 || matches!(fields[2], 1 | 2 | 4 | 8 | 16 | 32 | 64));
            Candidate {
                moe: fields[0],
                shared: fields[1],
                splits: fields[2],
            }
        })
        .collect()
}

fn history_length(family: &str, row: usize, context: usize) -> usize {
    match family {
        "one_long" if row > 0 => context.min(128),
        "four_long" if row >= 4 => context.min(128),
        "mixed_contexts" if row.is_multiple_of(2) => context.min(128),
        _ => context,
    }
}

fn candidate_selections(batches: &[usize], count: usize) -> BTreeMap<usize, Vec<usize>> {
    let Ok(input) = std::env::var("INFIRE_DISPATCH_BENCH_SELECTIONS") else {
        return batches
            .iter()
            .map(|&bs| (bs, (0..count).collect()))
            .collect();
    };
    let mut selections = BTreeMap::new();
    for entry in input.split(';') {
        let (bs, indices) = entry.split_once('=').expect("BS=index,index selections");
        let bs = bs.parse::<usize>().unwrap();
        let indices = indices
            .split(',')
            .map(|value| value.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            indices.first(),
            Some(&0),
            "Every size needs production first"
        );
        assert!(indices.iter().all(|&index| index < count));
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(selections.insert(bs, indices).is_none());
    }
    assert!(selections.keys().copied().eq(batches.iter().copied()));
    selections
}

fn token(token: u32, row: usize, position: usize, page_base: usize) -> BatchInstruction {
    BatchInstruction::Token {
        token,
        position: position as u32,
        prefill: true,
        temperature: 0.0,
        top_k: u32::MAX,
        top_p: 1.0,
        rand: 1.0,
        cache_slot: row as u16,
        cache_page: position
            .is_multiple_of(TOKENS_PER_PAGE)
            .then_some(page_base + position / TOKENS_PER_PAGE),
        presence_penalty: None,
        repetition_penalty: None,
        frequency_penalty: None,
        penalty_tokens: None,
    }
}

struct CacheRestore {
    // Graphs retain the pointers, not the allocation's ownership.
    _snapshots: Vec<TensorView<u8>>,
    graphs: Vec<cuda_jit::ExecutableGraph>,
}

impl CacheRestore {
    fn new(
        executor: &CudaExecutor<KimiK2, bf16>,
        contexts: &[usize],
        rows: usize,
        page_bases: &[usize],
        family: &str,
    ) -> Self {
        let config = executor.cfg.kimik2_specific.unwrap();
        let bytes = (config.kv_lora_rank + config.qk_rope_head_dim)
            * if crate::arch::kimi_fp8_cache_enabled() {
                1
            } else {
                2
            };
        let layers = executor.cfg.num_hidden_layers;
        let overwritten = contexts
            .iter()
            .flat_map(|&context| {
                (0..rows).map(move |row| (row, history_length(family, row, context) - 1))
            })
            .collect::<BTreeSet<_>>();
        let mut snapshots = Vec::new();
        let mut graphs = Vec::new();
        for ctx in &executor.pipeline.stages[0].context {
            ctx.set_current().unwrap();
            let stream = ctx.main_stream();
            let cache = &ctx.tensors.cache.key_cache_raw;
            let snapshot =
                TensorView::<u8>::calloc(stream, [overwritten.len() * layers * bytes]).unwrap();
            let mut copies = Vec::new();
            for (case, &(row, position)) in overwritten.iter().enumerate() {
                let page = page_bases[row] + position / TOKENS_PER_PAGE;
                for layer in 0..layers {
                    let source = ((page * layers + layer) * TOKENS_PER_PAGE
                        + position % TOKENS_PER_PAGE)
                        * bytes;
                    let saved = (case * layers + layer) * bytes;
                    assert!(source + bytes <= cache.shape()[0]);
                    let cache_row = cache.slice(source..source + bytes);
                    let snapshot_row = snapshot.slice(saved..saved + bytes);
                    cache_row.copy_to(&snapshot_row, stream).unwrap();
                    copies.push((cache_row, snapshot_row));
                }
            }
            stream.sync().unwrap();
            stream.begin_capture().unwrap();
            for (cache_row, snapshot_row) in &copies {
                snapshot_row.copy_to(cache_row, stream).unwrap();
            }
            graphs.push(stream.end_capture().unwrap().instantiate().unwrap());
            snapshots.push(snapshot);
        }
        Self {
            _snapshots: snapshots,
            graphs,
        }
    }

    fn restore(&self, executor: &CudaExecutor<KimiK2, bf16>) {
        for (ctx, graph) in executor.pipeline.stages[0].context.iter().zip(&self.graphs) {
            ctx.set_current().unwrap();
            graph.launch(ctx.main_stream()).unwrap();
        }
        executor.sync().unwrap();
    }
}

// Read both residual parities on every rank outside the timer. Greedy-token
// equality alone can hide changed continuation arithmetic.
fn hidden_bits(executor: &CudaExecutor<KimiK2, bf16>, rows: usize) -> Vec<u16> {
    let width = executor.cfg.hidden_size;
    let mut bits = Vec::new();
    for ctx in &executor.pipeline.stages[0].context {
        ctx.set_current().unwrap();
        for state in [&ctx.tensors.hidden_state, &ctx.tensors.hidden_state_b] {
            let mut values = vec![bf16::ZERO; rows * width];
            state
                .slice(..rows)
                .view([rows * width])
                .read(ctx.main_stream(), &mut values)
                .unwrap();
            ctx.main_stream().sync().unwrap();
            bits.extend(values.into_iter().map(|value| value.to_bits()));
        }
    }
    bits
}

fn measure(
    executor: &mut CudaExecutor<KimiK2, bf16>,
    batch: BatchInfo,
    iterations: usize,
) -> (f64, f64) {
    executor.sync().unwrap();
    let events = executor.pipeline.stages[0]
        .context
        .iter()
        .map(|ctx| {
            ctx.set_current().unwrap();
            (
                ctx.device().new_event_with_timing().unwrap(),
                ctx.device().new_event_with_timing().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    for (ctx, (start, _)) in executor.pipeline.stages[0].context.iter().zip(&events) {
        ctx.set_current().unwrap();
        ctx.main_stream().record_event(start).unwrap();
    }
    let now = Instant::now();
    for _ in 0..iterations {
        executor.pipeline.stages[0].forward(batch).unwrap();
    }
    for (ctx, (_, end)) in executor.pipeline.stages[0].context.iter().zip(&events) {
        ctx.set_current().unwrap();
        ctx.main_stream().record_event(end).unwrap();
    }
    executor.sync().unwrap();
    let wall_ms = now.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
    let gpu_ms = events
        .iter()
        .map(|(start, end)| {
            end.time_since(start).unwrap().as_secs_f64() * 1000.0 / iterations as f64
        })
        .fold(0.0, f64::max);
    (wall_ms, gpu_ms)
}

#[test]
#[ignore = "Explicit TP8 fixed-state decode dispatch sweep; run single-threaded"]
fn kimi_decode_dispatch_timing() {
    let path = std::env::var("INFIRE_KIMI_TEST_PATH").expect("Explicit Kimi model path required");
    let input_path = std::env::var("INFIRE_DISPATCH_BENCH_INPUT")
        .expect("Explicit pinned input tokens required");
    let input = std::fs::read_to_string(input_path).unwrap();
    let sequences = input
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|token| token.parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(sequences.len(), 64);
    let batches = values(
        "INFIRE_DISPATCH_BENCH_BATCHES",
        &(1..=64)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(","),
    );
    assert!(batches.iter().all(|&value| (1..=64).contains(&value)));
    assert!(batches.windows(2).all(|pair| pair[0] < pair[1]));
    let contexts = values("INFIRE_DISPATCH_BENCH_CONTEXTS", "128,512,4096");
    assert!(contexts.iter().all(|&value| value > 0));
    let max_context = *contexts.iter().max().unwrap();
    assert!(
        sequences
            .iter()
            .all(|sequence| sequence.len() >= max_context)
    );
    let rows = *batches.iter().max().unwrap();
    let runs = std::env::var("INFIRE_DISPATCH_BENCH_RUNS")
        .unwrap_or("3".into())
        .parse::<usize>()
        .unwrap();
    let iterations = std::env::var("INFIRE_DISPATCH_BENCH_ITERATIONS")
        .unwrap_or("6".into())
        .parse::<usize>()
        .unwrap();
    assert!(runs > 0 && iterations > 0);
    let verify_hidden = std::env::var("INFIRE_DISPATCH_BENCH_EXACT_HIDDEN").as_deref() == Ok("1");
    let candidates = candidates();
    assert!(!candidates.is_empty());
    assert_eq!(candidates[0].moe, 0);
    assert_eq!(candidates[0].shared, 0);
    assert_eq!(candidates[0].splits, 0);
    let selections = candidate_selections(&batches, candidates.len());
    super::validate_kimi_h200_profile(8, true).unwrap();
    let model = ModelBundle::open(path).unwrap();
    assert_eq!(model.config().num_attention_heads / 8, 8);
    assert!(max_context <= model.config().max_position_embeddings);
    // The context under test only bounds the history we populate. Changing the
    // model's configured limit would change YaRN activation and routed experts.
    let max_position_embeddings = model.config().max_position_embeddings;
    let rope_factors = crate::rope::compute_rope_factors(model.config());
    let rope_concentration = crate::rope::rope_concentration_factor(model.config());
    // TP scales the requested task limit by eight: retain the serving profile's
    // full 1024 slots and natural cache solve, even when timing fewer live rows.
    let mut executor =
        CudaExecutor::<KimiK2, bf16>::new(model, 128, 4096, Some(8), Some(1), None, true).unwrap();
    assert_eq!(
        executor.cfg.max_position_embeddings,
        max_position_embeddings
    );
    assert_eq!(
        crate::rope::compute_rope_factors(&executor.cfg),
        rope_factors
    );
    assert_eq!(
        crate::rope::rope_concentration_factor(&executor.cfg),
        rope_concentration
    );
    println!(
        "dispatch_model {{\"max_position_embeddings\":{max_position_embeddings},\"rope_concentration\":{rope_concentration},\"rope_factors\":{rope_factors:?},\"cache_pages\":{}}}",
        executor.total_pages()
    );
    assert_eq!(executor.pipeline.stages.len(), 1);
    let mut caches = (0..candidates.len())
        .map(|_| GraphHandler::default())
        .collect::<Vec<_>>();
    let mut unused_output = vec![0u32; 4096];
    let families = std::env::var("INFIRE_DISPATCH_BENCH_FAMILIES")
        .unwrap_or("same_context,distinct_contexts".into());
    for family in families.split(',') {
        assert!(matches!(
            family,
            "same_context" | "distinct_contexts" | "one_long" | "four_long" | "mixed_contexts"
        ));
        Candidate {
            moe: 0,
            shared: 0,
            splits: 0,
        }
        .select();
        let sequence = |row: usize| &sequences[if family == "same_context" { 0 } else { row }];
        // Reserve only each row's populated history. Asymmetric BF16 cases must
        // not waste max_context pages on every short peer.
        let mut pages = 0;
        let page_bases = (0..rows)
            .map(|row| {
                let base = pages;
                pages += history_length(family, row, max_context).div_ceil(TOKENS_PER_PAGE);
                base
            })
            .collect::<Vec<_>>();
        assert!(
            pages <= executor.total_pages(),
            "Insufficient cache capacity"
        );
        // Group-compatible 64-token chunks, with every slot's run ascending
        // before reversing the submission for the existing grouping contract.
        for start in (0..max_context).step_by(64) {
            let mut batch = (0..rows)
                .flat_map(|row| {
                    let end = (start + 64).min(history_length(family, row, max_context));
                    let page_base = page_bases[row];
                    (start..end).map(move |position| {
                        token(sequence(row)[position], row, position, page_base)
                    })
                })
                .collect::<Vec<_>>();
            if batch.is_empty() {
                continue;
            }
            batch.reverse();
            ModelExecutor::do_forward(&mut executor, &batch, &mut unused_output).unwrap();
        }
        executor.sync().unwrap();
        println!("dispatch_prefill_done family={family} rows={rows} context={max_context}");
        let restore = CacheRestore::new(&executor, &contexts, rows, &page_bases, family);
        for &bs in &batches {
            for &context in &contexts {
                let params = (0..bs)
                    .map(|row| PromptParams {
                        token: sequence(row)[history_length(family, row, context) - 1],
                        position: (history_length(family, row, context) - 1) as u32,
                        page: -1,
                        top_p: 1.0,
                        temperature: 0.0,
                        top_k: u32::MAX,
                        repetition_penalty: 1.0,
                        rand: 1.0,
                        slot: row as u16,
                        cache_slot: row as u16,
                        explicit_host_continuation: true,
                        ..Default::default()
                    })
                    .collect::<Vec<_>>();
                let lengths = (0..bs)
                    .map(|row| history_length(family, row, context) as u64)
                    .collect::<Vec<_>>();
                let base = BatchInfo {
                    size: bs,
                    all_continue: true,
                    max_sample: bs,
                    sample_count: bs,
                    max_attn: bs,
                    mla_split_profile: mla_split_profile(&lengths),
                    ..Default::default()
                };
                assert!(base.graph_decode_eligible());
                println!(
                    "dispatch_case {{\"family\":\"{family}\",\"bs\":{bs},\"context\":{context},\"history_lengths\":{lengths:?},\"production_mla_profile\":\"{:?}\"}}",
                    base.mla_split_profile
                );
                let selected = &selections[&bs];
                let mut reference_tokens = Vec::new();
                let mut reference_hidden = Vec::new();
                for run in 0..runs {
                    // Rotate candidate order after the first reference sweep.
                    let order = (0..selected.len())
                        .map(|index| {
                            selected[if run == 0 {
                                index
                            } else {
                                (index + run * 7 + bs) % selected.len()
                            }]
                        })
                        .collect::<Vec<_>>();
                    for index in order {
                        let candidate = candidates[index];
                        executor.sync().unwrap();
                        restore.restore(&executor);
                        candidate.select();
                        let batch = if candidate.splits > 0 {
                            BatchInfo {
                                mla_split_profile: MlaSplitProfile::Fixed,
                                ..base
                            }
                        } else {
                            base
                        };
                        std::mem::swap(
                            &mut executor.pipeline.stages[0].captured_graphs,
                            &mut caches[index],
                        );
                        // Bypassing do_forward also bypasses its sampled-slot
                        // upload. Dense all-Continue output needs an identity map:
                        // an uninitialized zero map makes every scatter row race
                        // to overwrite token/params slot zero.
                        executor.sample_slots[batch.batch_slot]
                            .replace((0..bs).map(|row| row as u32))
                            .unwrap();
                        for (rank, ctx) in executor.pipeline.stages[0].context.iter().enumerate() {
                            ctx.set_current().unwrap();
                            ctx.tensors.params_in[batch.batch_slot]
                                .slice(..bs)
                                .write(&ctx.param_stream, &params)
                                .unwrap();
                            executor.sample_slots[batch.batch_slot]
                                .upload(
                                    0,
                                    rank,
                                    &ctx.tensors.sample_slots[batch.batch_slot],
                                    &ctx.param_stream,
                                )
                                .unwrap();
                            ctx.param_stream.record_event(&ctx.params_ready).unwrap();
                        }
                        for _ in 0..3 {
                            executor.pipeline.stages[0].forward(batch).unwrap();
                        }
                        executor.sync().unwrap();
                        let (wall_ms, gpu_ms) = measure(&mut executor, batch, iterations);
                        let root = &executor.pipeline.stages[0].context[0];
                        root.set_current().unwrap();
                        let mut observed = vec![PromptParams::default(); bs];
                        root.tensors.params[batch.batch_slot]
                            .slice(..bs)
                            .read(root.main_stream(), &mut observed)
                            .unwrap();
                        let mut observed_slots = vec![u32::MAX; bs];
                        root.tensors.sample_slots[batch.batch_slot]
                            .slice(..bs)
                            .read(root.main_stream(), &mut observed_slots)
                            .unwrap();
                        root.main_stream().sync().unwrap();
                        assert!(observed.iter().zip(&params).all(|(actual, expected)| {
                            actual.position == expected.position
                                && actual.token == expected.token
                                && actual.cache_slot == expected.cache_slot
                                && actual.slot == expected.slot
                                && actual.explicit_host_continuation
                        }));
                        assert!(
                            observed_slots
                                .iter()
                                .enumerate()
                                .all(|(row, &slot)| slot == row as u32),
                            "Dense output requires an identity sampled-slot map"
                        );
                        let actual_hidden = if verify_hidden {
                            hidden_bits(&executor, bs)
                        } else {
                            Vec::new()
                        };
                        if index == 0 && run == 0 {
                            reference_hidden = actual_hidden.clone();
                        }
                        let matching_hidden = actual_hidden
                            .iter()
                            .zip(&reference_hidden)
                            .filter(|(a, b)| a == b)
                            .count();
                        let hidden_bit_count = actual_hidden.len();
                        if verify_hidden && matches!(candidate.moe, 0 | 9..=11) {
                            assert_eq!(
                                matching_hidden, hidden_bit_count,
                                "Exact expert dispatch changed residual bits: family={family} bs={bs} context={context} candidate={index} run={run}"
                            );
                        }
                        // Output projection/sampling and the host read are outside
                        // the timer. Retain greedy outputs to flag changed math.
                        for phase in &mut executor.pipeline.output_stage {
                            phase
                                .forward(&executor.pipeline.stages[0].context, batch)
                                .unwrap();
                        }
                        executor.sync().unwrap();
                        let root = &executor.pipeline.stages[0].context[0];
                        root.set_current().unwrap();
                        let mut sampled = vec![0u32; bs];
                        root.tensors
                            .tokens
                            .slice(..bs)
                            .read(root.main_stream(), &mut sampled)
                            .unwrap();
                        root.main_stream().sync().unwrap();
                        if index == 0 && run == 0 {
                            reference_tokens = sampled.clone();
                        }
                        let matching = sampled
                            .iter()
                            .zip(&reference_tokens)
                            .filter(|(a, b)| a == b)
                            .count();
                        println!(
                            "dispatch_timing {{\"family\":\"{family}\",\"bs\":{bs},\"context\":{context},\"candidate\":{index},\"moe\":{},\"shared\":{},\"splits\":{},\"run\":{run},\"iterations\":{iterations},\"wall_ms\":{wall_ms:.6},\"gpu_ms\":{gpu_ms:.6},\"sample_slots_verified\":true,\"exact_hidden_check\":{verify_hidden},\"matching_hidden_bits\":{matching_hidden},\"hidden_bit_count\":{hidden_bit_count},\"matching_tokens\":{matching},\"tokens\":{sampled:?}}}",
                            candidate.moe, candidate.shared, candidate.splits
                        );
                        executor.sync().unwrap();
                        std::mem::swap(
                            &mut executor.pipeline.stages[0].captured_graphs,
                            &mut caches[index],
                        );
                    }
                }
            }
        }
        executor.sync().unwrap();
    }
    Candidate {
        moe: 0,
        shared: 0,
        splits: 0,
    }
    .select();
}
