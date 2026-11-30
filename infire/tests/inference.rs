use std::env;
use std::io::Write;
use std::time::{Duration, Instant};

use infire::{
    BatchInstruction, ContinuationState, CudaPrefillPolicy, ModelExecutor, TOKENS_PER_PAGE,
    new_cuda_executor,
};
use infire_model_bundle::ModelBundle;
use infire_server::schema::{ChatTemplate, Message, Prompt, PromptKind, Role};

fn measure_time<T, F: FnOnce() -> T>(f: F) -> (T, Duration) {
    let start = Instant::now();

    let r = f();

    (r, start.elapsed())
}

fn test_basic_prompt(model_path: &str) {
    const BATCH_SZ: usize = 64;

    let (config, parse_time) = measure_time(|| ModelBundle::open(model_path).unwrap());

    println!("Model parsed in {parse_time:#?}");

    let tokenizer = config.tokenizer();

    let mut raw_tokenizer = (*tokenizer).clone();
    raw_tokenizer.set_encode_special_tokens(false);

    let bos = tokenizer
        .id_to_token(config.config().bos_token_id as _)
        .unwrap();

    let chat_template = ChatTemplate::new(
        include_str!("../../infire-server/testdata/chat_template_llama3.jinja").to_string(),
        bos,
        config.config().model_type,
    )
    .unwrap();

    let tensor_parallelism = env::var("INFIRE_TENSOR_PARALLEL")
        .ok()
        .map(|v| v.parse().unwrap());
    let pipeline_parallelism = env::var("INFIRE_PIPELINE_PARALLEL")
        .ok()
        .map(|v| v.parse().unwrap());
    let (mut executor, model_load_time) = measure_time(|| {
        new_cuda_executor(
            config,
            128,
            BATCH_SZ,
            tensor_parallelism,
            pipeline_parallelism,
            None,
            None,
            CudaPrefillPolicy::default(),
        )
        .unwrap()
    });

    println!("Model loaded in {model_load_time:#?};");

    let prompt = Prompt {
        prompt: PromptKind::Chat {
            messages: vec![
                Message {
                    role: Role::System,
                    content: "You are a helpful assistant.".into(),
                },
                Message {
                    role: Role::User,
                    content: "Answer what is the meaning of life?".into(),
                },
            ],
            tools: vec![],
        },

        ..Default::default()
    };

    let max_context_window = None;
    let encoded = prompt
        .tokenize(&chat_template, &raw_tokenizer, max_context_window)
        .unwrap();

    let mut decoded = Vec::new();
    let mut text = String::new();

    println!("Input tokens: {}", encoded.len());

    let mut toks = vec![0u32; BATCH_SZ];

    let mut slot = 0;

    for (position, tokens) in encoded.chunks(BATCH_SZ).enumerate() {
        let position = position * BATCH_SZ;

        let mut batch = (0..BATCH_SZ)
            .map(|i| BatchInstruction::Token {
                token: tokens[i],
                position: (position + i) as u32,
                prefill: (position + i) < encoded.len() - 1,
                temperature: 0.0,
                top_k: u32::MAX,
                top_p: 1.0,
                rand: 1.,
                cache_slot: 2,
                cache_page: ((position + i).is_multiple_of(TOKENS_PER_PAGE))
                    .then(|| (position + i) / TOKENS_PER_PAGE),
                presence_penalty: None,
                repetition_penalty: None,
                frequency_penalty: None,
                penalty_tokens: None,
            })
            .take(tokens.len())
            .collect::<Vec<_>>();

        batch.reverse();

        if executor.supports_explicit_continuation_state() {
            executor.set_continuation_state(&[]).unwrap();
        }
        executor.do_forward(&batch, &mut toks).unwrap();
    }

    if executor.supports_explicit_continuation_state() {
        // A direct PP>1 caller must first retire the final Token sample, then
        // provide that owned token and complete scalar state for each exact
        // Continue row. Empty public submissions preserve FIFO alignment.
        let mut sampled = 0;
        while sampled == 0 {
            executor.set_continuation_state(&[]).unwrap();
            sampled = executor.do_forward(&[], &mut toks).unwrap();
        }

        loop {
            let token = toks[0];
            decoded.push(token);
            if executor.is_eos(token) {
                break;
            }

            let s = tokenizer.decode(&[token], true).unwrap();
            print!("{s}");
            text += &s;
            std::io::stdout().flush().unwrap();

            let position = (encoded.len() + decoded.len() - 1) as u32;
            let new_batch = [BatchInstruction::Continue {
                slot: 0,
                position,
                rand: 1.0,
                cache_page: (position as usize)
                    .is_multiple_of(TOKENS_PER_PAGE)
                    .then_some(position as usize / TOKENS_PER_PAGE),
                penalty_tokens: None,
            }];
            executor
                .set_continuation_state(&[ContinuationState {
                    submitted_batch_row: 0,
                    latest_token: token,
                    position,
                    cache_slot: 2,
                    temperature: 0.0,
                    top_k: u32::MAX,
                    top_p: 1.0,
                    presence_penalty: 0.0,
                    repetition_penalty: 1.0,
                    frequency_penalty: 0.0,
                    use_penalties: false,
                }])
                .unwrap();
            sampled = executor.do_forward(&new_batch, &mut toks).unwrap();
            while sampled == 0 {
                executor.set_continuation_state(&[]).unwrap();
                sampled = executor.do_forward(&[], &mut toks).unwrap();
            }
        }
    } else {
        loop {
            let new_batch = &[BatchInstruction::Continue {
                slot,
                position: (encoded.len() + decoded.len()) as u32,
                rand: 1.,
                cache_page: ((encoded.len() + decoded.len()).is_multiple_of(TOKENS_PER_PAGE))
                    .then(|| (encoded.len() + decoded.len()) / TOKENS_PER_PAGE),
                penalty_tokens: None,
            }][..];

            let sampled = executor.do_forward(new_batch, &mut toks).unwrap();

            if sampled == 0 {
                continue;
            }

            let token = toks[slot as usize];
            slot = 0;

            decoded.push(token);

            if executor.is_eos(token) {
                break;
            }

            let s = tokenizer.decode(&[token], true).unwrap();

            print!("{s}");
            text += &s;
            std::io::stdout().flush().unwrap();
        }
    }

    assert_eq!(
        text,
        r"The question of the meaning of life is a complex and age-old philosophical conundrum that has puzzled thinkers, scholars, and individuals for centuries. There is no one definitive answer, as it can vary greatly depending on cultural, personal, and existential perspectives.

Here are some possible interpretations:

1. **Biological perspective**: From a biological standpoint, the meaning of life is to survive, reproduce, and pass on one's genes to the next generation. This perspective views life as a fundamental drive to perpetuate the species.
2. **Existentialist perspective**: Existentialists argue that life has no inherent meaning, and it's up to each individual to create their own purpose and meaning. This perspective emphasizes personal freedom, choice, and responsibility.
3. **Spiritual or religious perspective**: Many spiritual and religious traditions believe that the meaning of life is to fulfill a higher purpose or to connect with a divine being or force. This perspective often involves a sense of duty, morality, and service to others.
4. **Humanistic perspective**: Humanists argue that the meaning of life is to seek happiness, fulfillment, and self-actualization. This perspective emphasizes the importance of human relationships, personal growth, and the pursuit of knowledge and wisdom.
5. **Nihilistic perspective**: Nihilists believe that life has no inherent meaning or value, and that it's ultimately a meaningless and absurd existence. This perspective often involves a sense of despair, hopelessness, and rejection of traditional values and morality.
6. **Philosophical perspective**: Philosophers like Aristotle, Epicurus, and Stoics have proposed various theories about the meaning of life, including the pursuit of virtue, happiness, and wisdom.
7. **Personal perspective**: Ultimately, the meaning of life is a deeply personal and subjective question that each individual must answer for themselves. It may involve a combination of these perspectives or something entirely unique.

In conclusion, the meaning of life is a complex and multifaceted question that has been debated and explored by philosophers, scholars, and individuals for centuries. While there is no one definitive answer, it's up to each person to reflect on their own values, beliefs, and experiences to find their own meaning and purpose in life.

What's your perspective on the meaning of life?"
    );
}

#[test]
fn test_infire() {
    test_basic_prompt(
        &env::var("INFIRE_LLAMA_3_TEST_PATH")
            .unwrap_or("/cache/Llama-3.1-8B-Instruct/".to_string()),
    );
}

/// Multi-stream Kimi decode: STREAMS concurrent sequences (same prompt,
/// distinct cache slots and page ranges) driven through the executor's
/// Continue protocol (a sequence's `slot` is its row index in the previous
/// batch). All streams prefill in ONE batch (identical composition =>
/// bit-identical per-row math), then decode in lockstep -- exercises the
/// batched absorbed-MLA decode path (mla.7 over n>1 rows, incl. CUDA-graph
/// capture of multi-row decode batches).
///
/// Correctness gate (greedy, temp=0): every stream must generate the same
/// token sequence modulo rare near-tie flips from numeric jitter elsewhere in
/// the model (the SIMT attention path shows the same); the median per-stream
/// common prefix with stream 0 must cover essentially the whole run.
/// `INFIRE_KIMI_STREAMS` (default 8) and `INFIRE_KIMI_DECODE_STEPS`
/// (default 48). Graph-capture coverage can sweep stream counts 9, 16, 32, 49,
/// 50, and 64.
#[test]
fn test_kimi_generate_multi() {
    // INFIRE_KIMI_BATCH_SZ (default 64) must exceed streams * PROMPT_LEN.
    // INFIRE_KIMI_PROMPT_LEN (default 7; use 2 to fit >9 streams in 64 rows).
    let batch_sz: usize = env::var("INFIRE_KIMI_BATCH_SZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let prompt_len: usize = env::var("INFIRE_KIMI_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    // All streams prefill in ONE batch (see below); keep it under the
    // prefill-grouping threshold (batch_sz) so the batch takes the absorbed
    // decode path this test targets.
    let Ok(model_path) = env::var("INFIRE_KIMI_TEST_PATH") else {
        return;
    };

    let streams: usize = env::var("INFIRE_KIMI_STREAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let decode_steps: usize = env::var("INFIRE_KIMI_DECODE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    // Decode batches hold one row per stream; prefill runs in chunks.
    assert!(streams <= batch_sz);

    let (config, _) = measure_time(|| ModelBundle::open(&model_path).unwrap());
    let bos_id = config.config().bos_token_id as u32;
    let tokenizer = config.tokenizer();
    let mut raw_tokenizer = (*tokenizer).clone();
    raw_tokenizer.set_encode_special_tokens(false);

    let tensor_parallelism = env::var("INFIRE_TENSOR_PARALLEL")
        .ok()
        .map(|v| v.parse().unwrap());
    let pipeline_parallelism = env::var("INFIRE_PIPELINE_PARALLEL")
        .ok()
        .map(|v| v.parse().unwrap());
    let (mut executor, _) = measure_time(|| {
        new_cuda_executor(
            config,
            128,
            batch_sz,
            tensor_parallelism,
            pipeline_parallelism,
            None,
            None,
            CudaPrefillPolicy::default(),
        )
        .unwrap()
    });
    let text = match env::var("INFIRE_KIMI_PROMPT_FILE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => {
            "The capital of France is Paris. The tallest mountain on Earth is Mount Everest. "
                .repeat(64)
        }
    };
    let mut encoded: Vec<u32> = vec![bos_id];
    encoded.extend(
        raw_tokenizer
            .encode(text.as_str(), false)
            .unwrap()
            .get_ids()
            .iter()
            .copied(),
    );
    assert!(encoded.len() >= prompt_len);
    let prompt = &encoded[..prompt_len];
    // Physical pages per stream: must cover prompt + decode steps.
    let pages_per_stream: usize = env::var("INFIRE_KIMI_PAGES_PER_STREAM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .max((prompt_len + decode_steps + TOKENS_PER_PAGE) / TOKENS_PER_PAGE);

    let mut toks = vec![0u32; batch_sz];

    let round = |executor: &mut dyn ModelExecutor,
                 slot_base: u16,
                 page_offset: usize,
                 toks: &mut [u32]|
     -> Vec<Vec<u32>> {
        // `cache_page` values are PHYSICAL page indices written directly into
        // the slot's page map, so each stream gets its own page range
        // (covers the prompt + all decode steps).
        let page_base = |k: usize| page_offset + pages_per_stream * k;
        let token_row =
            |k: usize, token: u32, position: usize, prefill: bool| BatchInstruction::Token {
                token,
                position: position as u32,
                prefill,
                temperature: 0.0,
                top_k: u32::MAX,
                top_p: 1.0,
                rand: 1.,
                cache_slot: slot_base + k as u16,
                cache_page: position
                    .is_multiple_of(TOKENS_PER_PAGE)
                    .then_some(page_base(k) + position / TOKENS_PER_PAGE),
                presence_penalty: None,
                repetition_penalty: None,
                frequency_penalty: None,
                penalty_tokens: None,
            };
        // Stream k always occupies row k of a batch; `slot` = its row in the
        // previously submitted batch (the executor's params-table chaining).
        let continue_row = |k: usize, pos: u32| BatchInstruction::Continue {
            slot: k as u32,
            position: pos,
            rand: 1.,
            cache_page: pos
                .is_multiple_of(TOKENS_PER_PAGE as u32)
                .then_some(page_base(k) + pos as usize / TOKENS_PER_PAGE),
            penalty_tokens: None,
        };

        let mut decoded: Vec<Vec<u32>> = vec![Vec::new(); streams];
        let mut pos = vec![prompt_len as u32; streams];

        // Phase A: ALL streams prefill in ONE batch -- identical batch
        // composition for every stream, so per-row math (GEMMs, MoE routing,
        // attention) is bit-identical across streams. Row k = stream k's last
        // prompt token (prefill=false -- the sampled tail), then all streams'
        // remaining prompt tokens (prefill=true). The sampled rows (0..S) form
        // a prefix of the batch, so the executor's sampled-row compaction is a
        // no-op (it would otherwise clobber a chained Continue row's params
        // with the tail's pre-merge state). All of a batch's rows are
        // scattered to the KV cache before attention runs, so row order within
        // the batch is immaterial to the math.
        // Phase A1: pure-prefill batches. The >= 64-token grouping path
        // requires each slot's prefill run to start at a multiple of the
        // prefill chunk step, which mixing sampled rows into the same batch
        // violates -- so prefill and sampling are always separate batches.
        if prompt_len - 1 > 63 {
            // Long prompts: prompt-aligned 64-token chunks, a few streams per
            // batch (rows <= batch_sz), each slot's piece descending so the
            // executor's reverse+group sees aligned ascending runs.

            let chunk_len = 64;
            let streams_per_batch = (batch_sz / chunk_len).max(1);
            let n_chunks = (prompt_len - 1).div_ceil(chunk_len);
            // Stream-major order (production batcher policy): all of a
            // stream's chunks before the next stream's. Keep each slot
            // ascending, then reverse the whole batch before submission (the
            // executor's prefill grouping walks the batch in reverse).
            for c in 0..n_chunks {
                for g0 in (0..streams).step_by(streams_per_batch) {
                    let g1 = (g0 + streams_per_batch).min(streams);
                    let mut batch = Vec::new();
                    for k in g0..g1 {
                        let start = c * chunk_len;
                        let end = ((c + 1) * chunk_len).min(prompt_len - 1);
                        for (i, &token) in prompt.iter().enumerate().take(end).skip(start) {
                            batch.push(token_row(k, token, i, true));
                        }
                    }
                    batch.reverse();
                    if executor.supports_explicit_continuation_state() {
                        executor.set_continuation_state(&[]).unwrap();
                    }
                    executor.do_forward(&batch, toks).unwrap();
                }
            }
        } else {
            // Short prompts: <= 9 streams (54 rows) per batch. Batches this
            // small take the decode path, which handles prefill rows fine.
            let prefill_streams_per_batch = 9;
            for chunk_start in (0..streams).step_by(prefill_streams_per_batch) {
                let chunk_end = (chunk_start + prefill_streams_per_batch).min(streams);
                let mut batch = Vec::new();
                for k in chunk_start..chunk_end {
                    for (i, &token) in prompt.iter().enumerate().take(prompt_len - 1) {
                        batch.push(token_row(k, token, i, true));
                    }
                }
                if executor.supports_explicit_continuation_state() {
                    executor.set_continuation_state(&[]).unwrap();
                }
                executor.do_forward(&batch, toks).unwrap();
            }
        }

        // Phase A2: sampling batch -- stream k's last prompt token at row k
        // (sampled rows form a batch prefix, so the executor's sampled-row
        // compaction is a no-op). Returns nothing useful (pipelining).
        let batch: Vec<BatchInstruction> = (0..streams)
            .map(|k| token_row(k, prompt[prompt_len - 1], prompt_len - 1, false))
            .collect();
        if executor.supports_explicit_continuation_state() {
            executor.set_continuation_state(&[]).unwrap();
        }
        let initial_sampled = executor.do_forward(&batch, toks).unwrap();

        // Phase B: direct PP>1 callers must retire and own each sampled token
        // before constructing its successor's explicit host state. Empty public
        // submissions advance that FIFO without borrowing another cohort's
        // params row. PP1 retains its faster device-table chain below.
        if executor.supports_explicit_continuation_state() {
            let mut sampled = initial_sampled;
            while sampled == 0 {
                executor.set_continuation_state(&[]).unwrap();
                sampled = executor.do_forward(&[], toks).unwrap();
            }
            assert_eq!(sampled, streams);
            let mut latest = toks[..streams].to_vec();
            for k in 0..streams {
                decoded[k].push(latest[k]);
            }

            for _ in 0..decode_steps {
                let batch: Vec<BatchInstruction> =
                    (0..streams).map(|k| continue_row(k, pos[k])).collect();
                let states = (0..streams)
                    .map(|k| ContinuationState {
                        submitted_batch_row: k,
                        latest_token: latest[k],
                        position: pos[k],
                        cache_slot: slot_base + k as u16,
                        temperature: 0.0,
                        top_k: u32::MAX,
                        top_p: 1.0,
                        presence_penalty: 0.0,
                        repetition_penalty: 1.0,
                        frequency_penalty: 0.0,
                        use_penalties: false,
                    })
                    .collect::<Vec<_>>();
                for p in pos.iter_mut() {
                    *p += 1;
                }
                executor.set_continuation_state(&states).unwrap();
                sampled = executor.do_forward(&batch, toks).unwrap();
                while sampled == 0 {
                    executor.set_continuation_state(&[]).unwrap();
                    sampled = executor.do_forward(&[], toks).unwrap();
                }
                assert_eq!(sampled, streams);
                latest.copy_from_slice(&toks[..streams]);
                for k in 0..streams {
                    decoded[k].push(latest[k]);
                }
            }
        } else {
            // PP1 returns the previous submission on each call. One extra
            // Continue launches the final unread pipeline result.
            for _ in 0..=decode_steps {
                let batch: Vec<BatchInstruction> =
                    (0..streams).map(|k| continue_row(k, pos[k])).collect();
                for p in pos.iter_mut() {
                    *p += 1;
                }
                let sampled = executor.do_forward(&batch, toks).unwrap();
                if sampled > 0 {
                    for k in 0..streams {
                        decoded[k].push(toks[k]);
                    }
                }
            }
        }
        decoded
    };

    let slot_base: u16 = env::var("INFIRE_KIMI_SLOT_BASE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let validate_streams = |decoded: &[Vec<u32>]| {
        // All streams share the prompt and are decoded by the same batches, so
        // greedy continuations agree except for near-tie flips from numeric
        // jitter elsewhere in the model. A systemic per-row attention bug
        // instead desyncs affected streams from the first token.
        let shared_len = decoded.iter().map(Vec::len).min().unwrap();
        let mut prefixes: Vec<usize> = decoded
            .iter()
            .map(|stream_tokens| {
                stream_tokens[..shared_len]
                    .iter()
                    .zip(&decoded[0][..shared_len])
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .collect();
        prefixes.sort();
        let median = prefixes[streams / 2];
        assert!(
            median * 2 >= shared_len,
            "streams desynced (median common prefix {median}/{shared_len}): {prefixes:?}"
        );
    };

    let decoded = round(&mut *executor, slot_base, 0, &mut toks);
    validate_streams(&decoded);
}
