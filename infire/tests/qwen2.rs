use std::{env, fs, thread};

use infire::{CudaPrefillPolicy, new_cuda_executor};
use infire_model_bundle::{ModelBundle, ModelType};
use infire_server::batcher::Batcher;
use infire_server::reexports::tokio::sync::mpsc::{channel, unbounded_channel};
use infire_server::schema::{ChatTemplate, Message, Prompt, PromptKind, Role};
use infire_server::service::InfireTask;

#[test]
#[ignore = "requires a CUDA GPU and INFIRE_QWEN2_TEST_PATH"]
fn qwen2_5_generates_independent_requests() {
    let path = env::var("INFIRE_QWEN2_TEST_PATH").expect("set INFIRE_QWEN2_TEST_PATH");
    let bundle = ModelBundle::open(path).unwrap();
    assert_eq!(bundle.config().model_type, ModelType::Qwen2);
    let tokenizer = bundle.tokenizer();
    let mut raw_tokenizer = (*tokenizer).clone();
    raw_tokenizer.set_encode_special_tokens(false);
    let template = ChatTemplate::new(
        bundle.chat_template().to_owned(),
        tokenizer
            .id_to_token(bundle.config().bos_token_id as u32)
            .unwrap(),
        ModelType::Qwen2,
    )
    .unwrap();
    let prompt = Prompt {
        prompt: PromptKind::Chat {
            messages: vec![
                Message {
                    role: Role::System,
                    content: "You are a helpful assistant.".into(),
                },
                Message {
                    role: Role::User,
                    content: format!(
                        "{}{}",
                        "This is background context. ".repeat(24),
                        env::var("INFIRE_QWEN2_QUESTION").unwrap_or_else(|_| {
                            "What is the capital of France? Answer in one word.".into()
                        }),
                    ),
                },
            ],
            tools: vec![],
        },
        max_tokens: 32,
        temperature: 0.0,
        ..Default::default()
    };
    let tokens = prompt
        .tokenize(&template, &raw_tokenizer, Some(2048))
        .unwrap();
    assert!(tokens.len() > 64, "exercise chunked prefill");
    let reference = env::var("INFIRE_QWEN2_REFERENCE_PATH").ok().map(|path| {
        let data = fs::read_to_string(path).unwrap();
        let mut lines = data.lines();
        let parse = |line: &str| -> Vec<u32> {
            line.split_whitespace()
                .map(|id| id.parse().unwrap())
                .collect()
        };
        let expected_prompt = parse(lines.next().expect("reference prompt tokens"));
        let expected_completion = parse(lines.next().expect("reference completion tokens"));
        assert_eq!(
            tokens, expected_prompt,
            "tokenization differs from Transformers"
        );
        expected_completion
    });
    let (sender, mut receiver) = channel(2);
    let mut responses = Vec::new();
    for _ in 0..2 {
        let (response_sender, response_receiver) = unbounded_channel();
        sender
            .blocking_send(
                InfireTask {
                    prompt: tokens.clone(),
                    temperature: 0.0,
                    top_k: u32::MAX,
                    top_p: 1.0,
                    presence_penalty: None,
                    repetition_penalty: None,
                    frequency_penalty: None,
                    seed: Some(42),
                    response_sender,
                    max_tokens: prompt.max_tokens,
                    ignore_eos: false,
                }
                .into(),
            )
            .unwrap();
        responses.push(response_receiver);
    }
    let model_thread = thread::spawn(move || {
        let executor = new_cuda_executor(
            bundle,
            4,
            64,
            Some(1),
            Some(1),
            None,
            Some(2048),
            CudaPrefillPolicy {
                enable_native_prefill: true,
            },
        )
        .unwrap();
        let mut batcher = Batcher::new(executor, false);
        loop {
            if let Err(error) = batcher.forward(&mut receiver) {
                assert!(receiver.is_closed(), "inference failed: {error}");
                break;
            }
        }
    });
    let generated: Vec<Vec<u32>> = responses
        .into_iter()
        .map(|mut receiver| {
            let mut tokens = Vec::new();
            while let Some(token) = receiver.blocking_recv() {
                tokens.push(token);
            }
            tokens
        })
        .collect();
    drop(sender);
    model_thread.join().unwrap();
    assert!(!generated[0].is_empty());
    assert_eq!(generated[0], generated[1]);
    if let Some(expected) = reference {
        assert_eq!(
            generated[0], expected,
            "greedy tokens differ from Transformers"
        );
    }
    let text = tokenizer.decode(&generated[0], true).unwrap();
    println!("Qwen2.5 response: {text}; token IDs: {:?}", generated[0]);
    assert!(text.contains("Paris"), "unexpected response: {text}");
}
