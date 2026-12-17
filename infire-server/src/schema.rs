use chrono::Local;
use infire_model_bundle::ModelType;
use minijinja::Environment;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

const fn default_max_tokens() -> usize {
    256
}

const fn default_temperature() -> f32 {
    0.6
}

pub struct ChatTemplate<'a> {
    jinja: Environment<'a>,
    bos: String,
    model_type: ModelType,
}

impl ChatTemplate<'_> {
    pub fn new(
        template: String,
        bos: String,
        model_type: ModelType,
    ) -> Result<Self, minijinja::Error> {
        let mut jinja = Environment::new();

        if template.contains(".get(") {
            jinja.set_unknown_method_callback(|_state, value, method, args| {
                if value.kind() == minijinja::value::ValueKind::Map && method == "get" {
                    return value.get_item(&args[0]);
                }

                Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))
            });
        }

        jinja.add_template_owned("chat", template)?;
        Ok(ChatTemplate {
            jinja,
            bos,
            model_type,
        })
    }

    fn apply(&self, messages: &[Message], tools: &[Tool]) -> Result<String, minijinja::Error> {
        #[derive(Serialize)]
        struct ChatTemplateInputs<'a, T: Serialize> {
            bos_token: &'a str,
            add_generation_prompt: bool,
            messages: &'a [Message],
            date_string: &'a str,
            custom_tools: Option<&'a [T]>,
        }

        let template = self.jinja.get_template("chat")?;

        if !tools.is_empty() {
            match self.model_type {
                ModelType::Llama => {
                    #[derive(serde::Serialize)]
                    /// Wrapper to inject the tool details into the prompt
                    /// See
                    /// https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/#json-based-tool-calling.
                    struct ToolWrapper<'a> {
                        r#type: &'static str,
                        function: &'a Tool,
                    }

                    let custom_tools = tools
                        .iter()
                        .map(|t| ToolWrapper {
                            r#type: "function",
                            function: t,
                        })
                        .collect::<Vec<_>>();

                    return template.render(ChatTemplateInputs {
                        bos_token: &self.bos,
                        add_generation_prompt: true,
                        messages,
                        date_string: &local_time(),
                        custom_tools: Some(&custom_tools),
                    });
                }
                ModelType::Llama4Text => (),
                ModelType::Mistral => (),
                ModelType::Qwen2 => (),
                ModelType::KimiK2 => (),
            }
        }

        template.render(ChatTemplateInputs {
            bos_token: &self.bos,
            add_generation_prompt: true,
            messages,
            date_string: &local_time(),
            custom_tools: (!tools.is_empty()).then_some(tools.as_ref()),
        })
    }

    pub fn extract_tool_calls(&self, response: &str) -> Vec<ToolCall> {
        match self.model_type {
            ModelType::Llama => {
                // LLama3.1 doesn't do parallel tool calling
                if let Ok(call) = serde_json::from_str(response) {
                    return vec![call];
                }
            }
            ModelType::Llama4Text => {
                if let Ok(calls) = serde_json::from_str(response) {
                    return calls;
                }
            }

            ModelType::Mistral => {} // Mistral doesn't do tool calls
            ModelType::Qwen2 => {}   // Qwen tool-call extraction is not yet supported.
            ModelType::KimiK2 => {}  // Tool-call parsing not yet wired for Kimi
        }

        vec![]
    }
}

#[derive(Deserialize, Serialize, PartialEq, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Ipython,
    Tool,
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
pub struct Parameters {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required: Option<Vec<String>>,
    pub properties: serde_json::Value,
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Parameters,
}

#[derive(Deserialize, Serialize, PartialEq, Debug)]
#[serde(untagged)]
pub enum PromptKind {
    Prompt {
        /// The input text prompt for the model to generate a response.
        prompt: String,
        /// If true, a chat template is not applied and you must adhere to the specific model's expected formatting.
        #[serde(default)]
        raw: bool,
        #[serde(default)]
        tools: Vec<Tool>,
    },
    Chat {
        messages: Vec<Message>,
        #[serde(default)]
        tools: Vec<Tool>,
    },
}

#[derive(Deserialize, PartialEq, Debug)]
#[cfg_attr(feature = "disagg-pd", derive(Serialize))]
pub struct Prompt {
    #[serde(flatten)]
    pub prompt: PromptKind,
    #[cfg(feature = "disagg-pd")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[cfg(feature = "disagg-pd")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_host: Option<String>,
    #[cfg(feature = "disagg-pd")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_port: Option<u16>,
    /// If true, the response will be streamed back incrementally using SSE, Server Sent Events.
    #[serde(default)]
    pub stream: bool,
    /// The maximum number of tokens to generate in the response.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    /// Continue sampling even when the model produces an EOS token.
    #[serde(default)]
    pub ignore_eos: bool,
    /// Controls the randomness of the output; higher values produce more random results.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Adjusts the creativity of the AI's responses by controlling how many possible words it considers.
    /// Lower values make outputs more predictable; higher values allow for more varied and creative responses.
    pub top_p: Option<f32>,
    /// Limits the AI to choose from the top 'k' most probable words.
    /// Lower values make responses more focused; higher values introduce more variety and potential surprises.
    pub top_k: Option<u32>,
    /// Random seed for reproducibility of the generation.
    pub seed: Option<u64>,
    /// Penalty for repeated tokens; higher values discourage repetition.
    pub repetition_penalty: Option<f32>,
    /// Decreases the likelihood of the model repeating the same lines verbatim.
    pub frequency_penalty: Option<f32>,
    /// Increases the likelihood of the model introducing new topics.
    pub presence_penalty: Option<f32>,
}

impl Default for Prompt {
    fn default() -> Self {
        Prompt {
            prompt: PromptKind::Prompt {
                prompt: String::new(),
                raw: true,
                tools: vec![],
            },
            #[cfg(feature = "disagg-pd")]
            request_id: None,
            #[cfg(feature = "disagg-pd")]
            prefill_host: None,
            #[cfg(feature = "disagg-pd")]
            prefill_port: None,
            stream: false,
            max_tokens: default_max_tokens(),
            ignore_eos: false,
            temperature: default_temperature(),
            top_p: None,
            top_k: None,
            seed: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum PromptTokenizeError {
    EmptyPrompt,
    MaxTokensZero,
    ExceededContextWindow(usize),
    Processing(String),
}
impl PromptTokenizeError {
    pub fn client_message(&self) -> Option<&'static str> {
        match self {
            Self::EmptyPrompt => Some("prompt must contain at least one effective token"),
            Self::MaxTokensZero => Some("max_tokens must be greater than zero"),
            Self::ExceededContextWindow(_) | Self::Processing(_) => None,
        }
    }
}

fn local_time() -> String {
    Local::now().date_naive().format("%-d %B %C%y").to_string()
}

impl Prompt {
    #[cfg(feature = "disagg-pd")]
    pub fn validate_disaggregation(&self) -> Result<(), &'static str> {
        if self.prefill_host.is_some() != self.prefill_port.is_some() {
            return Err("prefill_host and prefill_port must be provided together");
        }
        if self.prefill_host.is_some() && self.request_id.as_deref().is_none_or(str::is_empty) {
            return Err("prefill fields require non-empty request_id");
        }
        if self.prefill_host.as_deref().is_some_and(str::is_empty) {
            return Err("prefill_host must not be empty");
        }

        Ok(())
    }

    pub fn tokenize(
        &self,
        chat_template: &ChatTemplate,
        tokenizer: &Tokenizer,
        max_context_window: Option<usize>,
    ) -> Result<Vec<u32>, PromptTokenizeError> {
        if self.max_tokens == 0 {
            return Err(PromptTokenizeError::MaxTokensZero);
        }
        if matches!(
            &self.prompt,
            PromptKind::Prompt {
                prompt,
                raw: true,
                ..
            } if prompt.is_empty()
        ) {
            // Reject the explicit raw-empty edge before invoking a tokenizer;
            // unlike templated prompts, raw mode has no BOS/template fallback.
            return Err(PromptTokenizeError::EmptyPrompt);
        }

        let check_max_context_window = |context: &[u32]| -> Result<(), PromptTokenizeError> {
            if let Some(max_context_window) = max_context_window
                && context.len() >= max_context_window
            {
                return Err(PromptTokenizeError::ExceededContextWindow(context.len()));
            }
            Ok(())
        };

        let encoded = match &self.prompt {
            PromptKind::Prompt {
                prompt, raw: true, ..
            } => tokenizer
                .encode_fast(prompt.as_str(), false)
                .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?,

            PromptKind::Chat { messages, tools } => {
                let rendered_chat = chat_template
                    .apply(messages, tools)
                    .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?;
                tokenizer
                    .encode_fast(rendered_chat, false)
                    .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?
            }

            PromptKind::Prompt {
                prompt,
                raw: false,
                tools,
            } => {
                if !tools.is_empty() {
                    let message = Message {
                        role: Role::User,
                        content: prompt.clone(),
                    };

                    let rendered_chat = chat_template
                        .apply(&[message], tools)
                        .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?;
                    tokenizer
                        .encode_fast(rendered_chat, false)
                        .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?
                } else {
                    let bos = if chat_template.model_type == ModelType::Qwen2 {
                        ""
                    } else {
                        &chat_template.bos
                    };
                    tokenizer
                        .encode_fast(bos.to_owned() + prompt, false)
                        .map_err(|error| PromptTokenizeError::Processing(error.to_string()))?
                }
            }
        };

        if encoded.get_ids().is_empty() {
            // Tokenizer/template changes can create an empty effective prompt
            // even when the request text itself was non-empty. Never enqueue a
            // zero-row prefill task.
            return Err(PromptTokenizeError::EmptyPrompt);
        }
        check_max_context_window(encoded.get_ids())?;

        Ok(encoded.get_ids().to_vec())
    }
}

#[derive(Serialize, Clone, Copy, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ToolCall {
    name: String,
    parameters: serde_json::Value,
}

#[derive(Serialize, Default)]
pub struct PromptResponse {
    pub response: String,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn basic_prompt() {
        let test = r#"
        {
            "messages": [
                { "role": "system", "content": "You are a helpful assistant." },
                { "role": "user", "content": "Who won the world series in 2020?" }
            ]
        }"#;

        assert_eq!(
            serde_json::from_str::<Prompt>(test).unwrap(),
            Prompt {
                prompt: PromptKind::Chat {
                    messages: vec![
                        Message {
                            role: Role::System,
                            content: "You are a helpful assistant.".to_string()
                        },
                        Message {
                            role: Role::User,
                            content: "Who won the world series in 2020?".to_string()
                        }
                    ],
                    tools: vec![],
                },
                ..Default::default()
            }
        );

        let test = r#"
        {
            "prompt": "What is the meaning of life?"
        }"#;

        assert_eq!(
            serde_json::from_str::<Prompt>(test).unwrap(),
            Prompt {
                prompt: PromptKind::Prompt {
                    prompt: "What is the meaning of life?".to_string(),
                    raw: false,
                    tools: vec![],
                },
                ..Default::default()
            }
        );
    }

    #[test]
    fn ignore_eos_defaults_false_and_parses_true() {
        let default = serde_json::from_str::<Prompt>(r#"{"prompt":"test"}"#).unwrap();
        assert!(!default.ignore_eos);

        let ignored =
            serde_json::from_str::<Prompt>(r#"{"prompt":"test","ignore_eos":true}"#).unwrap();
        assert!(ignored.ignore_eos);
    }

    #[test]
    fn request_edges_reject_raw_empty_and_zero_max_tokens_before_tokenization() {
        use tokenizers::models::wordlevel::WordLevel;

        let tokenizer = Tokenizer::new(WordLevel::default());
        let template = ChatTemplate::new(
            "{{ bos_token }}".to_string(),
            "<s>".to_string(),
            ModelType::Llama,
        )
        .unwrap();

        let raw_empty = serde_json::from_str::<Prompt>(r#"{"prompt":"","raw":true}"#).unwrap();
        assert_eq!(
            raw_empty.tokenize(&template, &tokenizer, None),
            Err(PromptTokenizeError::EmptyPrompt)
        );

        for stream in [false, true] {
            let request = serde_json::from_value::<Prompt>(serde_json::json!({
                "prompt": "not tokenized",
                "raw": true,
                "stream": stream,
                "max_tokens": 0
            }))
            .unwrap();
            assert_eq!(
                request.tokenize(&template, &tokenizer, None),
                Err(PromptTokenizeError::MaxTokensZero),
                "stream={stream}"
            );
        }
    }

    #[cfg(feature = "disagg-pd")]
    #[test]
    fn disaggregation_fields_are_all_or_nothing() {
        let standalone = serde_json::from_str::<Prompt>(r#"{"prompt":"test"}"#).unwrap();
        assert_eq!(standalone.validate_disaggregation(), Ok(()));

        let decode = serde_json::from_str::<Prompt>(
            r#"{"prompt":"test","request_id":"request-1","prefill_host":"infire-prefill","prefill_port":8998}"#,
        )
        .unwrap();
        assert_eq!(decode.prefill_host.as_deref(), Some("infire-prefill"));
        assert_eq!(decode.validate_disaggregation(), Ok(()));

        let missing_port = serde_json::from_str::<Prompt>(
            r#"{"prompt":"test","request_id":"request-1","prefill_host":"infire-prefill"}"#,
        )
        .unwrap();
        assert!(missing_port.validate_disaggregation().is_err());

        let missing_request_id = serde_json::from_str::<Prompt>(
            r#"{"prompt":"test","prefill_host":"infire-prefill","prefill_port":8998}"#,
        )
        .unwrap();
        assert!(missing_request_id.validate_disaggregation().is_err());

        let old_host = serde_json::from_str::<Prompt>(
            r#"{"prompt":"test","request_id":"request-1","bootstrap_host":"infire-prefill","prefill_port":8998}"#,
        )
        .unwrap();
        assert!(old_host.validate_disaggregation().is_err());
    }

    #[test]
    fn tool_calling() {
        let test = r#"{
    "messages": [
        {
            "role": "user",
            "content": "What's the weather in Strasbourg, France?"
        }
    ],
    "tools": [
        {
            "name": "getWeather",
            "description": "Return the weather for a latitude and longitude",
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {
                        "type": "string",
                        "description": "The latitude for the given location"
                    },
                    "longitude": {
                        "type": "string",
                        "description": "The longitude for the given location"
                    }
                },
                "required": [
                    "latitude",
                    "longitude"
                ]
            }
        }
    ]
}"#;

        assert_eq!(
            serde_json::from_str::<Prompt>(test).unwrap(),
            Prompt {
                prompt: PromptKind::Chat {
                    messages: vec![Message {
                        role: Role::User,
                        content: "What's the weather in Strasbourg, France?".to_string()
                    }],
                    tools: vec![Tool {
                        name: "getWeather".to_owned(),
                        description: "Return the weather for a latitude and longitude".to_owned(),
                        parameters: Parameters {
                            r#type: "object".to_owned(),
                            required: Some(vec!["latitude".to_owned(), "longitude".to_owned()]),
                            properties: serde_json::json!({
                                "latitude": {
                                    "type": "string",
                                    "description": "The latitude for the given location"
                                },
                                "longitude": {
                                    "type": "string",
                                    "description": "The longitude for the given location"
                                }
                            }),
                        }
                    }],
                },
                ..Default::default()
            }
        );
    }

    #[test]
    fn invalid_chat_template_render_returns_prompt_error() {
        use tokenizers::models::wordlevel::WordLevel;

        let template = ChatTemplate::new(
            "{{ missing_function() }}".into(),
            "<s>".into(),
            ModelType::Llama,
        )
        .unwrap();
        let tokenizer = Tokenizer::new(WordLevel::default());
        let prompt: Prompt = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();

        assert!(matches!(
            prompt.tokenize(&template, &tokenizer, None),
            Err(PromptTokenizeError::Processing(message)) if message.contains("missing_function")
        ));
    }

    #[test]
    fn tokenizer_failure_returns_prompt_error() {
        use tokenizers::models::wordlevel::WordLevel;

        let template =
            ChatTemplate::new("{{ bos_token }}".into(), "<s>".into(), ModelType::Llama).unwrap();
        let tokenizer = Tokenizer::new(WordLevel::default());

        for raw in [true, false] {
            let prompt: Prompt = serde_json::from_value(serde_json::json!({
                "prompt": "hello",
                "raw": raw,
            }))
            .unwrap();
            assert!(matches!(
                prompt.tokenize(&template, &tokenizer, None),
                Err(PromptTokenizeError::Processing(_))
            ));
        }
    }

    #[test]
    fn qwen2_chat_template_preserves_roles() {
        let template = ChatTemplate::new(
            include_str!("../testdata/chat_template_qwen2.jinja").into(),
            "<|endoftext|>".into(),
            ModelType::Qwen2,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: Role::System,
                content: "Be concise.".into(),
            },
            Message {
                role: Role::User,
                content: "Hello".into(),
            },
        ];
        assert_eq!(
            template.apply(&messages, &[]).unwrap(),
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn qwen2_completion_does_not_insert_bos() {
        use tokenizers::models::wordlevel::WordLevel;

        let model = WordLevel::builder()
            .vocab(
                [
                    ("[UNK]".to_owned(), 0),
                    ("hello".to_owned(), 1),
                    ("<|endoftext|>hello".to_owned(), 2),
                ]
                .into_iter()
                .collect(),
            )
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let tokenizer = Tokenizer::new(model);
        let template = ChatTemplate::new(
            "{{ bos_token }}".into(),
            "<|endoftext|>".into(),
            ModelType::Qwen2,
        )
        .unwrap();
        let prompt: Prompt =
            serde_json::from_value(serde_json::json!({"prompt": "hello"})).unwrap();
        assert_eq!(prompt.tokenize(&template, &tokenizer, None).unwrap(), [1]);
    }
}
