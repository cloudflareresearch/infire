// Keep this a service child so PD orchestration can access its private request types.
#[cfg(feature = "disagg-pd")]
#[path = "disaggregated/decode.rs"]
mod decode;

use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll, ready};
#[cfg(feature = "disagg-pd")]
use std::time::Duration;

use foundations::{BootstrapError, BootstrapResult};
use http_body_util::{Either, Full};
#[cfg(feature = "disagg-pd")]
use hyper::Method;
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::service::Service;
use hyper::{Request, Response};
use tokenizers::{Tokenizer, step_decode_stream};
use tokio::sync::mpsc::{Sender, UnboundedReceiver, UnboundedSender, unbounded_channel};
#[cfg(feature = "disagg-pd")]
use tokio::sync::oneshot;
use tokio_util::sync::PollSender;

use crate::BatcherSenders;
#[cfg(feature = "disagg-pd")]
use crate::ExecutionMode;
#[cfg(feature = "disagg-pd")]
use crate::disaggregated::{AttachDestinationRequest, Destination, TransferReceipt};
use crate::schema::{ChatTemplate, Prompt, PromptKind, PromptResponse, PromptTokenizeError, Usage};

use crate::sse;
#[cfg(feature = "disagg-pd")]
use decode::{BootstrapClient, DisaggServiceState, orchestrate_decode, transfer_receipt_response};

#[derive(Debug)]
pub struct InfireTask {
    pub prompt: Vec<u32>,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub response_sender: UnboundedSender<u32>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
}

#[cfg(not(feature = "disagg-pd"))]
pub type BatcherCommand = InfireTask;

/// Inference admissions and PD handoff controls sent to the batcher.
#[cfg(feature = "disagg-pd")]
#[derive(Debug)]
pub enum BatcherCommand {
    /// Runs an inference request without disaggregated handoff.
    Generate(InfireTask),
    /// Admits a prefill request and retains its completion reply.
    #[cfg(feature = "disagg-pd")]
    AdmitPrefill {
        request_id: String,
        task: InfireTask,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
    },
    /// Reserves decode KV pages and returns their destination descriptor.
    #[cfg(feature = "disagg-pd")]
    PrepareDecode {
        request_id: String,
        task: InfireTask,
        reply: oneshot::Sender<Result<Destination, String>>,
    },
    /// Installs transferred KV pages and resumes decode from the first token.
    #[cfg(feature = "disagg-pd")]
    StartDecode {
        request_id: String,
        receipt: TransferReceipt,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Releases a prepared decode session when handoff is cancelled.
    #[cfg(feature = "disagg-pd")]
    CancelDecode { request_id: String },
    /// Supplies destination addresses to a waiting prefill export.
    #[cfg(feature = "disagg-pd")]
    AttachPrefillDestination {
        request_id: String,
        destination: AttachDestinationRequest,
        reply: oneshot::Sender<Result<TransferReceipt, String>>,
    },
    /// Retires a Mooncake transfer and reports its result to prefill.
    #[cfg(feature = "disagg-pd")]
    KvTransferFinished {
        request_id: String,
        result: Result<TransferReceipt, String>,
    },
}

#[cfg(feature = "disagg-pd")]
impl From<InfireTask> for BatcherCommand {
    fn from(task: InfireTask) -> Self {
        Self::Generate(task)
    }
}

pub type InfireResponseType = Response<Either<InfireStreamingBody, Full<Bytes>>>;

#[derive(Default, PartialEq, Clone)]
pub enum ResponseFormat {
    #[default]
    Raw,
    SseCloudflare,
    SseOpenAICompletions,
    SseOpenAIChat,
}

impl ResponseFormat {
    fn content_type(&self) -> &'static str {
        match self {
            Self::Raw => "text/plain",
            Self::SseCloudflare | Self::SseOpenAICompletions | Self::SseOpenAIChat => {
                "text/event-stream"
            }
        }
    }

    fn is_sse(&self) -> bool {
        !matches!(self, Self::Raw)
    }

    fn is_openai_sse(&self) -> bool {
        matches!(self, Self::SseOpenAICompletions | Self::SseOpenAIChat)
    }

    fn is_openai_chat_sse(&self) -> bool {
        matches!(self, Self::SseOpenAIChat)
    }
}

fn prompt_validation_error_response(
    error: &PromptTokenizeError,
) -> BootstrapResult<InfireResponseType> {
    let message = error
        .client_message()
        .expect("only client-facing prompt validation errors use this response");
    let response = Response::builder()
        .status(400)
        .header("content-type", "text/plain")
        .body(Either::Right(Full::new(Bytes::from(format!(
            "{message}\n"
        )))))?;
    Ok(response)
}

fn processing_error_response(
    request_id: &str,
    error: impl std::fmt::Display,
) -> BootstrapResult<InfireResponseType> {
    eprintln!("Error serving inference request ({request_id}): {error}");
    Ok(Response::builder()
        .status(500)
        .header("content-type", "text/plain")
        .body(Either::Right(Full::new(Bytes::from_static(
            b"Internal server error\n",
        ))))?)
}

fn detect_response_format(req: &Request<Incoming>) -> ResponseFormat {
    let path = req.uri().path();
    let openai_completions_path = path.ends_with("/v1/completions");
    let openai_chat_path = path.ends_with("/v1/chat/completions");
    let cf_sse = req
        .headers()
        .get("Accept")
        .map(|h| h.to_str().unwrap_or_default() == "text/event-stream")
        .unwrap_or(false);

    if openai_chat_path {
        ResponseFormat::SseOpenAIChat
    } else if openai_completions_path {
        ResponseFormat::SseOpenAICompletions
    } else if cf_sse {
        ResponseFormat::SseCloudflare
    } else {
        ResponseFormat::Raw
    }
}

#[derive(Default)]
pub struct StepDecoder {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl StepDecoder {
    fn decode_step(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
    ) -> tokenizers::Result<Option<String>> {
        step_decode_stream(
            tokenizer,
            token,
            true,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
    }
}

pub struct InfireService {
    tokenizer: Arc<Tokenizer>,
    // Tokenizer that allows raw prompt encoding
    raw_tokenizer: Arc<Tokenizer>,
    chat_template: Arc<ChatTemplate<'static>>,
    prompt_sender: Sender<BatcherCommand>,
    #[cfg(feature = "disagg-pd")]
    disagg: DisaggServiceState,
    max_context_window: Option<usize>,
}

impl InfireService {
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        raw_tokenizer: Arc<Tokenizer>,
        chat_template: Arc<ChatTemplate<'static>>,
        senders: BatcherSenders,
        max_context_window: Option<usize>,
        #[cfg(feature = "disagg-pd")] execution_mode: ExecutionMode,
        #[cfg(feature = "disagg-pd")] bootstrap_listener: bool,
        #[cfg(feature = "disagg-pd")] bootstrap_client: BootstrapClient,
    ) -> Self {
        InfireService {
            tokenizer,
            raw_tokenizer,
            chat_template,
            #[cfg(feature = "disagg-pd")]
            prompt_sender: senders.admission,
            #[cfg(not(feature = "disagg-pd"))]
            prompt_sender: senders,
            #[cfg(feature = "disagg-pd")]
            disagg: DisaggServiceState {
                control_sender: senders.control,
                execution_mode,
                bootstrap_listener,
                bootstrap_client,
            },
            max_context_window,
        }
    }
}

impl Service<Request<Incoming>> for InfireService {
    type Response = InfireResponseType;

    type Error = BootstrapError;

    type Future = InfireServiceFuture;

    fn call(&self, req: Request<Incoming>) -> Self::Future {
        let response_format = detect_response_format(&req);
        #[cfg(feature = "disagg-pd")]
        let destination_request_id = (self.disagg.bootstrap_listener
            && req.method() == Method::PUT)
            .then(|| {
                req.uri()
                    .path()
                    .strip_prefix("/prefills/")?
                    .strip_suffix("/destination")
                    .map(str::to_string)
            })
            .flatten();
        let request_id = req
            .headers()
            .get("cf-ai-req-id")
            .and_then(|h| h.to_str().ok())
            .unwrap_or("<no-id>")
            .to_owned();

        InfireServiceFuture {
            tokenizer: Arc::clone(&self.tokenizer),
            raw_tokenizer: Arc::clone(&self.raw_tokenizer),
            chat_template: Arc::clone(&self.chat_template),

            max_context_window: self.max_context_window,
            body_stream: Some(req.into_body()),
            buffered_body: Vec::with_capacity(512),
            token_sender: PollSender::new(self.prompt_sender.clone()),
            #[cfg(feature = "disagg-pd")]
            admission_sender: self.prompt_sender.clone(),
            #[cfg(feature = "disagg-pd")]
            command_sender: self.disagg.control_sender.clone(),
            #[cfg(feature = "disagg-pd")]
            destination_sender: PollSender::new(self.disagg.control_sender.clone()),
            prompt: None,
            response_receiver: None,
            #[cfg(feature = "disagg-pd")]
            prefill_admission_receiver: None,
            #[cfg(feature = "disagg-pd")]
            decode_admission_receiver: None,
            #[cfg(feature = "disagg-pd")]
            destination_reply_receiver: None,
            #[cfg(feature = "disagg-pd")]
            destination_request_id,
            #[cfg(feature = "disagg-pd")]
            bootstrap_client: self.disagg.bootstrap_client.clone(),
            response: String::with_capacity(512),
            streaming: false,
            response_format,
            usage: Default::default(),
            request_id,
            expect_tool_calls: false,
            #[cfg(feature = "disagg-pd")]
            execution_mode: self.disagg.execution_mode,

            step_decoder: Default::default(),
        }
    }
}

pub struct InfireServiceFuture {
    pub tokenizer: Arc<Tokenizer>,
    pub raw_tokenizer: Arc<Tokenizer>,
    pub max_context_window: Option<usize>,
    pub chat_template: Arc<ChatTemplate<'static>>,

    pub token_sender: PollSender<BatcherCommand>,
    #[cfg(feature = "disagg-pd")]
    pub admission_sender: Sender<BatcherCommand>,
    #[cfg(feature = "disagg-pd")]
    pub command_sender: Sender<BatcherCommand>,
    #[cfg(feature = "disagg-pd")]
    pub destination_sender: PollSender<BatcherCommand>,

    pub body_stream: Option<hyper::body::Incoming>,
    pub buffered_body: Vec<u8>,

    pub prompt: Option<(Prompt, Vec<u32>)>,
    pub response_receiver: Option<UnboundedReceiver<u32>>,
    #[cfg(feature = "disagg-pd")]
    pub prefill_admission_receiver: Option<oneshot::Receiver<Result<TransferReceipt, String>>>,
    #[cfg(feature = "disagg-pd")]
    pub decode_admission_receiver: Option<oneshot::Receiver<Result<(), String>>>,
    #[cfg(feature = "disagg-pd")]
    pub destination_reply_receiver: Option<oneshot::Receiver<Result<TransferReceipt, String>>>,
    #[cfg(feature = "disagg-pd")]
    pub destination_request_id: Option<String>,
    #[cfg(feature = "disagg-pd")]
    bootstrap_client: BootstrapClient,
    pub response_format: ResponseFormat,

    pub response: String,

    pub streaming: bool,

    pub usage: Usage,

    /// Request id passed by Workers AI, useful for debugging.
    pub request_id: String,

    pub expect_tool_calls: bool,
    #[cfg(feature = "disagg-pd")]
    pub execution_mode: ExecutionMode,

    // Fields needed for stream decoding
    pub step_decoder: StepDecoder,
}

impl InfireServiceFuture {
    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<BootstrapResult<InfireResponseType>> {
        let s = self.get_mut();

        #[cfg(feature = "disagg-pd")]
        if let Some(receiver) = &mut s.destination_reply_receiver {
            let transfer = ready!(Pin::new(receiver).poll(cx))
                .map_err(|_| BootstrapError::msg("Batcher dropped destination reply"))?;
            return Poll::Ready(transfer_receipt_response(transfer));
        }

        #[cfg(feature = "disagg-pd")]
        if let Some(receiver) = &mut s.decode_admission_receiver {
            let admission = ready!(Pin::new(receiver).poll(cx))
                .map_err(|_| BootstrapError::msg("decode orchestration task exited"))?;
            if let Err(message) = admission {
                let response = Response::builder()
                    .status(500)
                    .header("content-type", "text/plain")
                    .body(Either::Right(Full::new(Bytes::from(format!(
                        "{message}\n"
                    )))))?;
                return Poll::Ready(Ok(response));
            }
            s.decode_admission_receiver = None;
            if s.streaming {
                let response_format = if s.response_format.is_sse() {
                    s.response_format.clone()
                } else {
                    ResponseFormat::SseCloudflare
                };
                let response = Response::builder()
                    .header("content-type", response_format.content_type())
                    .body(Either::Left(InfireStreamingBody::new(
                        Arc::clone(&s.tokenizer),
                        s.response_receiver.take().ok_or_else(|| {
                            BootstrapError::msg("decode stream response receiver is missing")
                        })?,
                        response_format,
                        s.usage,
                    )))?;
                return Poll::Ready(Ok(response));
            }
        }

        #[cfg(feature = "disagg-pd")]
        if let Some(receiver) = &mut s.prefill_admission_receiver {
            let admission = ready!(Pin::new(receiver).poll(cx))
                .map_err(|_| BootstrapError::msg("Batcher dropped prefill admission reply"))?;
            return Poll::Ready(transfer_receipt_response(admission));
        }

        // Prompt already sent, wait for reponse
        if let Some(recv) = &mut s.response_receiver {
            while let Some(token) = ready!(recv.poll_recv(cx)) {
                let decoded = match s.step_decoder.decode_step(&s.tokenizer, token) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        return Poll::Ready(processing_error_response(&s.request_id, error));
                    }
                };
                if let Some(text) = decoded {
                    s.response += &text;
                }

                s.usage.completion_tokens += 1;
            }

            s.usage.total_tokens = s.usage.prompt_tokens + s.usage.completion_tokens;

            let tool_calls = if s.expect_tool_calls {
                s.chat_template.extract_tool_calls(&s.response)
            } else {
                vec![]
            };

            let encoded_response = PromptResponse {
                response: std::mem::take(&mut s.response),
                usage: s.usage,
                tool_calls,
            };

            let mut response_body = serde_json::to_vec(&encoded_response)?;
            response_body.push(b'\n');

            let response = Full::new(Bytes::from(response_body));

            let response = Response::builder()
                .header("content-type", "application/json")
                .body(Either::Right(response))?;

            return Poll::Ready(Ok(response));
        }

        // Decode orchestration sends PrepareDecode through admission_sender, not
        // token_sender. A held PollSender permit would block every decode at
        // admission-channel capacity before it could enqueue its request.
        if s.prompt.is_some() {
            #[cfg(feature = "disagg-pd")]
            let decode_handoff = s.execution_mode == ExecutionMode::Decode
                && s.prompt.as_ref().is_some_and(|(prompt, _)| {
                    prompt.request_id.is_some()
                        && prompt.prefill_host.is_some()
                        && prompt.prefill_port.is_some()
                });
            #[cfg(not(feature = "disagg-pd"))]
            let decode_handoff = false;
            if !decode_handoff {
                ready!(s.token_sender.poll_reserve(cx))?;
            }

            let (response_sender, response_receiver) = unbounded_channel();

            let (prompt, encoded_prompt) = s
                .prompt
                .take()
                .expect("prompt was checked with is_some before admission");

            let task = InfireTask {
                prompt: encoded_prompt,
                response_sender,
                temperature: prompt.temperature,
                top_k: prompt.top_k.unwrap_or(u32::MAX),
                top_p: prompt.top_p.unwrap_or(1.0),
                seed: prompt.seed,
                max_tokens: prompt.max_tokens,
                ignore_eos: prompt.ignore_eos,
                presence_penalty: prompt.presence_penalty,
                repetition_penalty: prompt.repetition_penalty,
                frequency_penalty: prompt.frequency_penalty,
            };

            #[cfg(feature = "disagg-pd")]
            if s.execution_mode == ExecutionMode::Prefill {
                let Some(request_id) = prompt.request_id.filter(|id| !id.is_empty()) else {
                    return Poll::Ready(Ok(Response::builder()
                        .status(400)
                        .header("content-type", "text/plain")
                        .body(Either::Right(Full::new(Bytes::from(
                            "prefill request requires non-empty request_id\n",
                        ))))?));
                };
                let (reply, receiver) = oneshot::channel();
                s.token_sender.send_item(BatcherCommand::AdmitPrefill {
                    request_id,
                    task,
                    reply,
                })?;
                s.prefill_admission_receiver = Some(receiver);
                return pin!(s).poll(cx);
            }

            #[cfg(feature = "disagg-pd")]
            if let (Some(request_id), Some(prefill_host), Some(prefill_port)) =
                (prompt.request_id, prompt.prefill_host, prompt.prefill_port)
            {
                let sender = s.admission_sender.clone();
                let control_sender = s.command_sender.clone();
                let client = s.bootstrap_client.clone();
                let (mut reply, receiver) = oneshot::channel();
                tokio::spawn(async move {
                    let result = orchestrate_decode(
                        request_id,
                        prefill_host,
                        prefill_port,
                        task,
                        sender,
                        control_sender,
                        client,
                        &mut reply,
                        Duration::from_secs(300),
                    )
                    .await;
                    let _ = reply.send(result);
                });
                s.response_receiver = Some(response_receiver);
                s.decode_admission_receiver = Some(receiver);
                return pin!(s).poll(cx);
            }

            s.token_sender.send_item(task.into())?;

            if s.streaming {
                let response_format = if s.response_format.is_sse() {
                    s.response_format.clone()
                } else {
                    ResponseFormat::SseCloudflare
                };

                let response = Response::builder()
                    .header("content-type", response_format.content_type())
                    .body(Either::Left(InfireStreamingBody::new(
                        Arc::clone(&s.tokenizer),
                        response_receiver,
                        response_format,
                        s.usage,
                    )))?;

                return Poll::Ready(Ok(response));
            }

            // Repeat, this time with receiever to accumulate the response
            s.response_receiver = Some(response_receiver);

            return pin!(s).poll(cx);
        }

        // Still waiting for full prompt body
        if let Some(body_stream) = s.body_stream.as_mut() {
            loop {
                let frame = ready!(pin!(&mut *body_stream).poll_frame(cx));

                let Some(frame) = frame else {
                    break;
                };

                if let Some(data) = frame?.data_ref() {
                    s.buffered_body.extend_from_slice(data);
                }
            }
        }

        #[cfg(feature = "disagg-pd")]
        if s.destination_request_id.is_some() {
            ready!(s.destination_sender.poll_reserve(cx))?;
            let Some(request_id) = s.destination_request_id.take() else {
                return Poll::Ready(Err(BootstrapError::msg(
                    "destination request ID is missing",
                )));
            };
            let destination = serde_json::from_slice::<AttachDestinationRequest>(&s.buffered_body)?;
            let (reply, receiver) = oneshot::channel();
            s.destination_sender
                .send_item(BatcherCommand::AttachPrefillDestination {
                    request_id,
                    destination,
                    reply,
                })?;
            s.destination_reply_receiver = Some(receiver);
            return pin!(s).poll(cx);
        }

        // Prompt fully loaded, try to decode
        let prompt = serde_json::from_slice::<Prompt>(&s.buffered_body)?;
        #[cfg(feature = "disagg-pd")]
        if let Err(message) = prompt.validate_disaggregation() {
            let response = Response::builder()
                .status(400)
                .header("content-type", "text/plain")
                .body(Either::Right(Full::new(Bytes::from(format!(
                    "{message}\n"
                )))))?;
            return Poll::Ready(Ok(response));
        }

        let encoded_prompt =
            match prompt.tokenize(&s.chat_template, &s.raw_tokenizer, s.max_context_window) {
                Ok(v) => {
                    s.usage.prompt_tokens = v.len();
                    v
                }
                Err(
                    error @ (PromptTokenizeError::EmptyPrompt | PromptTokenizeError::MaxTokensZero),
                ) => {
                    // Validation runs before creating a response channel or
                    // enqueueing an InfireTask, for both streaming and buffered
                    // requests.
                    return Poll::Ready(prompt_validation_error_response(&error));
                }
                Err(PromptTokenizeError::ExceededContextWindow(length)) => {
                    // The context window length was exceeded while decoding the
                    // prompt, no need continue, return an empty response.
                    s.usage.prompt_tokens = length;

                    let response = PromptResponse {
                        usage: s.usage,
                        ..Default::default()
                    };
                    let body = serde_json::to_vec(&response)?;
                    let body = Full::new(Bytes::from(body));
                    let response = Response::builder()
                        .status(400)
                        .header("content-type", s.response_format.content_type())
                        .body(Either::Right(body))?;

                    return Poll::Ready(Ok(response));
                }
                Err(PromptTokenizeError::Processing(error)) => {
                    return Poll::Ready(processing_error_response(&s.request_id, error));
                }
            };

        if let PromptKind::Chat { tools, .. } = &prompt.prompt {
            s.expect_tool_calls = !tools.is_empty();
        }

        if let PromptKind::Prompt { tools, .. } = &prompt.prompt {
            s.expect_tool_calls = !tools.is_empty();
        }

        s.streaming = prompt.stream;
        s.prompt = Some((prompt, encoded_prompt));

        // Repeat, this time with prompt
        pin!(s).poll(cx)
    }
}

impl Future for InfireServiceFuture {
    type Output = BootstrapResult<InfireResponseType>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let request_id = self.request_id.clone();

        match self.poll_next(cx) {
            Poll::Ready(Err(e)) => {
                eprintln!("Error serving inference request ({}): {:?}", request_id, e);

                let response = Response::builder()
                    .status(400)
                    .header("content-type", "text/plain")
                    .body(Either::Right("Bad request\n".into()))?;

                Poll::Ready(Ok(response))
            }
            r => r,
        }
    }
}

pub struct InfireStreamingBody {
    tokenizer: Arc<Tokenizer>,
    response_receiver: UnboundedReceiver<u32>,
    response_format: ResponseFormat,
    openai_choice_emitted: bool,

    /// End-of-stream state for SSE termination.
    stream_end_state: StreamEndState,
    usage: Usage,
    step_decoder: StepDecoder,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamEndState {
    Streaming,
    UsageSent,
    DoneSent,
}

impl InfireStreamingBody {
    fn new(
        tokenizer: Arc<Tokenizer>,
        response_receiver: UnboundedReceiver<u32>,
        response_format: ResponseFormat,
        usage: Usage,
    ) -> InfireStreamingBody {
        InfireStreamingBody {
            tokenizer,
            response_receiver,
            response_format,
            openai_choice_emitted: false,
            stream_end_state: StreamEndState::Streaming,
            usage,
            step_decoder: Default::default(),
        }
    }
}

impl Body for InfireStreamingBody {
    type Data = Bytes;
    type Error = BootstrapError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        #[derive(serde::Serialize)]
        struct LegacySSEResponse<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            response: Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            usage: Option<&'a Usage>,
        }

        #[derive(serde::Serialize)]
        struct OpenAIChoiceDelta<'a> {
            content: &'a str,
        }

        #[derive(serde::Serialize)]
        struct OpenAIChoice<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            text: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            delta: Option<OpenAIChoiceDelta<'a>>,
        }

        #[derive(serde::Serialize)]
        struct OpenAITokenChunk<'a> {
            choices: [OpenAIChoice<'a>; 1],
        }

        #[derive(serde::Serialize)]
        struct OpenAIUsageChunk<'a> {
            usage: &'a Usage,
        }

        let s = self.get_mut();

        if s.stream_end_state == StreamEndState::DoneSent {
            // The stream has ended or failed.
            return Poll::Ready(None);
        }

        let Some(token) = ready!(s.response_receiver.poll_recv(cx)) else {
            if !s.response_format.is_sse() {
                return Poll::Ready(None);
            }
            return match s.stream_end_state {
                StreamEndState::Streaming => {
                    // OpenAI consumers expect one choices chunk, even for an empty completion.
                    if s.response_format.is_openai_sse() && !s.openai_choice_emitted {
                        let choice = if s.response_format.is_openai_chat_sse() {
                            OpenAIChoice {
                                text: None,
                                delta: Some(OpenAIChoiceDelta { content: "" }),
                            }
                        } else {
                            OpenAIChoice {
                                text: Some(""),
                                delta: None,
                            }
                        };
                        s.openai_choice_emitted = true;
                        let bytes = Bytes::from(
                            sse::event(&OpenAITokenChunk { choices: [choice] })
                                .expect("OpenAI choice SSE serialization should succeed"),
                        );
                        return Poll::Ready(Some(Ok(Frame::data(bytes))));
                    }
                    s.stream_end_state = StreamEndState::UsageSent;
                    let bytes = if s.response_format.is_openai_sse() {
                        Bytes::from(
                            sse::event(&OpenAIUsageChunk { usage: &s.usage })
                                .expect("OpenAI usage SSE serialization should succeed"),
                        )
                    } else {
                        Bytes::from(
                            sse::event(&LegacySSEResponse {
                                response: None,
                                usage: Some(&s.usage),
                            })
                            .expect("legacy usage SSE serialization should succeed"),
                        )
                    };
                    Poll::Ready(Some(Ok(Frame::data(bytes))))
                }
                StreamEndState::UsageSent => {
                    s.stream_end_state = StreamEndState::DoneSent;
                    Poll::Ready(Some(Ok(Frame::data(Bytes::from(sse::done())))))
                }
                StreamEndState::DoneSent => Poll::Ready(None),
            };
        };

        s.usage.completion_tokens += 1;
        s.usage.total_tokens = s.usage.prompt_tokens + s.usage.completion_tokens;
        let decoded = match s.step_decoder.decode_step(&s.tokenizer, token) {
            Ok(decoded) => decoded,
            Err(error) => {
                s.stream_end_state = StreamEndState::DoneSent;
                return Poll::Ready(Some(Err(BootstrapError::msg(format!(
                    "response token decoding failed: {error}"
                )))));
            }
        };

        if s.response_format.is_openai_sse() {
            let content = decoded.as_deref().unwrap_or_default();
            let choice = if s.response_format.is_openai_chat_sse() {
                OpenAIChoice {
                    text: None,
                    delta: Some(OpenAIChoiceDelta { content }),
                }
            } else {
                OpenAIChoice {
                    text: Some(content),
                    delta: None,
                }
            };
            s.openai_choice_emitted = true;
            let bytes = Bytes::from(
                sse::event(&OpenAITokenChunk { choices: [choice] })
                    .expect("OpenAI token SSE serialization should succeed"),
            );
            Poll::Ready(Some(Ok(Frame::data(bytes))))
        } else if let Some(text) = decoded {
            let bytes = if s.response_format.is_sse() {
                Bytes::from(
                    sse::event(&LegacySSEResponse {
                        response: Some(text),
                        usage: None,
                    })
                    .expect("legacy token SSE serialization should succeed"),
                )
            } else {
                Bytes::from(text)
            };
            Poll::Ready(Some(Ok(Frame::data(bytes))))
        } else {
            pin!(s).poll_frame(cx)
        }
    }
}

#[cfg(test)]
mod test {
    use http_body_util::BodyExt;

    use super::*;

    #[tokio::test]
    async fn prompt_validation_errors_return_clear_client_messages() {
        for (error, expected) in [
            (
                PromptTokenizeError::EmptyPrompt,
                "prompt must contain at least one effective token\n",
            ),
            (
                PromptTokenizeError::MaxTokensZero,
                "max_tokens must be greater than zero\n",
            ),
        ] {
            let response = prompt_validation_error_response(&error).unwrap();
            assert_eq!(response.status(), 400);
            assert_eq!(
                response.headers().get("content-type").unwrap(),
                "text/plain"
            );
            let body = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(body.as_ref(), expected.as_bytes());
        }
    }

    #[tokio::test]
    async fn streamed_decode_failure_returns_body_error() {
        use tokenizers::models::wordlevel::WordLevel;

        let tokenizer = Arc::new(Tokenizer::new(
            WordLevel::builder()
                .vocab([("different".into(), 1)].into_iter().collect())
                .unk_token("different".into())
                .build()
                .unwrap(),
        ));
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut body = InfireStreamingBody::new(
            tokenizer,
            receiver,
            ResponseFormat::SseCloudflare,
            Usage::default(),
        );
        body.step_decoder.prefix = "bad".into();
        sender.send(1).unwrap();

        assert!(matches!(body.frame().await, Some(Err(_))));
        assert!(body.frame().await.is_none());
    }
}
