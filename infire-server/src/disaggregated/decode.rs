use std::time::Duration;

use foundations::BootstrapResult;
use http_body_util::{BodyExt, Either, Full};
use hyper::body::Bytes;
use hyper::{Method, Request, Response};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use tokio::sync::{mpsc::Sender, oneshot};

use crate::ExecutionMode;
use crate::disaggregated::{AttachDestinationRequest, TransferReceipt};

use super::{BatcherCommand, InfireResponseType, InfireTask};

pub(super) type BootstrapClient = Client<HttpConnector, Full<Bytes>>;

/// HTTP-side PD control and bootstrap state shared by prefill and decode.
pub(super) struct DisaggServiceState {
    pub(super) control_sender: Sender<BatcherCommand>,
    pub(super) execution_mode: ExecutionMode,
    pub(super) bootstrap_listener: bool,
    pub(super) bootstrap_client: BootstrapClient,
}

pub(super) fn transfer_receipt_response(
    transfer: Result<TransferReceipt, String>,
) -> BootstrapResult<InfireResponseType> {
    let response = match transfer {
        Ok(receipt) => Response::builder()
            .status(200)
            .header("content-type", "application/json")
            .body(Either::Right(Full::new(Bytes::from(serde_json::to_vec(
                &receipt,
            )?))))?,
        Err(message) => Response::builder()
            .status(400)
            .header("content-type", "text/plain")
            .body(Either::Right(Full::new(Bytes::from(format!(
                "{message}\n"
            )))))?,
    };
    Ok(response)
}

pub(super) async fn orchestrate_decode(
    request_id: String,
    prefill_host: String,
    prefill_port: u16,
    task: InfireTask,
    sender: Sender<BatcherCommand>,
    control_sender: Sender<BatcherCommand>,
    client: BootstrapClient,
    completion: &mut oneshot::Sender<Result<(), String>>,
    put_timeout: Duration,
) -> Result<(), String> {
    // An incomplete PUT may still be writing to decode pages. Only release them
    // after a definitive response, or before the request is sent.
    let mut safe_to_cancel = false;
    let result = async {
        let (reply, receiver) = oneshot::channel();
        tokio::select! {
            biased;
            _ = completion.closed() => return Err("decode client disconnected".to_string()),
            result = sender.send(BatcherCommand::PrepareDecode {
                request_id: request_id.clone(),
                task,
                reply,
            }) => result.map_err(|_| "Batcher stopped before decode preparation".to_string())?,
        }
        safe_to_cancel = true;
        let destination = tokio::select! {
            result = receiver => result.map_err(|_| "Batcher dropped decode preparation reply".to_string())?,
            _ = completion.closed() => return Err("decode client disconnected".to_string()),
        }?;
        if completion.is_closed() {
            return Err("decode client disconnected".to_string());
        }

        let body = serde_json::to_vec(&AttachDestinationRequest {
            version: 1,
            destination,
        })
        .map_err(|error| error.to_string())?;
        let request = Request::builder()
            .method(Method::PUT)
            .uri(format!(
                "http://{prefill_host}:{prefill_port}/prefills/{request_id}/destination"
            ))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))
            .map_err(|error| error.to_string())?;
        safe_to_cancel = false;
        // Dropping an in-flight PUT would discard the only proof that remote
        // RDMA has drained. Keep it alive after the client-facing deadline.
        let mut put = Box::pin(async move {
            let response = client
                .request(request)
                .await
                .map_err(|error| format!("prefill destination request failed: {error}"))?;
            let status = response.status();
            let body = response
                .into_body()
                .collect()
                .await
                .map(|body| body.to_bytes())
                .map_err(|error| format!("prefill destination response body failed: {error}"));
            Ok::<_, String>((status, body))
        });
        let (status, body) = match tokio::time::timeout(put_timeout, &mut put).await {
            Ok(Ok(response)) => {
                safe_to_cancel = true;
                response
            }
            Ok(Err(error)) => return Err(error),
            Err(_) => {
                let sender = control_sender.clone();
                let request_id = request_id.clone();
                tokio::spawn(async move {
                    // An HTTP response proves the prefill server has finished
                    // (or rejected) the transfer, regardless of its status.
                    if put.await.is_ok() {
                        let _ = sender.send(BatcherCommand::CancelDecode { request_id }).await;
                    }
                });
                return Err("prefill destination PUT timed out after 300 seconds".to_string());
            }
        };
        let body = body?;
        if !status.is_success() {
            return Err(format!(
                "prefill destination request returned {status}: {}",
                String::from_utf8_lossy(&body)
            ));
        }
        let receipt: TransferReceipt = serde_json::from_slice(&body)
            .map_err(|error| error.to_string())?;
        if receipt.request_id != request_id || receipt.status != "completed" {
            return Err("prefill returned an invalid transfer receipt".to_string());
        }
        if completion.is_closed() {
            return Err("decode client disconnected".to_string());
        }

        let (reply, receiver) = oneshot::channel();
        tokio::select! {
            biased;
            _ = completion.closed() => return Err("decode client disconnected".to_string()),
            result = control_sender.send(BatcherCommand::StartDecode {
                request_id: request_id.clone(),
                receipt,
                reply,
            }) => result.map_err(|_| "Batcher stopped before decode start".to_string())?,
        }
        tokio::select! {
            result = receiver => result.map_err(|_| "Batcher dropped decode start reply".to_string())?,
            _ = completion.closed() => Err("decode client disconnected".to_string()),
        }
    }
    .await;
    if result.is_err() && safe_to_cancel {
        let _ = control_sender
            .send(BatcherCommand::CancelDecode { request_id })
            .await;
    }
    result
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use hyper::body::Incoming;
    use tokenizers::Tokenizer;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    use super::super::InfireService;
    use crate::disaggregated::Destination;
    use crate::schema::ChatTemplate;
    use crate::{BatcherSenders, ExecutionMode};

    use super::*;

    #[tokio::test]
    async fn destination_put_waits_for_full_control_queue() {
        use hyper_util::rt::{TokioExecutor, TokioIo};
        use tokenizers::models::wordlevel::WordLevel;

        use infire_model_bundle::ModelType;

        let (admission_sender, mut admissions) = tokio::sync::mpsc::channel(1);
        let (command_sender, mut commands) = tokio::sync::mpsc::channel(1);
        command_sender
            .send(BatcherCommand::CancelDecode {
                request_id: "occupied".to_string(),
            })
            .await
            .unwrap();
        let tokenizer = Arc::new(Tokenizer::new(WordLevel::default()));
        let template = Arc::new(
            ChatTemplate::new(
                "{{ bos_token }}".to_string(),
                "<s>".to_string(),
                ModelType::Llama,
            )
            .unwrap(),
        );
        let bootstrap_client = Client::builder(TokioExecutor::new()).build_http();
        let service = InfireService::new(
            tokenizer.clone(),
            tokenizer,
            template,
            BatcherSenders {
                admission: admission_sender.clone(),
                control: command_sender,
            },
            None,
            ExecutionMode::Prefill,
            true,
            bootstrap_client,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (server_io, _) = listener.accept().await.unwrap();
            hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(server_io), service)
                .await
                .unwrap();
        });
        let client_io = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (mut client, connection) =
            hyper::client::conn::http1::handshake(TokioIo::new(client_io))
                .await
                .unwrap();
        tokio::spawn(connection);

        let body = serde_json::json!({
            "version": 1,
            "destination": {
                "prompt_token_count": 1, "prefill_token_count": 1, "prompt_token_digest": "digest",
                "layout": {
                    "protocol_version": 1, "layout_version": 1,
                    "architecture": "kimi", "cache_dtype": "fp8_e4m3", "tokens_per_page": 64,
                    "layer_count": 1, "row_width": 1, "row_bytes": 1, "page_bytes": 64,
                    "tensor_parallel_size": 1, "pipeline_parallel_size": 1
                },
                "mooncake": { "endpoint": "unused", "ranks": [] }
            }
        });
        let request = Request::builder()
            .method(Method::PUT)
            .uri("/prefills/queued/destination")
            .body(Full::new(Bytes::from(serde_json::to_vec(&body).unwrap())))
            .unwrap();
        let mut pending = Box::pin(client.send_request(request));
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut pending)
                .await
                .is_err()
        );

        assert!(matches!(
            commands.recv().await.unwrap(),
            BatcherCommand::CancelDecode { .. }
        ));
        let command = tokio::time::timeout(Duration::from_secs(2), commands.recv())
            .await
            .unwrap()
            .unwrap();
        let BatcherCommand::AttachPrefillDestination {
            request_id, reply, ..
        } = command
        else {
            panic!("expected destination attachment");
        };
        assert_eq!(request_id, "queued");
        let receipt = TransferReceipt {
            version: 1,
            request_id,
            status: "completed".to_string(),
            transferred_tokens: 1,
            transferred_bytes: 64,
            first_token: 7,
            finished: true,
        };
        reply.send(Ok(receipt.clone())).unwrap();
        let response = tokio::time::timeout(Duration::from_secs(2), pending)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<TransferReceipt>(&bytes).unwrap(),
            receipt
        );
        // A saturated admission channel must not stall a subsequent bootstrap
        // destination PUT: its control message is routed independently.
        let (task, _response_receiver) = decode_test_task();
        admission_sender
            .send(BatcherCommand::Generate(task))
            .await
            .unwrap();
        let request = Request::builder()
            .method(Method::PUT)
            .uri("/prefills/second/destination")
            .body(Full::new(Bytes::from(serde_json::to_vec(&body).unwrap())))
            .unwrap();
        let mut pending = Box::pin(client.send_request(request));
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut pending)
                .await
                .is_err()
        );
        let BatcherCommand::AttachPrefillDestination {
            request_id, reply, ..
        } = tokio::time::timeout(Duration::from_secs(2), commands.recv())
            .await
            .unwrap()
            .unwrap()
        else {
            panic!("expected destination attachment past saturated admission channel");
        };
        assert_eq!(request_id, "second");
        let receipt = TransferReceipt {
            request_id,
            ..receipt
        };
        reply.send(Ok(receipt)).unwrap();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), pending)
                .await
                .unwrap()
                .unwrap()
                .status(),
            200
        );
        assert!(matches!(
            admissions.try_recv(),
            Ok(BatcherCommand::Generate(_))
        ));
        server.abort();
    }

    #[tokio::test]
    async fn decode_request_reaches_batcher_with_single_command_slot() {
        use hyper_util::rt::{TokioExecutor, TokioIo};
        use infire_model_bundle::ModelType;
        use tokenizers::models::wordlevel::WordLevel;

        let (command_sender, mut commands) = tokio::sync::mpsc::channel(1);
        let (control_sender, _controls) = tokio::sync::mpsc::channel(1);
        let tokenizer = Arc::new(Tokenizer::new(
            WordLevel::builder()
                .vocab([("hello".to_string(), 7)].into_iter().collect())
                .unk_token("hello".to_string())
                .build()
                .unwrap(),
        ));
        let template = Arc::new(
            ChatTemplate::new(
                "{{ bos_token }}".to_string(),
                "<s>".to_string(),
                ModelType::Llama,
            )
            .unwrap(),
        );
        let service = InfireService::new(
            tokenizer.clone(),
            tokenizer,
            template,
            BatcherSenders {
                admission: command_sender,
                control: control_sender,
            },
            None,
            ExecutionMode::Decode,
            true,
            Client::builder(TokioExecutor::new()).build_http(),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (server_io, _) = listener.accept().await.unwrap();
            hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(server_io), service)
                .await
                .unwrap();
        });
        let client_io = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (mut client, connection) =
            hyper::client::conn::http1::handshake(TokioIo::new(client_io))
                .await
                .unwrap();
        tokio::spawn(connection);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/completions")
            .body(Full::new(Bytes::from(
                serde_json::to_vec(&serde_json::json!({
                    "prompt": "hello", "raw": true, "stream": true,
                    "request_id": "queued", "prefill_host": "127.0.0.1",
                    "prefill_port": 8998, "seed": 1, "max_tokens": 1
                }))
                .unwrap(),
            )))
            .unwrap();
        let mut pending = Box::pin(client.send_request(request));
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut pending)
                .await
                .is_err()
        );
        let command = tokio::time::timeout(Duration::from_secs(2), commands.recv())
            .await
            .unwrap()
            .unwrap();
        let BatcherCommand::PrepareDecode { reply, .. } = command else {
            panic!("expected decode preparation");
        };
        reply.send(Err("test rejection".to_string())).unwrap();
        let response = tokio::time::timeout(Duration::from_secs(2), pending)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), 500);
        server.abort();
    }

    fn decode_test_task() -> (InfireTask, UnboundedReceiver<u32>) {
        let (response_sender, response_receiver) = unbounded_channel();
        (
            InfireTask {
                prompt: vec![7],
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                presence_penalty: None,
                repetition_penalty: None,
                frequency_penalty: None,
                seed: Some(1),
                response_sender,
                max_tokens: 1,
                ignore_eos: true,
            },
            response_receiver,
        )
    }

    #[tokio::test]
    async fn disconnected_decode_cancels_prepared_session_before_transfer() {
        use hyper_util::rt::TokioExecutor;

        let (sender, mut commands) = tokio::sync::mpsc::channel(1);
        let (control_sender, mut controls) = tokio::sync::mpsc::channel(1);
        let (task, _response_receiver) = decode_test_task();
        let client = Client::builder(TokioExecutor::new()).build_http();
        let (mut completion, receiver) = oneshot::channel();
        let work = tokio::spawn(async move {
            orchestrate_decode(
                "disconnected".to_string(),
                "localhost".to_string(),
                8998,
                task,
                sender,
                control_sender,
                client,
                &mut completion,
                Duration::from_secs(300),
            )
            .await
        });
        let BatcherCommand::PrepareDecode {
            request_id, reply, ..
        } = tokio::time::timeout(Duration::from_secs(2), commands.recv())
            .await
            .unwrap()
            .unwrap()
        else {
            panic!("expected decode preparation");
        };
        assert_eq!(request_id, "disconnected");
        drop(receiver);
        let BatcherCommand::CancelDecode { request_id } =
            tokio::time::timeout(Duration::from_secs(2), controls.recv())
                .await
                .unwrap()
                .unwrap()
        else {
            panic!("expected cancellation before PUT");
        };
        assert_eq!(request_id, "disconnected");
        assert_eq!(
            work.await.unwrap().unwrap_err(),
            "decode client disconnected"
        );
        drop(reply);
    }

    #[tokio::test]
    async fn disconnected_or_timed_out_decode_waits_for_transfer_before_cancellation() {
        use std::sync::Arc;

        use hyper::service::service_fn;
        use hyper_util::rt::{TokioExecutor, TokioIo};
        use tokio::sync::Notify;

        for timed_out in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let seen = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let (server_seen, server_release) = (seen.clone(), release.clone());
            let server = tokio::spawn(async move {
                let (socket, _) = listener.accept().await.unwrap();
                hyper::server::conn::http1::Builder::new()
                    .serve_connection(
                        TokioIo::new(socket),
                        service_fn(move |_: Request<Incoming>| {
                            let (seen, release) = (server_seen.clone(), server_release.clone());
                            async move {
                                seen.notify_one();
                                release.notified().await;
                                let receipt = TransferReceipt {
                                    version: 1,
                                    request_id: "inflight".to_string(),
                                    status: "completed".to_string(),
                                    transferred_tokens: 1,
                                    transferred_bytes: 64,
                                    first_token: 9,
                                    finished: false,
                                };
                                Ok::<_, std::convert::Infallible>(Response::new(Full::new(
                                    Bytes::from(serde_json::to_vec(&receipt).unwrap()),
                                )))
                            }
                        }),
                    )
                    .await
                    .unwrap();
            });
            let destination: Destination = serde_json::from_value(serde_json::json!({
                "prompt_token_count": 1, "prefill_token_count": 1, "prompt_token_digest": "digest",
                "layout": {
                    "protocol_version": 1, "layout_version": 1,
                    "architecture": "kimi", "cache_dtype": "fp8_e4m3", "tokens_per_page": 64,
                    "layer_count": 1, "row_width": 1, "row_bytes": 1, "page_bytes": 64,
                    "tensor_parallel_size": 1, "pipeline_parallel_size": 1
                },
                "mooncake": { "endpoint": "unused", "ranks": [] }
            }))
            .unwrap();
            let (sender, mut commands) = tokio::sync::mpsc::channel(2);
            let (control_sender, mut controls) = tokio::sync::mpsc::channel(2);
            let (task, _response_receiver) = decode_test_task();
            let client = Client::builder(TokioExecutor::new()).build_http();
            let (mut completion, receiver) = oneshot::channel();
            let mut work = tokio::spawn(async move {
                orchestrate_decode(
                    "inflight".to_string(),
                    "127.0.0.1".to_string(),
                    port,
                    task,
                    sender,
                    control_sender,
                    client,
                    &mut completion,
                    if timed_out {
                        Duration::from_millis(20)
                    } else {
                        Duration::from_secs(300)
                    },
                )
                .await
            });
            let BatcherCommand::PrepareDecode { reply, .. } =
                tokio::time::timeout(Duration::from_secs(2), commands.recv())
                    .await
                    .unwrap()
                    .unwrap()
            else {
                panic!("expected decode preparation");
            };
            reply.send(Ok(destination)).unwrap();
            tokio::time::timeout(Duration::from_secs(2), seen.notified())
                .await
                .unwrap();
            if timed_out {
                let error = tokio::time::timeout(Duration::from_secs(2), &mut work)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap_err();
                assert!(error.contains("timed out"), "{error}");
            } else {
                drop(receiver);
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(100), controls.recv())
                    .await
                    .is_err()
            );
            release.notify_one();
            let BatcherCommand::CancelDecode { request_id } =
                tokio::time::timeout(Duration::from_secs(2), controls.recv())
                    .await
                    .unwrap()
                    .unwrap()
            else {
                panic!("expected cancellation after transfer");
            };
            assert_eq!(request_id, "inflight");
            if !timed_out {
                assert_eq!(
                    work.await.unwrap().unwrap_err(),
                    "decode client disconnected"
                );
            }
            server.abort();
        }
    }
}
