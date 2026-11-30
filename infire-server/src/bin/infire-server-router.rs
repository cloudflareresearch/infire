use std::convert::Infallible;
use std::error::Error;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Parser;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1;
use hyper::service::Service;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde_json::Value;
use tokio::net::TcpListener;

static REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

type BoxError = Box<dyn Error + Send + Sync>;
type ResponseBody = BoxBody<Bytes, BoxError>;

#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value = "0.0.0.0")]
    listen_ip: String,

    #[arg(long, default_value_t = 3000)]
    listen_port: u16,

    #[arg(long, default_value = "http://infire-prefill:3000/v1/completions")]
    prefill_url: String,

    #[arg(long, default_value = "http://infire-decode:3000/v1/completions")]
    decode_url: String,

    #[arg(long, default_value = "infire-prefill")]
    prefill_host: String,

    #[arg(long, default_value_t = 8998)]
    prefill_port: u16,
}

#[derive(Clone)]
struct RouterService {
    client: Client<HttpConnector, Full<Bytes>>,
    prefill_url: String,
    decode_url: String,
    prefill_host: String,
    prefill_port: u16,
}

impl Service<Request<Incoming>> for RouterService {
    type Response = Response<ResponseBody>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn call(&self, request: Request<Incoming>) -> Self::Future {
        let client = self.client.clone();
        let prefill_url = self.prefill_url.clone();
        let decode_url = self.decode_url.clone();
        let prefill_host = self.prefill_host.clone();
        let prefill_port = self.prefill_port;
        Box::pin(async move {
            Ok(route_request(
                client,
                request,
                &prefill_url,
                &decode_url,
                &prefill_host,
                prefill_port,
            )
            .await
            .unwrap_or_else(|error| text_response(StatusCode::BAD_GATEWAY, error.to_string())))
        })
    }
}

fn request_id_and_default_seed() -> (String, u64) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after Unix epoch")
        .as_nanos();
    let sequence = REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    (
        format!("{timestamp:032x}-{sequence:016x}"),
        (timestamp as u64) ^ sequence.rotate_left(32),
    )
}

fn upstream_url(configured_url: &str, request_path: &str) -> Result<String, BoxError> {
    const OPENAI_PATHS: [&str; 2] = ["/v1/completions", "/v1/chat/completions"];

    let base = OPENAI_PATHS
        .iter()
        .find_map(|path| configured_url.strip_suffix(path))
        .ok_or("upstream URL must end in /v1/completions or /v1/chat/completions")?;
    Ok(format!("{base}{request_path}"))
}

fn is_openai_route(method: &Method, path: &str) -> bool {
    method == Method::POST && matches!(path, "/v1/completions" | "/v1/chat/completions")
}

fn insert_default_seed(payload: &mut Value, seed: u64) -> Result<(), BoxError> {
    let object = payload
        .as_object_mut()
        .ok_or("completion request body must be a JSON object")?;
    object.entry("seed").or_insert_with(|| seed.into());
    Ok(())
}

fn paired_request(
    url: &str,
    headers: &hyper::HeaderMap,
    mut payload: Value,
    request_id: &str,
    bootstrap: Option<(&str, u16)>,
) -> Result<Request<Full<Bytes>>, BoxError> {
    let object = payload
        .as_object_mut()
        .ok_or("completion request body must be a JSON object")?;
    object.insert("request_id".to_string(), request_id.into());
    object.remove("disagg");
    object.remove("phase");
    object.remove("prefill_host");
    object.remove("prefill_port");
    if let Some((host, port)) = bootstrap {
        object.insert("prefill_host".to_string(), host.into());
        object.insert("prefill_port".to_string(), port.into());
    }

    let mut request =
        Request::post(url).body(Full::new(Bytes::from(serde_json::to_vec(&payload)?)))?;
    *request.headers_mut() = headers.clone();
    request.headers_mut().remove(HOST);
    request.headers_mut().remove(CONTENT_LENGTH);
    request
        .headers_mut()
        .insert(CONTENT_TYPE, "application/json".parse()?);
    Ok(request)
}

async fn route_request(
    client: Client<HttpConnector, Full<Bytes>>,
    request: Request<Incoming>,
    prefill_url: &str,
    decode_url: &str,
    prefill_host: &str,
    prefill_port: u16,
) -> Result<Response<ResponseBody>, BoxError> {
    let request_path = request.uri().path();
    if !is_openai_route(request.method(), request_path) {
        return Ok(text_response(StatusCode::NOT_FOUND, "not found"));
    }

    let prefill_url = upstream_url(prefill_url, request_path)?;
    let decode_url = upstream_url(decode_url, request_path)?;
    let (parts, body) = request.into_parts();
    let mut payload: Value = serde_json::from_slice(&body.collect().await?.to_bytes())?;
    let (request_id, seed) = request_id_and_default_seed();
    insert_default_seed(&mut payload, seed)?;
    let prefill = paired_request(
        &prefill_url,
        &parts.headers,
        payload.clone(),
        &request_id,
        None,
    )?;
    let decode = paired_request(
        &decode_url,
        &parts.headers,
        payload,
        &request_id,
        Some((prefill_host, prefill_port)),
    )?;

    let prefill = client.request(prefill);
    let decode = client.request(decode);
    tokio::pin!(prefill, decode);
    let mut prefill_done = false;
    let mut decode_response = None;
    while !prefill_done || decode_response.is_none() {
        tokio::select! {
            response = &mut prefill, if !prefill_done => {
                let response = response?;
                if !response.status().is_success() {
                    return Err(format!("prefill returned HTTP {}", response.status()).into());
                }
                prefill_done = true;
            }
            response = &mut decode, if decode_response.is_none() => {
                let response = response?;
                if !response.status().is_success() {
                    let (parts, body) = response.into_parts();
                    return Ok(Response::from_parts(parts, body.map_err(Into::into).boxed()));
                }
                decode_response = Some(response);
            }
        }
    }
    let Some(response) = decode_response else {
        return Err("decode response is missing".into());
    };
    let (parts, body) = response.into_parts();
    Ok(Response::from_parts(
        parts,
        body.map_err(Into::into).boxed(),
    ))
}

fn text_response(status: StatusCode, message: impl Into<String>) -> Response<ResponseBody> {
    let body = Full::new(Bytes::from(format!("{}\n", message.into())))
        .map_err(|never| match never {})
        .boxed();
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "text/plain")
        .body(body)
        .expect("static response is valid")
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), BoxError> {
    let args = Args::parse();
    let listener = TcpListener::bind(format!("{}:{}", args.listen_ip, args.listen_port)).await?;
    let client = Client::builder(TokioExecutor::new()).build_http();
    println!("Listening on {}", listener.local_addr()?);

    loop {
        let (stream, _) = listener.accept().await?;
        let service = RouterService {
            client: client.clone(),
            prefill_url: args.prefill_url.clone(),
            decode_url: args.decode_url.clone(),
            prefill_host: args.prefill_host.clone(),
            prefill_port: args.prefill_port,
        };
        tokio::spawn(async move {
            if let Err(error) = http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .await
            {
                eprintln!("Error serving router connection: {error:?}");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn paired_request_overwrites_internal_control_fields() {
        let headers = hyper::HeaderMap::from_iter([
            (HOST, "public.example".parse().unwrap()),
            (CONTENT_LENGTH, "1".parse().unwrap()),
        ]);
        let payload = serde_json::json!({
            "prompt": "test",
            "disagg": false,
            "request_id": "client-value",
            "phase": "client-value",
            "prefill_host": "client-value",
            "prefill_port": 2
        });

        let request = paired_request(
            "http://prefill/v1/completions",
            &headers,
            payload,
            "router-id",
            Some(("prefill", 8998)),
        )
        .unwrap();
        assert_eq!(request.uri(), "http://prefill/v1/completions");
        assert!(!request.headers().contains_key(HOST));
        assert!(!request.headers().contains_key(CONTENT_LENGTH));

        let body = request.into_body().collect().await.unwrap();
        let value: Value = serde_json::from_slice(&body.to_bytes()).unwrap();
        assert_eq!(value["request_id"], "router-id");
        assert_eq!(value["prefill_host"], "prefill");
        assert_eq!(value["prefill_port"], 8998);
        assert!(value.get("disagg").is_none());
        assert!(value.get("phase").is_none());
    }

    #[test]
    fn upstream_url_preserves_openai_endpoint() {
        assert_eq!(
            upstream_url("http://prefill:3000/v1/completions", "/v1/chat/completions").unwrap(),
            "http://prefill:3000/v1/chat/completions"
        );
        assert_eq!(
            upstream_url("http://decode:3000/v1/chat/completions", "/v1/completions").unwrap(),
            "http://decode:3000/v1/completions"
        );
    }

    #[test]
    fn upstream_url_rejects_unknown_endpoint() {
        assert!(upstream_url("http://prefill:3000/generate", "/v1/chat/completions").is_err());
    }

    #[test]
    fn accepts_completion_and_chat_completion_posts() {
        assert!(is_openai_route(&Method::POST, "/v1/completions"));
        assert!(is_openai_route(&Method::POST, "/v1/chat/completions"));
        assert!(!is_openai_route(&Method::GET, "/v1/chat/completions"));
        assert!(!is_openai_route(&Method::POST, "/v1/models"));
    }

    #[test]
    fn inserts_default_seed_without_overwriting_client_seed() {
        let mut payload = serde_json::json!({"messages": []});
        insert_default_seed(&mut payload, 42).unwrap();
        assert_eq!(payload["seed"], 42);

        insert_default_seed(&mut payload, 99).unwrap();
        assert_eq!(payload["seed"], 42);
    }
    #[tokio::test]
    async fn decode_failure_returns_before_prefill_response() {
        use std::sync::Arc;
        use tokio::sync::Notify;
        use tokio::time::{Duration, timeout};

        use hyper::service::service_fn;

        let prefill = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let prefill_addr = prefill.local_addr().unwrap();
        let seen_prefill = Arc::new(Notify::new());
        let seen_on_server = seen_prefill.clone();
        let prefill_server = tokio::spawn(async move {
            let (socket, _) = prefill.accept().await.unwrap();
            hyper::server::conn::http1::Builder::new()
                .serve_connection(
                    TokioIo::new(socket),
                    service_fn(move |_: Request<Incoming>| {
                        seen_on_server.notify_one();
                        async {
                            std::future::pending::<Result<Response<Full<Bytes>>, Infallible>>()
                                .await
                        }
                    }),
                )
                .await
                .unwrap();
        });
        let decode = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let decode_addr = decode.local_addr().unwrap();
        let decode_server = tokio::spawn(async move {
            let (socket, _) = decode.accept().await.unwrap();
            hyper::server::conn::http1::Builder::new()
                .serve_connection(
                    TokioIo::new(socket),
                    service_fn(|_: Request<Incoming>| async {
                        Ok::<_, Infallible>(
                            Response::builder()
                                .status(500)
                                .body(Full::new(Bytes::from_static(b"decode unavailable")))
                                .unwrap(),
                        )
                    }),
                )
                .await
                .unwrap();
        });
        let router = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let router_addr = router.local_addr().unwrap();
        let service = RouterService {
            client: Client::builder(TokioExecutor::new()).build_http(),
            prefill_url: format!("http://{prefill_addr}/v1/completions"),
            decode_url: format!("http://{decode_addr}/v1/completions"),
            prefill_host: "localhost".to_string(),
            prefill_port: 8998,
        };
        let router_server = tokio::spawn(async move {
            let (socket, _) = router.accept().await.unwrap();
            hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(socket), service)
                .await
                .unwrap();
        });
        let stream = tokio::net::TcpStream::connect(router_addr).await.unwrap();
        let (mut client, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .unwrap();
        tokio::spawn(connection);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/completions")
            .body(Full::new(Bytes::from_static(b"{\"prompt\":\"x\"}")))
            .unwrap();
        let response = tokio::spawn(async move { client.send_request(request).await.unwrap() });
        timeout(Duration::from_secs(2), seen_prefill.notified())
            .await
            .unwrap();
        let response = timeout(Duration::from_secs(2), response)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&body[..], b"decode unavailable");
        prefill_server.abort();
        decode_server.abort();
        router_server.abort();
    }
}
