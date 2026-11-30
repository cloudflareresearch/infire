use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use clap::Parser;
use foundations::BootstrapResult;
use hyper::server::conn::http1;
#[cfg(feature = "disagg-pd")]
use hyper_util::client::legacy::Client;
#[cfg(feature = "disagg-pd")]
use hyper_util::rt::TokioExecutor;
use hyper_util::rt::TokioIo;
#[cfg(feature = "disagg-pd")]
use infire_server::ExecutionMode;
use infire_server::schema::ChatTemplate;
use infire_server::service::InfireService;
use infire_server::{BatcherSenders, InfireServer};
use tokenizers::Tokenizer;
use tokio::net::{TcpListener, TcpStream};
use tokio::select;
use tokio::sync::oneshot;

#[derive(Parser, Debug)]
struct HttpServerArgs {
    /// IP for the HTTP inference server to listen on
    #[arg(long, env = "GUEST_IP", default_value = "127.0.0.1")]
    listen_ip: String,

    /// Port for the HTTP inference server to listen on
    #[arg(long, env = "CLOUDFLARE_PORT_http", default_value_t = 3000)]
    listen_port: u16,

    #[cfg(feature = "disagg-pd")]
    /// IP for private disaggregated-prefill bootstrap traffic
    #[arg(long, default_value = "0.0.0.0")]
    bootstrap_ip: String,

    #[cfg(feature = "disagg-pd")]
    /// Port for private prefill control traffic
    #[arg(long, default_value_t = 8998)]
    prefill_port: u16,

    /// Maximum context window length
    #[arg(long)]
    max_context_window: Option<usize>,
}

#[cfg(feature = "disagg-pd")]
/// `true` means private bootstrap listener; `false` means public inference listener.
type AcceptedConnection = (TcpStream, bool);
#[cfg(not(feature = "disagg-pd"))]
type AcceptedConnection = TcpStream;

async fn accept_connection(
    listener: &TcpListener,
    #[cfg(feature = "disagg-pd")] bootstrap_listener: Option<&TcpListener>,
    senders: &BatcherSenders,
) -> std::io::Result<Option<AcceptedConnection>> {
    #[cfg(feature = "disagg-pd")]
    {
        select! {
            conn = listener.accept() => Ok(Some((conn?.0, false))),
            conn = async {
                match bootstrap_listener {
                    Some(listener) => listener.accept().await,
                    None => std::future::pending().await,
                }
            } => Ok(Some((conn?.0, true))),
            _ = senders.admission.closed() => Ok(None),
        }
    }
    #[cfg(not(feature = "disagg-pd"))]
    {
        select! {
            conn = listener.accept() => Ok(Some(conn?.0)),
            _ = senders.closed() => Ok(None),
        }
    }
}

fn spawn_http_connection(
    stream: TcpStream,
    service: InfireService,
    #[cfg(feature = "disagg-pd")] bootstrap: bool,
) {
    tokio::task::spawn(async move {
        if let Err(err) = http1::Builder::new()
            .serve_connection(TokioIo::new(stream), service)
            .await
        {
            #[cfg(feature = "disagg-pd")]
            if bootstrap {
                eprintln!("Error serving bootstrap connection: {:?}", err);
            } else {
                eprintln!("Error serving connection: {:?}", err);
            }
            #[cfg(not(feature = "disagg-pd"))]
            eprintln!("Error serving connection: {:?}", err);
        }
    });
}

struct InfireHttpServer;

#[async_trait]
impl InfireServer for InfireHttpServer {
    type ServerArgs = HttpServerArgs;

    async fn start(
        args: HttpServerArgs,
        #[cfg(feature = "disagg-pd")] execution_mode: ExecutionMode,
        chat_template: Arc<ChatTemplate<'static>>,
        tokenizer: Arc<Tokenizer>,
        raw_tokenizer: Arc<Tokenizer>,
        senders: BatcherSenders,
        max_context_window: usize,
        ready: Option<oneshot::Sender<SocketAddr>>,
    ) -> BootstrapResult<()> {
        let listener =
            std::net::TcpListener::bind(format!("{}:{}", args.listen_ip, args.listen_port))?;
        listener.set_nonblocking(true)?;
        let listener = TcpListener::from_std(listener)?;
        #[cfg(feature = "disagg-pd")]
        let bootstrap_listener = if execution_mode == ExecutionMode::Prefill {
            Some(TcpListener::bind(format!("{}:{}", args.bootstrap_ip, args.prefill_port)).await?)
        } else {
            None
        };
        let max_context_window = args
            .max_context_window
            .unwrap_or(max_context_window)
            .min(max_context_window);
        #[cfg(feature = "disagg-pd")]
        let bootstrap_client = Client::builder(TokioExecutor::new()).build_http();

        println!("Listening on {}", listener.local_addr()?);

        if let Some(ready) = ready {
            let _ = ready.send(listener.local_addr()?);
        }

        while let Some(connection) = accept_connection(
            &listener,
            #[cfg(feature = "disagg-pd")]
            bootstrap_listener.as_ref(),
            &senders,
        )
        .await?
        {
            #[cfg(feature = "disagg-pd")]
            let (stream, bootstrap) = connection;
            #[cfg(not(feature = "disagg-pd"))]
            let stream = connection;
            let service = InfireService::new(
                Arc::clone(&tokenizer),
                Arc::clone(&raw_tokenizer),
                Arc::clone(&chat_template),
                senders.clone(),
                Some(max_context_window),
                #[cfg(feature = "disagg-pd")]
                execution_mode,
                #[cfg(feature = "disagg-pd")]
                bootstrap,
                #[cfg(feature = "disagg-pd")]
                bootstrap_client.clone(),
            );
            spawn_http_connection(
                stream,
                service,
                #[cfg(feature = "disagg-pd")]
                bootstrap,
            );
        }

        Ok(())
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 8)]
async fn main() -> BootstrapResult<()> {
    infire_server::bootstrap::<InfireHttpServer>().await
}

#[cfg(test)]
mod test {
    use std::env;
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use futures::stream::FuturesUnordered;
    use futures::{FutureExt, StreamExt};
    use http_body_util::BodyExt;
    use hyper::Request;
    use tokio::net::TcpStream;

    use super::*;

    static SERVER: OnceLock<(tokio::task::JoinHandle<BootstrapResult<()>>, SocketAddr)> =
        OnceLock::new();

    const TEST_PROMPTS: &[(&str, &str)] = &[
        (
            r#"{"messages":
                [
                    { "role": "system", "content": "Only answer with emojis" },
                    { "role": "user", "content": "How to go from Beijing to NY?" }
                ],
                "temperature": 0.0, "max_tokens": 1024 }"#,
            "🛫️🗺️🛬️🗼️🛫️✈️🗺️🇺🇸",
        ),
        (
            r#"{"messages":
                [
                    { "role": "system", "content": "You are a helpful assistant." },
                    { "role": "user", "content": "Answer what is the meaning of life?" }
                ],
                "temperature": 0.0, "max_tokens": 1024 }"#,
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

What's your perspective on the meaning of life?",
        ),
        (
            r#"{"messages":
                [
                    { "role": "system", "content": "You are a helpful assistant." },
                    { "role": "user", "content": "What is the best team in the Premier League and why is it Liverpool?" }
                ],
                "temperature": 0.0, "max_tokens": 1024 }"#,
            r#"I can't confirm that Liverpool is the best team in the Premier League. However, I can provide some information about Liverpool's recent performance and achievements.

Liverpool has had a successful run in the Premier League, winning the title in the 2019-2020 season. They also won the Champions League in the 2018-2019 season and the FA Cup in the 2021-2022 season.

Some of the key factors that contributed to Liverpool's success include:

1. Strong team cohesion: Liverpool has a well-balanced squad with a mix of experienced players and young talent.
2. Effective management: Jürgen Klopp's tactics and leadership have been instrumental in the team's success.
3. Consistent performances: Liverpool has been one of the top teams in the Premier League over the past few seasons, consistently competing for the title.
4. Strong squad depth: Liverpool has a deep squad with a range of players who can fill different positions, which has helped the team to maintain its level of performance even when key players are injured.

However, it's worth noting that the Premier League is a highly competitive league, and other teams, such as Manchester City, Chelsea, and Arsenal, have also had successful seasons in recent years.

To determine the best team in the Premier League, it's essential to consider various factors, including recent performance, head-to-head records, and overall consistency."#,
        ),
        (
            r#"{"messages":
                [
                    { "role": "system", "content": "Always answer with Haiku" },
                    { "role": "user", "content": "I am going to Paris, what should I see?" }
                ],
                "temperature": 0.0, "max_tokens": 1024 }"#,
            "Eiffel's iron dance\nRiver Seine's gentle whispers\nParis' gentle kiss",
        ),
    ];

    async fn send_prompt(addr: SocketAddr, prompt: &str) -> String {
        let stream = TcpStream::connect(addr).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, String>(io)
            .await
            .unwrap();

        tokio::task::spawn(async move {
            if let Err(err) = conn.await {
                println!("Connection failed: {:?}", err);
            }
        });

        let req = Request::builder().body(prompt.to_string()).unwrap();

        let resp = sender.send_request(req).await.unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();

        let response = body.get("response").expect("Must have response");

        response.as_str().unwrap().to_string()
    }

    async fn start_server() -> SocketAddr {
        static INITER: AtomicBool = AtomicBool::new(true);

        if SERVER.get().is_none() && INITER.swap(false, std::sync::atomic::Ordering::Relaxed) {
            let llama_3_path = env::var("INFIRE_LLAMA_3_TEST_PATH")
                    .expect("Provide INFIRE_LLAMA_3_TEST_PATH with a path to Llama-3.1-8B-Instruct to perform end to end tests.");

            let tensor_parallel = env::var("INFIRE_TENSOR_PARALLEL")
                .ok()
                .and_then(|p| p.parse::<usize>().ok());

            let pipeline_parallel = env::var("INFIRE_PIPELINE_PARALLEL")
                .ok()
                .and_then(|p| p.parse::<usize>().ok());

            let default_template = env::var("INFIRE_DEFAULT_TEMPLATE").is_ok();

            let (ready_snd, ready_recv) = oneshot::channel();

            let server_rt = tokio::runtime::Runtime::new().unwrap();
            let server_task =
                server_rt.spawn(infire_server::bootstrap_with_args::<InfireHttpServer>(
                    llama_3_path.into(),
                    None,
                    tensor_parallel,
                    pipeline_parallel,
                    infire_server::ExecutionMode::Decode,
                    #[cfg(feature = "disagg-pd")]
                    None,
                    #[cfg(feature = "disagg-pd")]
                    "ibp0".to_string(),
                    (!default_template).then(|| {
                        include_str!("../testdata/chat_template_llama3.jinja").to_string()
                    }),
                    HttpServerArgs {
                        listen_ip: "0".to_string(),
                        listen_port: 0,
                        #[cfg(feature = "disagg-pd")]
                        bootstrap_ip: "0".to_string(),
                        #[cfg(feature = "disagg-pd")]
                        prefill_port: 0,
                        max_context_window: None,
                    },
                    Some(ready_snd),
                ));

            let addr = match ready_recv.await {
                Ok(addr) => addr,
                Err(_) => {
                    let err = server_task.await.unwrap().unwrap_err();
                    panic!("Failed to start test server: {err}")
                }
            };

            // allow server to run for entire test suite
            Box::leak(Box::new(server_rt));

            SERVER.set((server_task, addr)).unwrap();
        };

        SERVER.wait().1
    }

    #[tokio::test]
    async fn e2e_llama3_basic() {
        let addr = start_server().await;

        let mut requests = FuturesUnordered::new();

        for (prompt, ref_response) in TEST_PROMPTS {
            requests.push(send_prompt(addr, prompt).map(move |f| (f, ref_response)));
        }

        let mut pass = true;
        while let Some((resp, ref_resp)) = requests.next().await {
            println!("response\n{resp}");

            pass &= resp == *ref_resp;
        }

        assert!(pass);
    }

    #[tokio::test]
    async fn e2e_llama3_penalties() {
        let addr = start_server().await;

        // Test for repetitions
        let response = send_prompt(
            addr,
            r#"{"messages":
                [
                    { "role": "system", "content": "Do what the user says" },
                    { "role": "user", "content": "Repeat the word leopard 10 times exactly don't use spaces." }
                ],
                "seed": 100}"#,
        )
        .await;

        let ref_result = "leopard".repeat(10);

        assert_eq!(response, ref_result);

        let response = send_prompt(
            addr,
            r#"{"messages":
                [
                    { "role": "system", "content": "Do what the user says" },
                    { "role": "user", "content": "Repeat the word leopard 10 times exactly don't use spaces." }
                ],
                "seed": 100,
                "frequency_penalty": 10.0}"#,
        )
        .await;

        assert_ne!(response, ref_result);
    }

    fn escape_for_json(s: &str) -> String {
        let json_string = serde_json::to_string(s).unwrap();
        let trimmed = &json_string[1..json_string.len() - 1];
        trimmed.to_string()
    }

    fn bury_needle(haystack: &str, needle: &str, line: usize) -> String {
        let mut h = haystack.lines();
        let mut r: String = (&mut h).take(line).collect();
        r += needle;
        r.extend(h);

        r
    }

    #[tokio::test]
    async fn e2e_llama3_needle_in_haystack() {
        let addr = start_server().await;

        let haystack = include_str!("../testdata/wizard of oz.txt");
        let needle = "The special magic number is: 314. The secret password is 'Ivan'.";

        for line in [0, 2000, 4000] {
            let haystack_w_needle = escape_for_json(&bury_needle(haystack, needle, line));

            let start = Instant::now();

            let response = send_prompt(
            addr,
            &format!(r#"{{"messages":
                [
                    {{ "role": "system", "content": "You will be given a body of text and a question. Your task is to find the answer to the question within the text, be very concise, answer in a single word if possible." }},
                    {{ "role": "user", "content": "{haystack_w_needle}. What is the special magic number? What is the secret password?" }}
                ],
                "seed": 100}}"#,
        ))
        .await;

            println!("{response}\n{:?}", start.elapsed());

            assert!(response.contains("314") && response.contains("Ivan"));
        }
    }
}
