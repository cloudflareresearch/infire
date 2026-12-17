# Infire

Infire is an inference engine we built at Cloudflare to see how much more work we could get from each GPU. It's written in Rust and uses CUDA kernels to load models, batch requests, and generate text.

We're sharing it as a reference implementation for people interested in LLM inference. It isn't production-ready, and it doesn't keep up with every new model or serving feature.

Infire supports Llama 3.1, experimental Llama 4, and Kimi K2 text models. Its server accepts OpenAI-compatible chat and completion requests, and supports tensor and pipeline parallelism for multi-GPU setups. There's a Python API too.

An experimental Qwen2.5 integration is available; see [its scope and validation steps](docs/qwen2.md).

## Getting started

You'll need an NVIDIA GPU, driver, CUDA toolkit 13.0 or newer, a Rust toolchain, and a supported model. No weights are included. Point `--model-path` at a model directory containing its config, tokenizer, and weights. See [development setup](docs/DEVELOPING.md) for build and test instructions.

```bash
cargo run -p infire-server --bin infire-server -- --model-path /path/to/model
```

The server listens on `127.0.0.1:3000` by default. In another terminal, send a chat request:

```bash
curl -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}' \
  http://127.0.0.1:3000/v1/chat/completions
```

To run prefill and decode on separate servers, see [disaggregated prefill/decode](docs/disagg-pd.md). It uses Mooncake and RDMA, requires the `disagg-pd` feature, and needs a private network. The documented Kimi K2.7 Code setup uses eight H200 GPUs per server.

## Python API

With Python 3.13 or newer, [install the bindings](infire-py/README.md), then:

```python
import infire

llm = infire.LLM.load(model_path="/path/to/model")
response = llm.chat(
    "Explain RoPE in one sentence.",
    infire.SamplingParams(max_tokens=80),
)
print(response.text)
```

The Python API takes raw text; it doesn't apply a chat template. For streaming text a token at a time with `generate()` and `poll()`, see the [Python API reference](docs/PYTHON_API.md).

## License

Infire is licensed under Apache 2.0. See [LICENSE](LICENSE) and the [third-party notices](THIRD_PARTY_NOTICES.md).
