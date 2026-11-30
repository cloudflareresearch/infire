# Developing Infire

## Prerequisites

Use a CUDA-capable GPU, CUDA toolkit and Rust toolchain. The workspace uses
Rust edition 2024 and CUDA 13 bindings. Provide your own supported model
checkpoint; no model weights are included. Python bindings require Python 3.13
or later and maturin.

## Build and run

```bash
cargo build -p infire-server
cargo run -p infire-server --bin infire-server -- --model-path /path/to/model
```

Server listens on `127.0.0.1:3000` by default. Send a request:

```bash
curl http://127.0.0.1:3000 --json '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

For Python builds and examples, see [Python bindings](../infire-py/README.md).
For the optional disaggregated prefill/decode mode, see
[disagg-pd.md](disagg-pd.md).

## Tests

GPU inference tests need a local model. Configure its path before running
model-dependent tests:

```bash
INFIRE_LLAMA_3_TEST_PATH=/path/to/model cargo test -p infire-server
```
