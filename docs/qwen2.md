# Experimental Qwen2 support

The initial target is `Qwen/Qwen2.5-0.5B-Instruct`, using its original BF16
Safetensors checkpoint. GPU validation passed on a RunPod H100 NVL with CUDA
13.2. The bias kernel, two-request generation with CUDA graphs disabled and
enabled, and HTTP streaming, concurrency, and token-limit checks passed.

Greedy prompt and completion token IDs matched Transformers 4.46.3 / PyTorch
2.8.0+cu129 exactly for one-token and seven-token answers. The tested checkpoint
revision was `7ae557604adf67be50417f59c2c2f167def9a775`.
The existing Llama 3.1 haystack regression also passed at all three needle
positions, returning both `314` and `Ivan`, using the BF16 checkpoint from
`unsloth/Meta-Llama-3.1-8B-Instruct`.

Qwen2 reuses Infire's Llama-style decoder, full grouped-query attention,
SwiGLU MLP, and paged KV cache. Its Q/K/V projection biases are loaded, sharded,
and permuted with their corresponding weights, then added before RoPE and
cache writes. Tied output weights use `model.embed_tokens.weight`.

## Run

Provide a local checkpoint directory containing `config.json`, `tokenizer.json`,
the chat template in `tokenizer_config.json` or `chat_template.jinja`, and the
Safetensors weights. Use a CUDA GPU supported by Infire's SM90 kernels, such as
an H100 or H200. Start with one GPU and a small context/concurrency limit:

```bash
INFIRE_TASK_LIMIT=8 INFIRE_MAX_BATCH_TOKENS=512 INFIRE_GRAPH_CAPTURE=0 \
cargo run --release -p infire-server --bin infire-server -- \
  --model-path /path/to/Qwen2.5-0.5B-Instruct \
  --tensor-parallel-size 1 --pipeline-parallel-size 1 --max-model-len 2048
```

```bash
curl http://127.0.0.1:3000/v1/chat/completions --json \
  '{"messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"stream":true}'
```

The server uses the checkpoint's chat template. Plain completion prompts do
not receive an extra beginning-of-sequence token, matching Qwen2 tokenization.

## Validation

CPU tests cover configuration compatibility, tied output weights, Q/K bias
permutation across tensor shards, and chat/completion formatting:

```bash
cargo test -p infire-model-bundle
cargo test -p infire --lib qwen2 -- --test-threads 1
cargo test -p infire-server --lib qwen2 -- --test-threads 1
cargo check -p infire --tests
```

On a CUDA machine, validate the new bias kernel and run the explicitly ignored
model smoke test. The latter exercises two requests, chunked prefill, decode,
and independent cache slots:

```bash
cargo test -p infire --lib add_qkv_bias_preserves_row_padding -- --test-threads 1
INFIRE_QWEN2_TEST_PATH=/path/to/Qwen2.5-0.5B-Instruct INFIRE_GRAPH_CAPTURE=0 \
  cargo test -p infire --test qwen2 -- --ignored --test-threads 1
```

To compare exact token IDs against Transformers, use the reference helper with
a CUDA-enabled PyTorch installation and Transformers 4.46.3:

```bash
python tools/qwen2-reference.py --model-path /path/to/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --output /tmp/qwen2-reference.tokens
INFIRE_QWEN2_TEST_PATH=/path/to/Qwen2.5-0.5B-Instruct \
  INFIRE_QWEN2_REFERENCE_PATH=/tmp/qwen2-reference.tokens \
  cargo test -p infire --release --test qwen2 -- --ignored --nocapture --test-threads 1
```

The reference file contains prompt token IDs on the first line and completion
token IDs, excluding EOS, on the second. Set `INFIRE_QWEN2_QUESTION` and the
helper's `--question` to the same question to exercise longer answers.

For additional checkpoints and configurations, compare prefill/decode logits or greedy
token sequences against Transformers with the same checkpoint and prompt.
Run the existing CUDA and haystack regression checks described in
[`infire/src/cuda/AGENTS.md`](../infire/src/cuda/AGENTS.md), then repeat model
validation with CUDA graphs enabled.

## Scope

The initial implementation accepts BF16, full-attention Qwen2 checkpoints with
unscaled RoPE. Configuration parsing rejects enabled sliding-window attention,
quantized checkpoints, non-BF16 weights, and RoPE scaling. Qwen3, multimodal
Qwen models, tool-call extraction, and disaggregated serving are outside this
integration. Other Qwen2 sizes and parallel configurations need separate
validation.

## Reference sources

- [Qwen2.5-0.5B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)
- [Checkpoint tokenizer and chat template](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)
- [Transformers Qwen2 implementation, v4.46.3](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2/modeling_qwen2.py)

The configuration and chat-template test fixtures were retrieved from the
checkpoint above on 2026-12-17.
