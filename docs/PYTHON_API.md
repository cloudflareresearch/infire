# Python API Documentation

This document describes the infire Python API for LLM inference.

## Overview

The infire Python API provides a high-level interface for running LLM inference with support for:
- Synchronous and streaming generation
- Raw string prompts
- Configurable sampling parameters
- Sequential request handling via polling

## Architecture

```
Python API -> infire-py Rust bindings -> infire executor
                         |
                         v
                    generate()
                         |
                         +---> Returns GenerationStream
                         |
                         +---> Python polls stream.poll(llm)
                         |        |
                         |        +---> Prefill phase (blocking)
                         |        |
                         |        +---> Generate one token (blocking)
                         |        |
                         |        +---> Return token text
                         |
                         +---> Repeat until done
```

**Characteristics:**
1. **Polling-based streaming**: Python controls the generation loop via `poll()`
2. **Token-by-token**: Each poll generates one token
3. **Single active stream**: Only one generation stream can be polled at a time
4. **Asyncio integration**: Callers can yield between tokens, but cannot interleave streams

## Quick Start

```python
import infire

# Load a model
llm = infire.LLM.load(model_path="/path/to/model")

# Simple synchronous generation
prompt = "Hello, how are you?"
response = llm.chat(prompt)
print(response.text)
```

## API Reference

### LLM Class

The main interface for loading and using language models.

#### `LLM.load()`

```python
@staticmethod
def load(
    model_path: str,
    max_model_len: Optional[int] = None,
    pipeline_parallel_size: Optional[int] = None,
) -> LLM
```

Load a model from the given path.

**Parameters:**
- `model_path`: Path to the model directory containing config.json, weights, etc.
- `max_model_len`: Maximum sequence length (defaults to model's max_position_embeddings)
- `pipeline_parallel_size`: Pipeline parallelism size for multi-GPU setups

**Returns:** An `LLM` instance ready for generation.

**Example:**
```python
# Load a model
llm = infire.LLM.load(
    model_path="/models/Llama-3.1-8B-Instruct",
    max_model_len=4096,
)
```

#### `LLM.generate()`

```python
def generate(
    self,
    prompt: str,
    sampling_params: Optional[SamplingParams] = None,
) -> GenerationStream
```

Start a streaming generation. Returns a `GenerationStream` handle that can be polled for tokens.

**Parameters:**
- `prompt`: Raw string prompt to generate from
- `sampling_params`: Optional sampling configuration

**Returns:** A `GenerationStream` for polling tokens.

**Example:**
```python
stream = llm.generate(
    prompt="Tell me a story",
    sampling_params=infire.SamplingParams(max_tokens=100, temperature=0.8)
)

# Poll for tokens
while not stream.is_done():
    token = stream.poll(llm)
    if token:
        print(token, end="", flush=True)
```

#### `LLM.chat()`

```python
def chat(
    self,
    prompt: str,
    sampling_params: Optional[SamplingParams] = None,
) -> ChatResponse
```

Generate a complete response synchronously. Convenience method that polls the stream internally.

**Parameters:**
- `prompt`: Raw string prompt
- `sampling_params`: Optional sampling configuration

**Returns:** `ChatResponse` containing generated text and usage statistics.

**Example:**
```python
response = llm.chat(
    prompt="What is Python?",
    sampling_params=infire.SamplingParams(max_tokens=200)
)
print(response.text)
print(f"Tokens: {response.usage.prompt_tokens} prompt, {response.usage.generated_tokens} generated")
```

### GenerationStream Class

A handle to an active generation that can be polled for tokens.

```python
class GenerationStream:
    def poll(self, llm: LLM) -> Optional[str]
    def is_done(self) -> bool
    def usage(self) -> Optional[Usage]
```

#### `GenerationStream.poll()`

Generate the next token. Must be called repeatedly until generation completes.

**Parameters:**
- `llm`: The LLM instance used to create this stream

**Returns:** Token text as string, or `None` if generation is complete.

**Note:** The first call to `poll()` processes the entire prompt (prefill phase) and may take longer than subsequent calls.

**Important Limitation:** Only one GenerationStream can be active at a time. The executor has internal state (batch_queue) that gets corrupted if multiple streams interleave `poll()` calls. This differs from infire-server which uses internal batching. Attempting to poll a different stream while one is active will raise a RuntimeError.

**Context Manager (Recommended):** Use `with` statement for automatic cleanup:
```python
with llm.generate("Tell me a story", params) as stream:
    while not stream.is_done():
        token = stream.poll(llm)
        if token:
            print(token, end="")
# Lock automatically released here
```
Read `stream.usage()` inside `with`; leaving the block calls `close()` and discards usage.

**Manual Cleanup:** If not using context manager, call `stream.close()` when done, especially if breaking early.

**Example:**
```python
stream = llm.generate("Tell me a story", infire.SamplingParams(max_tokens=100))
while not stream.is_done():
    token = stream.poll(llm)
    if token:
        print(token, end="", flush=True)
print()

# Get usage statistics after generation completes
usage = stream.usage()
if usage:
    print(f"Tokens: {usage.prompt_tokens} prompt, {usage.generated_tokens} generated")
```

#### `GenerationStream.is_done()`

Check if generation is complete.

**Returns:** `True` if generation has finished (EOS reached or max_tokens hit), `False` otherwise.

#### `GenerationStream.usage()`

Get usage statistics for the completed generation.

**Returns:** `Usage` object with token counts, or `None` if generation not complete.

### ChatResponse Class

Response from `LLM.chat()` containing generated text and usage statistics.

```python
class ChatResponse:
    text: str   # Complete generated text
    usage: Usage  # Token usage statistics
```

### Usage Class

Token usage statistics for a generation.

```python
class Usage:
    prompt_tokens: int      # Number of tokens in the prompt
    generated_tokens: int   # Number of tokens generated
    cached_tokens: int      # Number of tokens served from cache
```

### SamplingParams Class

Configuration for text generation sampling.

```python
class SamplingParams:
    def __init__(
        self,
        temperature: float = 0.6,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        max_tokens: int = 256,
        presence_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        seed: Optional[int] = None,
    )
```

**Parameters:**
- `temperature`: Sampling temperature (higher = more random). Default: 0.6
- `top_k`: Top-k sampling (None = disabled). Default: None
- `top_p`: Nucleus sampling threshold (None = disabled). Default: None
- `max_tokens`: Maximum tokens to generate. Default: 256
- `presence_penalty`: Penalty for token presence (None = disabled)
- `repetition_penalty`: Penalty for token repetition (None = disabled)
- `frequency_penalty`: Penalty based on token frequency (None = disabled)
- `seed`: Random seed for reproducible generation (None = random)

## Usage Patterns

### Synchronous Generation

Simple blocking generation for single requests:

```python
import infire

llm = infire.LLM.load(model_path="/path/to/model")

prompt = "Tell me a story"
response = llm.chat(prompt, infire.SamplingParams(max_tokens=100))
print(response.text)
```

### Streaming Generation

Stream tokens as they are generated:

```python
import infire

llm = infire.LLM.load(model_path="/path/to/model")

prompt = "Count to 10"
stream = llm.generate(prompt, infire.SamplingParams(max_tokens=50))

while not stream.is_done():
    token = stream.poll(llm)
    if token:
        print(token, end="", flush=True)
print()
```

### Async Streaming

Use with Python's asyncio for cooperative multitasking:

```python
import asyncio
import infire

async def stream_generation(llm, prompt):
    stream = llm.generate(prompt, infire.SamplingParams(max_tokens=100))
    
    while not stream.is_done():
        token = stream.poll(llm)
        if token:
            print(token, end="", flush=True)
        await asyncio.sleep(0)  # Yield to event loop
    
    print()

async def main():
    llm = infire.LLM.load(model_path="/path/to/model")
    
    prompt = "Tell me a story"
    await stream_generation(llm, prompt)

asyncio.run(main())
```

## Design Decisions

### Polling-Based Architecture

The API uses a polling pattern where Python explicitly calls `poll()` to generate each token. This design was chosen over true async/await for several reasons:

1. **Simplicity**: No complex runtime dependencies like `pyo3-asyncio` or Tokio
2. **Control**: Python has full control over when generation happens
3. **Debuggability**: Simple, predictable execution flow
4. **Compatibility**: Works with any Python event loop or framework

### Asyncio Integration

`poll()` blocks until the next token is ready. Callers can yield to the event
loop between polls, but cannot interleave streams on one LLM. Use infire-server
for batched requests.

## Implementation Details

### Rust-Python Bridge

The API is implemented using PyO3, which provides Rust bindings for Python. Key implementation details:

1. **State Management**: Each `GenerationStream` maintains complete generation state.

2. **Prefill Phase**: The first `poll()` call processes all prompt tokens at once using the executor's batch processing.

3. **Token Generation**: Subsequent calls generate one token at a time via the executor's `do_forward()` method.

4. **GIL Handling**: The GIL is released during CUDA operations (`do_forward()`), allowing other Python threads to run.

### GenerationStream State

`GenerationStream` maintains:
- **Prompt tokens**: Remaining tokens to process in prefill phase
- **Position**: Current position in the sequence
- **KV cache**: Allocated cache slot and page mappings
- **Sampling params**: Temperature, top_k, top_p, penalties, etc.
- **Completion flags**: Tracks EOS and prefill completion status

## Limitations

1. **Single-threaded**: Generation streams cannot be transferred between threads (the underlying executor is not Send)
2. **Sequential decoding**: Token generation is sequential; prefill uses batching but decode generates one token per poll
3. **Polling overhead**: Python must actively poll for each token
4. **Memory**: Each stream holds its own KV cache allocation
