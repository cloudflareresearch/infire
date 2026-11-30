# Infire Python API

Python bindings for the infire fast LLM inference engine.

## Documentation

Full API reference: `docs/PYTHON_API.md` at the repository root.

## Building from Source

### Prerequisites

- Python 3.13 or later
- CUDA-capable GPU
- Rust toolchain

### Build

From the repository root, create a Python 3.13 environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install maturin
cd infire-py
maturin develop --release

# Or build a wheel
maturin build --release
```

## Quick Start

```python
import infire

# Load a model
llm = infire.LLM.load(model_path="/path/to/model")

# Simple chat
prompt = "Hello!"
response = llm.chat(prompt)
print(response.text)

# Or stream tokens (context manager for auto-cleanup)
with llm.generate(prompt, infire.SamplingParams(max_tokens=100)) as stream:
    while not stream.is_done():
        token = stream.poll(llm)
        if token:
            print(token, end="", flush=True)
# Lock automatically released here
```

## License

Apache-2.0 - See [LICENSE](LICENSE).
