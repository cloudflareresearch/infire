#!/usr/bin/env python3
"""
Basic synchronous generation example.

Usage:
    MODEL_PATH=/path/to/llama-3.1-8b python llama3_1_8b_example.py
"""

import os
import infire

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Llama-3.1-8B-Instruct/")


def main() -> None:
    llm = infire.LLM.load(model_path=MODEL_PATH)

    # The Python API sends raw text; it does not apply a chat template.
    prompt = "What is the capital of France?"

    response = llm.chat(prompt, infire.SamplingParams(max_tokens=50))
    print("Response:", response.text)
    print("\nUsage:")
    print(f"  Prompt tokens: {response.usage.prompt_tokens}")
    print(f"  Generated tokens: {response.usage.generated_tokens}")
    print(f"  Cached tokens: {response.usage.cached_tokens}")


if __name__ == "__main__":
    main()
