#!/usr/bin/env python3
"""
Async streaming example using context manager pattern.

Usage:
    MODEL_PATH=/path/to/llama-3.1-8b python llama3_1_8b_async_example.py

Note: The stream.poll() call releases the GIL during GPU operations,
allowing other Python threads to run. The stream itself must remain
on the same thread it was created on.

The context manager ensures proper cleanup even if an error occurs.
"""

import asyncio
import os
import infire

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Llama-3.1-8B-Instruct/")


async def async_streaming_example(llm: infire.LLM) -> None:
    """Async streaming with polling pattern using context manager.

    The poll() method releases the GIL during GPU operations,
    allowing other Python threads to run. Use asyncio.sleep(0)
    to yield to the event loop between polls.
    """
    print("=== Async Streaming ===\n")

    # The Python API sends raw text; it does not apply a chat template.
    prompt = "Tell me a short story about a robot."

    with llm.generate(prompt, infire.SamplingParams(max_tokens=300)) as stream:
        while not stream.is_done():
            # poll() releases GIL during GPU operations, allowing other tasks to run
            token = stream.poll(llm)
            if token:
                print(token, end="", flush=True)
            # Yield control to the event loop
            await asyncio.sleep(0)

        usage = stream.usage()

    print("\n[Done] Generation complete!\n")

    if usage:
        print(
            f"Usage: {usage.prompt_tokens} prompt tokens, "
            f"{usage.generated_tokens} generated tokens, "
            f"{usage.cached_tokens} cached tokens"
        )


async def main() -> None:
    print("Loading model...")

    llm = infire.LLM.load(model_path=MODEL_PATH)
    print("Model loaded.\n")

    await async_streaming_example(llm)


if __name__ == "__main__":
    asyncio.run(main())
