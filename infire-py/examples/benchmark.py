#!/usr/bin/env python3
"""
Benchmark example for infire streaming generation.

Measures:
- Time to first token (TTFT)
- Tokens per second (TPS)
- Per-poll latency

Usage:
    MODEL_PATH=/path/to/llama-3.1-8b python benchmark.py
"""

import infire
import time
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Llama-3.1-8B-Instruct/")


def benchmark_generation():
    print("Loading model...")
    llm = infire.LLM.load(model_path=MODEL_PATH)
    print("Model loaded.\n")

    # The Python API sends raw text; it does not apply a chat template.
    prompt = "Write a short story about a robot learning to paint."

    print("Starting benchmark...")
    print("-" * 60)

    # Benchmark metrics
    ttft = None
    token_times = []
    poll_times = []
    tokens_generated = 0

    overall_start = time.time()

    with llm.generate(prompt, infire.SamplingParams(max_tokens=100)) as stream:
        while not stream.is_done():
            poll_start = time.perf_counter()
            token = stream.poll(llm)
            poll_end = time.perf_counter()

            poll_duration = poll_end - poll_start
            poll_times.append(poll_duration)

            if token:
                now = time.time()

                # Time to first token
                if ttft is None:
                    ttft = now - overall_start
                    print(f"Time to first token: {ttft:.3f}s")

                token_times.append(now)
                tokens_generated += 1

        usage = stream.usage()

    overall_end = time.time()
    total_time = overall_end - overall_start

    # Calculate metrics
    if tokens_generated > 0:
        # Tokens per second (excluding TTFT)
        if len(token_times) > 1:
            generation_time = token_times[-1] - token_times[0]
            tps = (tokens_generated - 1) / generation_time if generation_time > 0 else 0
        else:
            tps = 0

        # Average per-poll latency
        avg_poll_latency = sum(poll_times) / len(poll_times)

        print(f"\nBenchmark Results:")
        print(f"  Time to first token: {ttft:.3f}s")
        print(f"  Tokens generated: {tokens_generated}")
        print(f"  Total time: {total_time:.3f}s")
        print(f"  Tokens/second: {tps:.2f}")
        print(f"  Average poll latency: {avg_poll_latency * 1000:.2f}ms")
        print(f"  Poll calls: {len(poll_times)}")

        # Show latency distribution
        poll_times_ms = [t * 1000 for t in poll_times]
        poll_times_ms.sort()
        print(f"\nLatency Distribution:")
        print(f"  Min: {poll_times_ms[0]:.2f}ms")
        print(f"  P50: {poll_times_ms[len(poll_times_ms) // 2]:.2f}ms")
        print(f"  P99: {poll_times_ms[int(len(poll_times_ms) * 0.99)]:.2f}ms")
        print(f"  Max: {poll_times_ms[-1]:.2f}ms")
    else:
        print("No tokens generated!")

    if usage:
        print(f"\nUsage:")
        print(f"  Prompt tokens: {usage.prompt_tokens}")
        print(f"  Generated tokens: {usage.generated_tokens}")
        print(f"  Cached tokens: {usage.cached_tokens}")


if __name__ == "__main__":
    benchmark_generation()
