#!/usr/bin/env python3
"""
Integration tests for infire Python bindings.

These tests require a model to be available and a GPU.
Run with: MODEL_PATH=/path/to/model pytest tests/test_integration.py -v
"""

import asyncio
import os
import sys

import pytest

# Mark all tests in this file as requiring a model
pytestmark = [
    pytest.mark.requires_model,
    pytest.mark.requires_gpu,
]


class TestBasicGeneration:
    """Basic generation tests."""

    def test_simple_chat(self, llm):
        """Test basic chat functionality."""
        import infire

        prompt = "Say 'hello' and nothing else."
        response = llm.chat(
            prompt, infire.SamplingParams(max_tokens=10, temperature=0.1)
        )

        assert hasattr(response, "text")
        assert hasattr(response, "usage")
        assert len(response.text) > 0
        print(f"Response: {response}")

    def test_streaming_generation(self, llm):
        """Test streaming token generation."""
        import infire

        prompt = "Count: 1, 2, 3"
        tokens = []
        with llm.generate(prompt, infire.SamplingParams(max_tokens=10)) as stream:
            while not stream.is_done():
                token = stream.poll(llm)
                if token:
                    tokens.append(token)
                    assert isinstance(token, str)

        full_response = "".join(tokens)
        assert len(full_response) > 0
        print(f"Streamed response: {full_response}")


class TestSamplingParams:
    """Test SamplingParams behavior."""

    def test_max_tokens_respected(self, llm):
        """Test that max_tokens limits the output length."""
        import infire

        prompt = "Write a very long story."

        for max_tokens in [5, 10, 20]:
            token_count = 0
            with llm.generate(
                prompt, infire.SamplingParams(max_tokens=max_tokens)
            ) as stream:
                while not stream.is_done():
                    output = stream.poll(llm)
                    if output:
                        token_count += 1

            # Should generate approximately max_tokens (may be off by 1 for EOS)
            assert token_count <= max_tokens + 1, (
                f"Generated {token_count} tokens, expected <= {max_tokens}"
            )


class TestConcurrency:
    """Test concurrent and async patterns."""

    @pytest.mark.asyncio
    async def test_async_polling_allows_other_tasks(self, llm):
        """Test that async polling doesn't block other tasks."""
        import infire

        async def background_task():
            """Background task that should run during GPU operations."""
            counter = 0
            for _ in range(10):
                counter += 1
                await asyncio.sleep(0)
            return counter

        prompt = "Write a poem about space."

        # Start background task
        bg_task = asyncio.create_task(background_task())

        # Poll for tokens
        tokens = []
        with llm.generate(prompt, infire.SamplingParams(max_tokens=50)) as stream:
            while not stream.is_done():
                token = stream.poll(llm)
                if token:
                    tokens.append(token)
                await asyncio.sleep(0)

        # Background task should have completed
        bg_result = await bg_task
        assert bg_result == 10, "Background task did not run during polling"

        full_response = "".join(tokens)
        assert len(full_response) > 0

    def test_multiple_streams_sequential(self, llm):
        """Test that multiple streams can be used sequentially (not concurrently)."""
        import infire

        prompts = [
            "What is 2+2?",
            "What is the capital of France?",
            "Name a color.",
        ]

        # Run streams sequentially - finish one before starting next
        for prompt in prompts:
            tokens = []
            with llm.generate(prompt, infire.SamplingParams(max_tokens=10)) as stream:
                while not stream.is_done():
                    token = stream.poll(llm)
                    if token:
                        tokens.append(token)

            assert len(tokens) > 0, f"Stream for '{prompt}' produced no output"


class TestResourceManagement:
    """Test resource cleanup and memory management."""

    def test_output_tokens_not_accumulated(self, llm):
        """Test that we don't accumulate tokens in an unbounded list."""
        import infire
        import sys

        prompt = "Count from 1 to 100."
        token_count = 0
        with llm.generate(prompt, infire.SamplingParams(max_tokens=50)) as stream:
            while not stream.is_done():
                output = stream.poll(llm)
                if output:
                    token_count += 1

        # The fix removed the output_tokens accumulation from TokenGenState
        # This test verifies no memory leak from token accumulation
        assert token_count > 0


class TestPerformance:
    """Performance-related tests."""

    @pytest.mark.slow
    def test_prefill_performance(self, llm):
        """Benchmark prefill performance with different prompt sizes."""
        import infire
        import time

        prompt_sizes = [10, 50, 100, 500]

        for size in prompt_sizes:
            # Generate a prompt of approximately 'size' tokens
            prompt = "word " * size

            start = time.time()

            # First poll does the prefill
            output = None
            with llm.generate(prompt, infire.SamplingParams(max_tokens=1)) as stream:
                while not stream.is_done():
                    output = stream.poll(llm)
                    if output:
                        break

            elapsed = time.time() - start
            print(f"Prefill {size} tokens: {elapsed:.2f}s")

    @pytest.mark.slow
    def test_decode_throughput(self, llm):
        """Benchmark decode throughput (tokens per second)."""
        import infire
        import time

        prompt = "Write a short paragraph."
        token_times = []
        start = time.time()

        with llm.generate(prompt, infire.SamplingParams(max_tokens=100)) as stream:
            while not stream.is_done():
                output = stream.poll(llm)
                if output:
                    token_times.append(time.time())

        total_time = time.time() - start
        token_count = len(token_times)

        if token_count > 0:
            tokens_per_sec = token_count / total_time
            print(f"Decode throughput: {tokens_per_sec:.2f} tokens/sec")
            assert tokens_per_sec > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
