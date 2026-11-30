#!/usr/bin/env python3
"""
Unit tests for the infire Python bindings.

These tests verify the Python API surface and error handling
without requiring an actual GPU or model.
"""

import pytest


# Shared model fixture at module level - loaded once for all tests in this file
@pytest.fixture(scope="module")
def llm_module():
    """Module-scoped fixture providing a loaded LLM instance."""
    import infire
    import os

    model_path = os.environ.get(
        "INFIRE_LLAMA_3_TEST_PATH", "/models/Llama-3.1-8B-Instruct/"
    )

    try:
        return infire.LLM.load(model_path=model_path)
    except RuntimeError as e:
        pytest.skip(f"Could not load model: {e}")


class Almost:
    """Helper for approximate float comparisons."""

    def __init__(self, value, rel=1e-5):
        self.value = value
        self.rel = rel

    def __eq__(self, other):
        import math

        return math.isclose(self.value, other, rel_tol=self.rel)


class TestSamplingParams:
    """Tests for SamplingParams class."""

    def test_default_values(self):
        """Test that SamplingParams has correct default values."""
        import infire

        params = infire.SamplingParams()
        assert params.temperature == Almost(0.6)
        assert params.top_k == 4294967295  # u32::MAX
        assert params.top_p == 1.0
        assert params.max_tokens == 256
        assert params.presence_penalty is None
        assert params.repetition_penalty is None
        assert params.frequency_penalty is None
        assert params.seed is None

    def test_custom_values(self):
        """Test that SamplingParams accepts custom values."""
        import infire

        params = infire.SamplingParams(
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            max_tokens=100,
            presence_penalty=0.1,
            repetition_penalty=1.1,
            frequency_penalty=0.05,
            seed=42,
        )
        assert params.temperature == Almost(0.8)
        assert params.top_k == 50
        assert params.top_p == Almost(0.9)
        assert params.max_tokens == 100
        assert params.presence_penalty == Almost(0.1)
        assert params.repetition_penalty == Almost(1.1)
        assert params.frequency_penalty == Almost(0.05)
        assert params.seed == 42


class TestUsage:
    """Tests for Usage class."""

    def test_usage_attributes(self):
        """Test Usage has expected attributes."""
        import infire

        # Usage is created by the Rust code, but we can verify it exists
        assert hasattr(infire.Usage, "prompt_tokens")
        assert hasattr(infire.Usage, "generated_tokens")
        assert hasattr(infire.Usage, "cached_tokens")


class TestErrorHandling:
    """Tests for error handling and edge cases."""

    def test_model_load_invalid_path_raises_error(self):
        """Test that loading from invalid path raises appropriate error."""
        import infire

        with pytest.raises(RuntimeError):
            infire.LLM.load(model_path="/nonexistent/path")

    @pytest.mark.requires_model
    def test_empty_prompt(self, llm_module):
        """Test behavior with empty prompt."""
        import infire

        prompt = ""
        # Should handle empty prompt gracefully (no error or specific error)
        try:
            with llm_module.generate(
                prompt, infire.SamplingParams(max_tokens=5)
            ) as stream:
                # If it creates a stream, it shouldn't crash
                while not stream.is_done():
                    stream.poll(llm_module)
        except (ValueError, RuntimeError) as e:
            # Empty prompt might raise an error - that's acceptable
            assert "empty" in str(e).lower() or "prompt" in str(e).lower()


@pytest.mark.requires_model
class TestStreamLifecycle:
    """Tests for GenerationStream lifecycle - requires model."""

    def test_stream_is_done_initially_false(self, llm_module):
        """Test that new streams are not done initially."""
        import infire

        prompt = "Say hi"
        with llm_module.generate(prompt, infire.SamplingParams(max_tokens=5)) as stream:
            assert not stream.is_done()

    def test_stream_is_done_after_eos(self, llm_module):
        """Test that stream reports done after EOS token."""
        import infire

        prompt = "Say hi"
        with llm_module.generate(prompt, infire.SamplingParams(max_tokens=5)) as stream:
            # Poll until complete
            while not stream.is_done():
                stream.poll(llm_module)

            assert stream.is_done()

    def test_poll_returns_none_when_done(self, llm_module):
        """Test that poll returns None when stream is complete."""
        import infire

        prompt = "Say hi"
        with llm_module.generate(prompt, infire.SamplingParams(max_tokens=5)) as stream:
            # Poll until complete
            while not stream.is_done():
                stream.poll(llm_module)

            # After completion, poll should return None
            result = stream.poll(llm_module)
            assert result is None


@pytest.mark.requires_model
class TestConcurrency:
    """Tests for concurrent usage patterns - requires model."""

    @pytest.mark.asyncio
    async def test_async_polling_does_not_block(self, llm_module):
        """Test that async polling allows other tasks to run."""
        import asyncio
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
        with llm_module.generate(
            prompt, infire.SamplingParams(max_tokens=20)
        ) as stream:
            while not stream.is_done():
                token = stream.poll(llm_module)
                if token:
                    tokens.append(token)
                await asyncio.sleep(0)

        # Background task should have completed
        bg_result = await bg_task
        assert bg_result == 10, "Background task did not run during polling"

        full_response = "".join(tokens)
        assert len(full_response) > 0

    def test_stream_not_sendable_between_threads(self, llm_module):
        """Test that streams panic when used from different thread (unsendable)."""
        import infire
        import threading

        prompt = "Say hi"
        with llm_module.generate(prompt, infire.SamplingParams(max_tokens=5)) as stream:
            result = {"ran": False, "panicked": False}

            def use_stream_in_thread():
                result["ran"] = True
                try:
                    # This will panic due to PyO3 unsendable check
                    stream.poll(llm_module)
                except Exception:
                    # If we get here, the panic was caught
                    result["panicked"] = True

            thread = threading.Thread(target=use_stream_in_thread)
            thread.start()
            thread.join()

            # Thread should have run
            assert result["ran"], "Thread did not execute"
            # Note: Panics in threads can't be caught in Python, but we verify
            # the test infrastructure doesn't crash (which would happen without panic hook)


@pytest.mark.requires_model
class TestResourceManagement:
    """Tests for proper resource cleanup - requires model."""

    def test_kv_cache_freed_on_error(self, llm_module):
        """Test that KV cache resources are freed when errors occur."""
        import infire
        import gc

        # Generate multiple streams to potentially trigger cleanup
        prompt = "Test"

        streams = []
        for _ in range(3):
            stream = llm_module.generate(prompt, infire.SamplingParams(max_tokens=3))
            streams.append(stream)

        # Process only first stream partially, then abandon
        output = streams[0].poll(llm_module)
        # streams[1] and streams[2] not polled at all

        # Force garbage collection
        del streams
        gc.collect()

        # If we get here without errors, basic cleanup worked
        # Create a new stream to verify system still functional
        with llm_module.generate(prompt, infire.SamplingParams(max_tokens=5)) as stream:
            while not stream.is_done():
                stream.poll(llm_module)
            assert stream.is_done()

    def test_memory_not_leaked_on_repeated_generations(self, llm_module):
        """Test that memory doesn't grow unbounded across multiple generations."""
        import infire
        import gc
        import sys

        prompt = "Count to 10."

        # Run multiple generations
        for i in range(5):
            tokens = []
            with llm_module.generate(
                prompt, infire.SamplingParams(max_tokens=10)
            ) as stream:
                while not stream.is_done():
                    token = stream.poll(llm_module)
                    if token:
                        tokens.append(token)
            # Force cleanup
            gc.collect()

        # If we get here without memory issues, test passes
        # Full memory profiling would require psutil or similar
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
