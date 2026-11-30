#!/usr/bin/env python3
"""
Pytest configuration and fixtures for infire tests.
"""

import pytest


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "requires_model: marks tests that require a model to be loaded"
    )
    config.addinivalue_line("markers", "requires_gpu: marks tests that require a GPU")
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


@pytest.fixture(scope="session")
def model_path():
    """Fixture providing the model path from environment or default."""
    import os

    path = os.environ.get("INFIRE_LLAMA_3_TEST_PATH", "/models/Llama-3.1-8B-Instruct/")
    return path


@pytest.fixture(scope="session")
def llm(model_path):
    """Fixture providing a loaded LLM instance.

    This is a session-scoped fixture that loads the model once for all tests.
    Mark tests with @pytest.mark.requires_model to skip if model unavailable.
    """
    import infire

    try:
        return infire.LLM.load(model_path=model_path)
    except RuntimeError as e:
        pytest.skip(f"Could not load model: {e}")
