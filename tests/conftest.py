"""Shared test configuration."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def deterministic_seed():
    torch.manual_seed(1234)
    yield


@pytest.fixture
def mock_model():
    from dynamic_moe_system.test_pipeline import MockMoEModel

    return MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)


@pytest.fixture
def mock_tokenizer():
    from dynamic_moe_system.test_pipeline import MockTokenizer

    return MockTokenizer(vocab_size=128)
