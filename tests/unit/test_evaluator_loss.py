"""P0.8/P0.9: token-weighted loss, perplexity and hook cleanup."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from benchmarks.evaluator import MoEEvaluator
from dynamic_moe_system.test_pipeline import MockMoEModel


class CharTokenizer:
    pad_token_id = 0
    vocab_size = 128

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = [max(2, ord(char) % 120 + 2) for char in text]
        return [1] + ids if add_special_tokens else ids

    def __call__(self, text: str, add_special_tokens: bool = True, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }


class _FixedMoEBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(2, 2)
        self.experts = nn.ModuleList([nn.Linear(2, 2)])


class FixedLogitModel(nn.Module):
    def __init__(self, vocab_size: int = 128) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.moe_block = _FixedMoEBlock()

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = _logit_table(self.vocab_size, device=input_ids.device)
        logits = logits.expand(*input_ids.shape, self.vocab_size).clone()

        class Output:
            pass

        output = Output()
        output.logits = logits
        output.loss = None
        return output


def _logit_table(vocab: int = 128, device=None) -> torch.Tensor:
    logits = torch.zeros(vocab, device=device)
    # 'a' -> 99, 'b' -> 100 under CharTokenizer.
    logits[99] = 5.0
    return logits


def _nll(label: int, vocab: int = 128) -> float:
    logits = _logit_table(vocab)
    return float(torch.logsumexp(logits, dim=-1) - logits[label])


def test_loss_and_perplexity_are_token_weighted():
    tokenizer = CharTokenizer()
    model = FixedLogitModel()
    evaluator = MoEEvaluator(model, tokenizer)

    short_target = "aa"
    long_target = "bbbbbbbb"
    samples = [
        {"prompt": "ppppp", "target": short_target},
        {"prompt": "ppppp", "target": long_target},
    ]
    result = evaluator.evaluate_dataset(samples)

    # Target tokens include the separator that is part of the single-pass
    # tokenisation; labels and counts come from the same pipeline.
    from dynamic_moe_system.tokenization import tokenize_prompt_target

    short = tokenize_prompt_target(tokenizer, "ppppp", short_target)
    long = tokenize_prompt_target(tokenizer, "ppppp", long_target)
    short_nll = sum(_nll(token) for token in short.input_ids[short.prompt_token_count :])
    long_nll = sum(_nll(token) for token in long.input_ids[long.prompt_token_count :])
    expected = (short_nll + long_nll) / (short.target_token_count + long.target_token_count)

    assert result["num_target_tokens"] == short.target_token_count + long.target_token_count
    assert abs(result["avg_loss"] - expected) < 1e-4
    assert abs(result["perplexity"] - math.exp(expected)) < 1e-3
    assert result["metrics_source"] == "measured"


def test_short_and_long_samples_are_not_equally_weighted():
    tokenizer = CharTokenizer()
    tokenizer2 = CharTokenizer()
    model = FixedLogitModel()
    evaluator = MoEEvaluator(model, tokenizer)

    samples = [
        {"prompt": "ppppp", "target": "aa"},
        {"prompt": "ppppp", "target": "bbbbbbbbbbbbbbbb"},
    ]
    result = evaluator.evaluate_dataset(samples)
    # Simple mean of per-sample means would be dominated by the short sample;
    # verify the result equals the token-weighted formula, not that mean.
    from dynamic_moe_system.tokenization import tokenize_prompt_target

    a = tokenize_prompt_target(tokenizer2, "ppppp", "aa")
    b = tokenize_prompt_target(tokenizer2, "ppppp", "bbbbbbbbbbbbbbbb")
    nll_a = sum(_nll(t) for t in a.input_ids[a.prompt_token_count :]) / a.target_token_count
    nll_b = sum(_nll(t) for t in b.input_ids[b.prompt_token_count :]) / b.target_token_count
    simple_mean = (nll_a + nll_b) / 2.0
    assert abs(result["avg_loss"] - simple_mean) > 1e-5


def test_empty_target_is_skipped_not_counted():
    tokenizer = CharTokenizer()
    evaluator = MoEEvaluator(FixedLogitModel(), tokenizer)
    result = evaluator.evaluate_dataset(
        [
            {"prompt": "ppppp", "target": ""},
            {"prompt": "ppppp", "target": "aa"},
        ]
    )
    assert result["num_skipped"] == 1
    assert result["num_evaluated"] == 1


def test_hooks_removed_on_exception(monkeypatch):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    tokenizer = CharTokenizer()
    gate = model.layers[0].moe_block.gate
    assert len(gate._forward_hooks) == 0

    def explode(*args, **kwargs):
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(model, "forward", explode)
    evaluator = MoEEvaluator(model, tokenizer)
    try:
        evaluator.evaluate_dataset([{"prompt": "ppppp", "target": "aa"}])
    except RuntimeError:
        pass
    assert len(gate._forward_hooks) == 0
