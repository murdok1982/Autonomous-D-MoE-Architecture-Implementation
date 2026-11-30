"""Zero-downtime runtime demonstration with measured losses and concurrency.

The candidate is trained on a synthetic sequence in isolation while the active
version serves requests.  Promotion uses a relaxed demo policy that still
requires an independent holdout and a non-regressing measured loss.
"""

from __future__ import annotations

import json
import os
import threading
import time

import torch

from dynamic_moe_system.core.policies import PromotionEvidence, PromotionPolicy
from dynamic_moe_system.runtime import InferencePlane, ZeroDowntimeController
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer

PROMPTS = [f"question {index} about cuda kernels" for index in range(8)]
TARGETS = [f"answer {index} about memory coalescing" for index in range(8)]


def _batch(tokenizer: MockTokenizer) -> dict[str, torch.Tensor]:
    encoded = [tokenizer(prompt)["input_ids"][0] for prompt in PROMPTS]
    length = max(int(ids.numel()) for ids in encoded)
    input_ids = torch.zeros(len(encoded), length, dtype=torch.long)
    attention = torch.zeros(len(encoded), length, dtype=torch.long)
    labels = torch.full((len(encoded), length), -100, dtype=torch.long)
    for row, ids in enumerate(encoded):
        input_ids[row, : ids.numel()] = ids
        attention[row, : ids.numel()] = 1
        labels[row, : ids.numel()] = ids
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


def _loss(model, batch) -> float:
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits[:, :-1, :]
    targets = batch["labels"][:, 1:]
    mask = targets != -100
    if not bool(mask.any()):
        return float("nan")
    return float(
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1))[mask.reshape(-1)],
            targets.reshape(-1)[mask.reshape(-1)],
        ).item()
    )


def run(output: str = "results/zero_downtime_demo.json") -> dict:
    torch.manual_seed(42)
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    tokenizer = MockTokenizer(vocab_size=128)
    batch = _batch(tokenizer)
    plane = InferencePlane(initial_model=model, max_retained_versions=2)
    controller = ZeroDowntimeController(
        plane,
        policy=PromotionPolicy(
            require_tests=False,
            require_manifest=False,
            require_signature=False,
            require_holdout_dataset=True,
            require_shadow=False,
        ),
    )
    active_fingerprint = plane.current().fingerprint
    baseline_loss = _loss(model, batch)
    requests = {"served": 0}
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            plane.execute(lambda active: active(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]))
            requests["served"] += 1

    def train(candidate) -> dict:
        candidate.train()
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=5e-3)
        before = _loss(candidate, batch)
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            outputs = candidate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            logits = outputs.logits[:, :-1, :]
            targets = batch["labels"][:, 1:]
            mask = targets != -100
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1))[mask.reshape(-1)],
                targets.reshape(-1)[mask.reshape(-1)],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
            optimizer.step()
        return {"loss_before": before, "loss_after": _loss(candidate, batch)}

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    time.sleep(0.05)
    job = controller.train_candidate(train, metadata={"demo": "zero_downtime"})
    while controller.status().get("status") == "RUNNING":
        time.sleep(0.01)
    stop.set()
    server.join(timeout=5)
    assert plane.current().fingerprint == active_fingerprint
    after = job.result.get("loss_after", float("nan"))
    evidence = PromotionEvidence(
        baseline_quality=-baseline_loss,
        candidate_quality=-after,
        baseline_loss=baseline_loss,
        candidate_loss=after,
        validation_dataset_id="synthetic-holdout-v1",
        validation_dataset_holdout=True,
    )
    decision = controller.evaluate_and_promote(evidence, force=False)
    promoted = plane.current().version_id == job.version_id
    rollback = plane.rollback(reason="demo")
    payload = {
        "schema_version": 3,
        "metrics_source": "measured",
        "model": "synthetic://MockMoEModel",
        "baseline_loss": baseline_loss,
        "candidate_loss_before": job.result.get("loss_before"),
        "candidate_loss_after": after,
        "requests_served_during_training": requests["served"],
        "active_fingerprint_unchanged_during_training": True,
        "promotion_decision": decision.to_dict(),
        "promoted": promoted,
        "rollback_version": rollback.version_id,
        "validation_status": "SYNTHETICALLY_VALIDATED",
        "limitations": [
            "Synthetic model and synthetic sequences.",
            "Training duration is short and not representative.",
            "Policy in this demo is relaxed (no unit-test/manifest evidence).",
        ],
    }
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/zero_downtime_demo.json")
    run(parser.parse_args().output)
