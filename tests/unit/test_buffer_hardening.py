"""P0.13: transactional, non-mutating experience buffer."""

from __future__ import annotations

import json
import os
import threading

from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer


def test_add_samples_does_not_mutate_inputs_and_deduplicates():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        buffer = ExperienceBuffer(os.path.join(tmp, "buffer.jsonl"))
        raw = {
            "prompt": "How do I compile a CUDA kernel?",
            "completion": "Use nvcc -O3.",
            "domain": "cuda",
            "teacher": "unit-test",
            "teacher_type": "human",
            "provenance": "local_caller",
            "validation_method": "unit_test",
            "validated": True,
        }
        snapshot = dict(raw)
        assert buffer.add_samples([raw]) == 1
        assert raw == snapshot, "add_samples must not mutate caller dictionaries"
        assert "answer" not in raw

        duplicate = dict(raw)
        duplicate["prompt"] = "  how do i compile a cuda kernel?  "
        assert buffer.add_samples([duplicate]) == 0
        assert buffer.size() == 1


def test_same_pair_different_domain_is_kept_separate():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        buffer = ExperienceBuffer(os.path.join(tmp, "buffer.jsonl"))
        base = {
            "prompt": "Explain memory coalescing.",
            "answer": "Consecutive addresses per warp.",
            "teacher": "unit-test",
            "provenance": "local_caller",
            "validation_method": "unit_test",
            "validated": True,
        }
        assert buffer.add_samples([{**base, "domain": "cuda"}]) == 1
        assert buffer.add_samples([{**base, "domain": "gpu_general"}]) == 1
        assert buffer.size() == 2
        assert len(buffer.get_all(domain="cuda")) == 1
        assert len(buffer.get_all(domain="gpu_general")) == 1


def test_unvalidated_records_are_not_persisted():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        buffer = ExperienceBuffer(os.path.join(tmp, "buffer.jsonl"))
        assert (
            buffer.add_samples(
                [
                    {
                        "prompt": "Unvalidated prompt",
                        "answer": "Unvalidated answer",
                        "validated": False,
                    }
                ]
            )
            == 0
        )
        assert buffer.size() == 0


def test_concurrent_writers_do_not_corrupt_or_duplicate():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "buffer.jsonl")
        buffer = ExperienceBuffer(path)
        errors = []

        def writer(worker: int) -> None:
            try:
                for index in range(10):
                    buffer.add_sample(
                        f"worker {worker} prompt number {index}",
                        f"worker {worker} answer number {index}",
                        domain="concurrency",
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(worker,)) for worker in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        records = buffer.get_all()
        assert len(records) == 40
        assert len({record["prompt"] for record in records}) == 40
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                json.loads(line)


def test_max_samples_is_enforced():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        buffer = ExperienceBuffer(os.path.join(tmp, "buffer.jsonl"), max_samples=3)
        for index in range(6):
            buffer.add_sample(f"Prompt {index} long enough", f"Answer {index} long enough")
        assert buffer.size() == 3
