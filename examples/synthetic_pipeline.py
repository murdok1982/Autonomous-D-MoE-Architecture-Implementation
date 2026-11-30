"""Minimal synthetic end-to-end example.

Run:
    python examples/synthetic_pipeline.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.model_integration import ModelMode, load_model
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.test_pipeline import MockTokenizer


def main() -> None:
    loaded = load_model(
        ModelMode.SYNTHETIC,
        tokenizer=MockTokenizer(vocab_size=128),
    )
    with tempfile.TemporaryDirectory() as tmp:
        config = MoESystemConfig()
        config.buffer.file_path = os.path.join(tmp, "buffer.jsonl")
        config.training.checkpoints_dir = os.path.join(tmp, "checkpoints")
        config.telemetry.json_log_file = os.path.join(tmp, "telemetry.jsonl")
        config.buffer.threshold = 4
        config.training.num_epochs = 1

        system = SelfEvolvingMoESystem(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            config=config,
            teacher_client=FrontierTeacherClient(mock_mode=True),
            buffer_threshold=4,
            mode="synthetic",
        )

        result = system.process_query(
            prompt="How do I optimise a CUDA reduction kernel?",
            user_feedback=None,  # no feedback, not negative feedback
        )
        print("source:", result["source"])
        print("teacher provenance:", result["teacher_provenance"])
        print("training triggered:", result["training_triggered"])
        verdict = system.evaluate_neurogenesis(
            perplexity=result["perplexity"],
            router_entropy=result["router_entropy"],
            evidence_count=2,
            domain="cuda",
        )
        print("neurogenesis verdict:", verdict)


if __name__ == "__main__":
    main()
