"""Build a real (synthetic demo) system snapshot for the dashboard."""

from __future__ import annotations

import json
import os

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.core.events import EventBus
from dynamic_moe_system.expert_genome import ExpertArtifactStore, ExpertGenomeManager, GenomeRegistry
from dynamic_moe_system.observability import MetricRegistry, Tracer, build_system_snapshot
from dynamic_moe_system.runtime import ExpertMemoryManager, InferencePlane
from dynamic_moe_system.test_pipeline import MockMoEModel


def run(output: str = "results/system_snapshot.json") -> dict:
    base = os.path.dirname(os.path.abspath(output))
    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    events = EventBus(os.path.join(base, "demo_events.jsonl"))
    manager = ExpertGenomeManager(
        GenomeRegistry(os.path.join(base, "demo_genomes.json")),
        ExpertArtifactStore(os.path.join(base, "demo_artifacts")),
        events=events,
    )
    genome = manager.register_creation(adapter, 2, "code", specialization={"task": "cuda"})
    manager.record_evaluation(genome.expert_id, "synthetic-holdout", "1", {"loss": 2.4}, passed=True)
    for state in ("CANDIDATE", "APPROVED", "ACTIVE"):
        manager.transition(genome.expert_id, state, "demo")
    plane = InferencePlane(initial_model=model, events=events)
    memory = ExpertMemoryManager(os.path.join(base, "demo_l3"), l1_budget_bytes=512 * 1024)
    memory.register(genome.expert_id, {"w": __import__("torch").zeros(256)})
    memory.acquire(genome.expert_id)
    memory.release(genome.expert_id)
    metrics = MetricRegistry()
    metrics.set("active_experts", 1)
    metrics.set("l1_pressure", memory.pressure())
    metrics.observe("router_entropy", 1.42)
    metrics.observe("routing_latency_ms", 3.1)
    metrics.inc("promotions")
    tracer = Tracer()
    with tracer.span("dashboard_demo", stage="snapshot"):
        pass
    snapshot = build_system_snapshot(
        plane=plane,
        memory_manager=memory,
        genome_manager=manager,
        metrics=metrics,
        events=events,
        experiments=[{"experiment_id": "demo", "seed": 42, "validation_status": "SYNTHETICALLY_VALIDATED"}],
        extra={"traces": tracer.snapshot()},
    )
    os.makedirs(base, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2)
    print(output)
    return snapshot


if __name__ == "__main__":
    run()
