# User Guide — D-MoE 3.0

This guide covers the supported user workflows. Commands run from the repository root with the environment installed (see `INSTALLATION.md`).

## 1. Validate a configuration

```bash
dmoe config-check configs/routing/adaptive.json
```

Unknown keys fail. Legacy documents without `schema_version` are migrated to schema 3. New 3.0 sections (`runtime`, `memory`, `genome`, `evolution`, `observability`, `distributed`) are added with defaults.

## 2. Run the closed-loop synthetic pipeline

```bash
python examples/synthetic_pipeline.py
python test_pipeline.py
```

This exercises expansion, rollback, router loss, telemetry, consolidation and checkpointing. It is synthetic and must not be presented as a real-model result.

## 3. Train with an independent holdout

```python
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.config import TrainingConfig
from dynamic_moe_system.continual_learning import ContinualLearningEngine

engine = ContinualLearningEngine(model, config.continual)
trainer = AutonomousTrainer(
    model=model,
    tokenizer=tokenizer,
    buffer=buffer,
    training_config=TrainingConfig(require_validation_dataset=True),
    validation_dataset=holdout_rows,     # list[dict] | Dataset | DataLoader
    validation_dataset_id="holdout-v1",
    continual_engine=engine,
    task_loaders={"code": code_loader},
)
result = trainer.train_cycle()
print(result["validation_status"])       # VERIFIED_HOLDOUT
```

Rules:

- Training samples are never reused as validation.
- Overlapping prompt+answer content is blocked as leakage.
- Without a holdout, commit is marked `UNVERIFIED_NO_HOLDOUT`.
- `continual.enable_*` switches control EWC/replay/distillation/LwF/projection.

## 4. Zero-downtime candidate evolution

```python
from dynamic_moe_system.core.policies import PromotionEvidence
from dynamic_moe_system.runtime import InferencePlane, ZeroDowntimeController

plane = InferencePlane(initial_model=model, max_retained_versions=3)
controller = ZeroDowntimeController(plane)

job = controller.train_candidate(train_fn)          # train_fn runs on a deep copy
controller.wait(timeout=600)
controller.shadow(lambda candidate: candidate.generate(prompt), agreement=agreement_fn)

decision = controller.evaluate_and_promote(
    PromotionEvidence(
        baseline_quality=0.81,
        candidate_quality=0.83,
        baseline_loss=2.0,
        candidate_loss=1.95,
        shadow_samples=50,
        shadow_agreement=0.97,
        validation_dataset_id="holdout-v1",
        validation_dataset_holdout=True,
        unit_tests_passed=True,
        integration_tests_passed=True,
        security_critical=0,
        security_high=0,
        artifact_manifest_verified=True,
    )
)
print(decision.status)  # PASS / FAIL
plane.rollback(reason="operator")
```

While the candidate trains, `plane.execute(...)` keeps serving the active version. Promotion is atomic from the runtime's perspective; old requests drain.

## 5. Expert genome and evolution

```python
from dynamic_moe_system.expert_genome import ExpertGenomeManager, GenomeRegistry, ExpertArtifactStore
from dynamic_moe_system.evolution import ExpertMutator, EvolutionEngine

manager = ExpertGenomeManager(GenomeRegistry("./checkpoints/genome.json"), ExpertArtifactStore("./checkpoints/experts"))
genome = manager.register_creation(adapter, new_index, domain="code")

mutator = ExpertMutator(adapter, max_relative_delta=0.05)
result = mutator.mutate(genome.expert_id, new_index, kind="noise", strength=0.01, seed=7)
mutator.revert(result.mutation_id, new_index)
```

Splitting requires activation substructure and a measured gain; pruning requires quarantine cycles. Restoring a pruned expert appends it and records the index change.

## 6. Memory management

```python
from dynamic_moe_system.runtime import ExpertMemoryManager

manager = ExpertMemoryManager("./checkpoints/l3", l1_budget_bytes=512 * 1024 * 1024)
manager.register("expert-3", tensors)
payload = manager.acquire("expert-3")
manager.release("expert-3")
print(manager.metrics())
```

Never evict a leased expert; the manager raises `EvictionError` if you try.

## 7. Benchmarks and experiments

```bash
python -m experiments.protocol_demo --seeds 3
python -m experiments.zero_downtime_demo
python -m benchmarks.run --model mock_moe --limit 4 --output results/test_run.json
```

All outputs carry seed, dataset version, hardware, code version and limitations. Synthetic runs are labelled.

## 8. Dashboard

```python
from dynamic_moe_system.dashboard import DashboardServer
from dynamic_moe_system.observability import build_system_snapshot

snapshot = build_system_snapshot(plane=plane, memory_manager=memory, events=events, metrics=metrics)
server = DashboardServer(lambda: snapshot, host="127.0.0.1", port=8765).start()
# Ctrl+C or server.stop()
```

Or serve an existing snapshot:

```bash
dmoe dashboard --snapshot ./logs/system_snapshot.json
```

The dashboard is read-only and has ten panels. It is not required for headless operation.

## 9. Security and provenance

```bash
dmoe sbom --output artifacts/sbom.json
```

```python
from dynamic_moe_system.security import ModelRegistry, build_manifest, write_manifest, generate_keypair

private, public = generate_keypair()   # requires .[security]
manifest = build_manifest("./model", ["config.json", "model.safetensors"], model_id="my-moe",
                          private_key_b64=private, signer="ci")
write_manifest(manifest, "./model")
```

Approval requires manifest verification, passing tests and zero CRITICAL/HIGH counts. Promotion requires approval. Unsigned artifacts are labelled unsigned.

## 10. Research agents and digital twin

```python
from dynamic_moe_system.intelligence import AutonomousResearchOrchestrator, DigitalTwin, TwinTopology

report = AutonomousResearchOrchestrator("./checkpoints/proposals.json").report(context)
```

Agents only propose experiments. Governance blocks production mutations and flags human-only actions. The digital twin labels output `SIMULATED`/`ESTIMATED`; it never reports simulated quality as measured.

## 11. Reading results honestly

| Label | Meaning |
| :--- | :--- |
| `SYNTHETICALLY_VALIDATED` | Wiring measured on synthetic model/data; no real-model claim |
| `REAL_MODEL_VALIDATED` | Pre-trained checkpoint loaded and fingerprinted; may still lack benchmark scale |
| `BENCHMARK_VALIDATED` | Real checkpoint + held-out versioned data + ≥3 seeds + CI |
| `PRODUCTION_READY` | Requires human review, operational evidence and security sign-off |

Do not upgrade a label without the evidence listed in `dynamic_moe_system/validation.py`.
