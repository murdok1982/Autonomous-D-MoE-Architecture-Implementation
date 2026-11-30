# Expert Genome — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Expert identity, metadata, artifacts, lineage, registry, lifecycle evidence.
- **Implementation:** `dynamic_moe_system/expert_genome/{models,artifacts,registry,lineage,manager}.py`
- **Verification:** `pytest tests/unit/test_expert_genome.py -q`
- **Limitations:** No automatic trainer integration; file-based storage; no cross-process locking.

---

## 1. Purpose

The genome is the durable identity of an expert. It survives model versions, mutations, pruning and restarts, and records why the expert exists.

## 2. Schema

`ExpertGenome` (Pydantic, `extra="forbid"`):

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `expert_id` | `str` | Stable id: `expert:<domain>:<index>:<hex>` |
| `parent_ids` | `list[str]` | Lineage parents |
| `generation` | `int >= 0` | Depth in lineage |
| `domain` | `str` | Specialization label |
| `architecture` | `dict` | Layer/expert/router description |
| `specialization` | `dict` | Domain metadata |
| `weights` | `list[ArtifactReference]` | Safetensors artifacts |
| `dataset_provenance` | `dict` | Dataset ids/versions/hashes |
| `mutations` | `list[MutationRecord]` | Applied/reverted changes |
| `evaluation_history` | `list[EvaluationRecord]` | Measured evidence |
| `activation_statistics` | `dict[str, float]` | Usage metrics |
| `routing_statistics` | `dict[str, float]` | Router metrics |
| `computational_cost` | `dict[str, float]` | Cost metrics |
| `compatibility` | `dict` | Architecture constraints |
| `lifecycle_state` | `GenomeState` | Current state |
| `state_history` | `list[dict]` | State transitions |
| `version` | `int >= 1` | Registry revision |
| `created_at`, `updated_at` | ISO UTC | Timestamps |

**Validation:** an expert cannot be its own parent; an expert with parents must have `generation >= 1`.

`ArtifactReference` requires a 64-hex SHA-256, non-negative bytes and a format in `safetensors | pt | manifest`.

`EvaluationRecord` requires dataset id/version, split (`train|validation|test|shadow`), metrics and `passed`.

## 3. Artifact Store

`ExpertArtifactStore`:

- `save_expert(expert_id, adapter, expert_index, metadata)` extracts tensors from every MoE layer, writes `safetensors`, then atomically replaces;
- `verify(reference)` recomputes SHA-256;
- `load(reference)` re-verifies before loading;
- paths are confined to the store root.

**Security:** safetensors avoids pickle execution; hashes are over file bytes.

## 4. Registry

`GenomeRegistry`:

- loads all genomes from a JSON file;
- `register`, `get`, `list(state, domain)`, `put` (revision append), `transition`, `rollback`, `revisions`;
- writes a temp file and `os.replace`;
- keeps `max_revisions` (default 50).

**Limitation:** process-local `RLock`, no file lock. Two processes can lose updates.

## 5. Lineage

`LineageGraph`:

- `add()` rejects unknown parents and cycles;
- `ancestors()`, `descendants()` with depth limit;
- `roots()` and `to_dict()`.

The manager exposes `lineage()` and `children_of()`.

## 6. Manager Gates

`ExpertGenomeManager.transition()`:

- `SHADOW_VALIDATION` requires at least one artifact;
- `APPROVED` and `ACTIVE` require verified artifacts and a passing latest evaluation;
- every transition publishes `GENOME_TRANSITION`.

`record_evaluation()` appends an `EvaluationRecord` and bumps the registry revision.

## 7. Example

```python
manager = ExpertGenomeManager(registry, artifacts, events=bus)
genome = manager.register_creation(adapter, expert_index=2, domain="code")
manager.record_evaluation(
    genome.expert_id,
    dataset_id="dmoE-specialized",
    dataset_version="2.0.0",
    metrics={"loss": 1.23},
    passed=True,
    split="validation",
)
manager.transition(genome.expert_id, "APPROVED", reason="holdout passed")
```

## 8. Failure Behavior

| Condition | Result |
| :--- | :--- |
| Artifact missing | `GenomeTransitionError` |
| Hash mismatch | `GenomeTransitionError` |
| No evaluation | `GenomeTransitionError` |
| Latest evaluation failed | `GenomeTransitionError` |
| Illegal transition | `GenomeTransitionError` |
| Cyclic lineage | `LineageError` |
| Unknown parent | `LineageError` |

## 9. Limitations

- No automatic invocation from `AutonomousTrainer`.
- No schema migration for old genome documents.
- No artifact garbage collection.
- No multi-process registry lock.
- Artifact and registry writes are not one transaction.
- The `pt` artifact format is declared but safetensors is the supported default.

## 10. Verification

```bash
pytest tests/unit/test_expert_genome.py -q
```

Observed: all four genome tests pass, including artifact hashing, promotion gating, revision rollback and lineage cycle detection.
