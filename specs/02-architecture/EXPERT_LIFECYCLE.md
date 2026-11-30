# Expert Lifecycle — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Expert genome states, transitions, artifact gates and recovery.
- **Implementation:** `dynamic_moe_system/expert_genome/manager.py`, `models.py`, `registry.py`, `evolution/prune.py`
- **Verification:** `pytest tests/unit/test_expert_genome.py -q`; `pytest tests/unit/test_evolution_operations.py -q`
- **Limitations:** The lifecycle is not automatically driven by the trainer; transitions are operator/orchestrator actions.

---

## 1. State Machine

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> TRAINING
    CREATED --> CANDIDATE
    CREATED --> ARCHIVED

    TRAINING --> CANDIDATE
    TRAINING --> DEGRADED
    TRAINING --> ARCHIVED

    CANDIDATE --> SHADOW_VALIDATION
    CANDIDATE --> APPROVED
    CANDIDATE --> TRAINING
    CANDIDATE --> ARCHIVED

    SHADOW_VALIDATION --> APPROVED
    SHADOW_VALIDATION --> DEGRADED
    SHADOW_VALIDATION --> ROLLED_BACK
    SHADOW_VALIDATION --> ARCHIVED

    APPROVED --> ACTIVE
    APPROVED --> ARCHIVED
    APPROVED --> ROLLED_BACK

    ACTIVE --> DEGRADED
    ACTIVE --> ARCHIVED
    ACTIVE --> ROLLED_BACK
    ACTIVE --> SHADOW_VALIDATION

    DEGRADED --> ROLLED_BACK
    DEGRADED --> TRAINING
    DEGRADED --> ARCHIVED

    ARCHIVED --> ROLLED_BACK
    ARCHIVED --> ACTIVE

    ROLLED_BACK --> ARCHIVED
    ROLLED_BACK --> TRAINING
    ROLLED_BACK --> ACTIVE

    ACTIVE --> [*]
```

The transition table is defined in `VALID_GENOME_TRANSITIONS`. Any transition not listed raises `GenomeTransitionError`.

## 2. State Semantics

| State | Meaning | May serve? |
| :--- | :--- | :--- |
| `CREATED` | Genome registered; artifact stored | No |
| `TRAINING` | Candidate is being trained | No |
| `CANDIDATE` | Training finished; awaiting evidence | No |
| `SHADOW_VALIDATION` | Compared against active in shadow | No |
| `APPROVED` | Policy passed; ready to activate | No |
| `ACTIVE` | Serving version | Yes |
| `DEGRADED` | Serving with known quality/health issue | Yes |
| `ARCHIVED` | Retained but not serving | No |
| `ROLLED_BACK` | Reverted from a promoted state | No |

`SERVING_STATES = {ACTIVE, DEGRADED}`.

## 3. Entry: Creation

`ExpertGenomeManager.register_creation()`:

1. Resolves parent generation (`max(parent.generation) + 1`).
2. Saves expert tensors via `ExpertArtifactStore.save_expert()`.
3. Computes layer architecture and expert index.
4. Creates `ExpertGenome` in `CREATED`.
5. Registers atomically in `GenomeRegistry`.
6. Publishes `GENOME_REGISTERED`.

**Gate:** artifact must be readable and hashable.

## 4. Promotion Gates

`_assert_promotable()` requires:

- at least one `ArtifactReference`;
- `artifacts.verify(reference)` returns true for every reference;
- `latest_evaluation()` exists and `passed=True`.

This gate applies to `APPROVED` and `ACTIVE`. `SHADOW_VALIDATION` requires weights but not evaluation.

**Important:** `GenomeState` promotion is separate from `InferencePlane` model promotion. A genome can be `ACTIVE` in the registry while the model version is separately promoted. Both must be coordinated by the orchestrator.

## 5. Exit: Pruning

`ExpertPruner` performs:

1. `ExpertUtilityScorer.score(evidence)`.
2. `QuarantineManager.observe(expert_id, utility, below_threshold)`.
3. If below threshold for `required_cycles` (default 2), `prune()`:
   - capture expert tensors;
   - remove expert from adapter;
   - save archived safetensors under the archive directory;
   - publish `EXPERT_QUARANTINED` / `EXPERT_PRUNED`;
   - return `PruneResult`.
4. If not enough cycles, return `keep` or `quarantine`.

**Protected experts** and **rare-domain experts** are not pruned by utility alone.

## 6. Restore

`ExpertPruner.restore(archived_expert_id, domain)`:

1. Loads archived safetensors.
2. Adds an expert slot at all layers.
3. Restores tensors at the new index.
4. Returns the new index and archiving metadata.
5. Publishes `EXPERT_RESTORED`.

Functional restore is verified in `test_prune_requires_quarantine_and_is_restorable`. Router behavior after reinsertion may differ because the index and gate weights are not bit-identical.

## 7. Mutation Record

Each mutation appends a `MutationRecord` with `mutation_id`, `kind`, `parameters`, `cost`, `result` and `reverted`. `mark_mutation_reverted()` updates the record. This is the audit link between tensor changes and genome history.

## 8. Aborting

| Failure | Result |
| :--- | :--- |
| Artifact missing/corrupt | Promotion blocked |
| Evaluation missing/failed | Promotion blocked |
| Mutation over limit | Restored immediately, `applied=False` |
| Split gain/retention failure | Adapter snapshots rolled back |
| Prune without quarantine | No prune |
| Restore with corrupt archive | Error; no partial insert |

## 9. Concurrency

- The registry uses a process-local lock and atomic replace. It is not multi-process safe.
- Artifact writes use temp files and replace. Concurrent writers to the same expert id are not coordinated.
- The lifecycle should be driven by one orchestrator process.

## 10. Observability

Events emitted: `GENOME_REGISTERED`, `GENOME_TRANSITION`, `EXPERT_MUTATED`, `EXPERT_SPLIT`, `EXPERT_QUARANTINED`, `EXPERT_PRUNED`, `EXPERT_RESTORED`.

Genome snapshots expose counts per state via `to_snapshot()`.

## 11. Verification

```bash
pytest tests/unit/test_expert_genome.py tests/unit/test_evolution_operations.py -q
```

## 12. Limitations

- No automatic lifecycle scheduler; transitions are explicit calls.
- `ARCHIVED → ACTIVE` permits reactivation but does not re-run evaluation.
- No cross-process locking.
- No TTL or automatic garbage collection for archived experts.
- The genome lifecycle and model-version lifecycle are separate state machines and can diverge if not orchestrated.
