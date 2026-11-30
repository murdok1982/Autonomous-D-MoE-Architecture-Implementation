# ADVERSARIAL SECURITY AUDIT REPORT

- **Audit Status:** `PASS (0 CRITICAL / 0 HIGH)`
- **Auditor Agent:** `@redteam-auditor`
- **Target Commit / Iteration:** working tree `D-MoE 2.0` (2026-11-30)
- **Summary Counts:**
  - `CRITICAL`: 0 open
  - `HIGH`: 0 open
  - `MEDIUM`: 0 open
  - `LOW`: 2 accepted/documented

> **EXIT GATE RULE:** El proyecto NO puede darse por finalizado mientras exista cualquier hallazgo `CRITICAL` o `HIGH` en estado `OPEN`.

---

## 1. ATTACK SURFACE & THREAT MODEL

- **External Entry Points:** CLI arguments (checkpoint paths, dataset paths, mode), optional teacher HTTP API, JSONL/JSON checkpoint files, teacher responses.
- **Authentication Mechanism:** No server. Local trust boundary; optional teacher credentials via `OPENAI_API_KEY` environment variable or injected client.
- **Sensitive Data Assets:** API credentials, checkpoint tensors, experiment metrics, telemetry logs.
- **Trust Boundaries:** CLI user -> local filesystem/checkpoint -> PyTorch/Transformers loader; local system -> external teacher API; external teacher -> gradient training buffer.

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

### 2.1 Injection & Input Validation
- [x] All external structured inputs use Pydantic v2 or explicit dataclass validation (`ExperienceRecord`, `ExperimentRecord`, teacher schemas, dataset loader).
- [x] No SQL/NoSQL/command construction from user input.
- [x] No `eval()`, `exec()`, `new Function()` or shell execution in production paths.

### 2.2 Authentication, Sessions & Access Control
- [x] No authentication surface in a local library; no session/IDOR applicable.
- [x] Teacher credentials are read from environment or injected; never stored in records or logs.
- [x] Path access is restricted by `allowed_roots`, traversal rejection and suffix allow-list.
- [x] Rate limiting implemented for `ProductionTeacher` (`requests_per_minute`).

### 2.3 Secrets, Configuration & HTTP Hardening
- [x] No real secrets in repository. Secret scan only matches deliberate fake fixtures in security tests (`sk-SECRET...`, `sk-abcdef...`).
- [x] `redact_secrets` applied to teacher errors before re-raising/logging.
- [x] Remote code execution disabled: `trust_remote_code=False` and `local_files_only=True` defaults.
- [x] Error messages do not expose stack traces to external users (CLI prints domain errors).

### 2.4 SSRF, File Handling & Dependencies
- [x] Checkpoint loading prefers safetensors; `torch.load` uses `weights_only=True`.
- [x] Path traversal (`..`) and paths outside allowed roots are rejected.
- [x] File suffixes are allow-listed for single-file checkpoints.
- [x] Dependency audit executed with `pip-audit`; see §4.

---

## 3. VULNERABILITY FINDINGS LOG

### [VULN-001] Silent synthetic fallback in production teacher
- **Severity:** `HIGH`
- **Category:** Integrity / Misrepresentation
- **Location:** `dynamic_moe_system/teacher_distiller.py` (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** A user configures `mock_mode=False` without an API key; the client silently generated mock answers and downstream reports could present them as frontier responses.
- **Required Remediation:** Split `MockTeacher`/`ProductionTeacher`; raise `TeacherConfigurationError` without credentials; raise `TeacherUnavailableError` after retries; never fall back to synthetic content.
- **Verification Proof:** `tests/unit/test_teachers.py::test_production_teacher_requires_credentials`, `::test_production_teacher_does_not_fall_back_to_synthetic`.

### [VULN-002] Unsafe path handling for checkpoints
- **Severity:** `HIGH`
- **Category:** Path Traversal / Arbitrary File Access
- **Location:** loader/checkpoint paths (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** `../../etc/passwd` or an absolute path outside the configured checkpoint root could be passed to model loaders.
- **Required Remediation:** `resolve_under_root`, `validate_checkpoint_path`, allowed roots, suffix allow-list, `local_files_only`.
- **Verification Proof:** `tests/security/test_checkpoint_security.py::test_path_traversal_is_rejected`, `::test_outside_allowed_root_is_rejected`, `::test_loader_rejects_checkpoint_outside_allowed_root`.

### [VULN-003] Arbitrary pickle execution via `torch.load`
- **Severity:** `HIGH`
- **Category:** Insecure Deserialization
- **Location:** fallback checkpoint loading (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** A malicious `.pt` file executes code during deserialization.
- **Required Remediation:** Use safetensors for weights and `torch.load(..., weights_only=True)`; wrap failures in `CheckpointIntegrityError`.
- **Verification Proof:** `tests/security/test_checkpoint_security.py::test_safe_torch_load_rejects_arbitrary_pickles`.

### [VULN-004] Exact-integrity bypass via float32 casting
- **Severity:** `HIGH`
- **Category:** Integrity / Scientific Misrepresentation
- **Location:** `compute_base_parameter_hash` (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** bf16/fp16 bit changes were invisible after casting to float32, allowing undetected base-parameter drift.
- **Required Remediation:** Hash name, shape, dtype and original bytes; structural base selection independent of `requires_grad`.
- **Verification Proof:** `tests/unit/test_integrity.py::test_bfloat16_bit_flip_is_detected`, `::test_one_bit_change_is_detected`.

### [VULN-005] Partial multi-layer surgery leaves inconsistent model
- **Severity:** `HIGH`
- **Category:** Availability / State Corruption
- **Location:** `add_expert_all_layers`, `remove_expert_all_layers` (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** A failure in layer k leaves earlier layers expanded and later layers unchanged; checkpointing then persists a corrupt topology.
- **Required Remediation:** Full snapshots, postcondition checks, structural+tensor rollback, `SurgeryError` on partial failure.
- **Verification Proof:** `tests/unit/test_atomic_surgery.py`.

### [VULN-006] Buffer input mutation / non-atomic persistence
- **Severity:** `MEDIUM`
- **Category:** Data Integrity / Concurrency
- **Location:** `ExperienceBuffer.add_samples` (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** Caller dictionaries mutated; concurrent writers could interleave partial JSON lines.
- **Required Remediation:** Copy inputs, content hashes, process lock + file lock, temp-file + `os.replace`, fsync.
- **Verification Proof:** `tests/unit/test_buffer_hardening.py`.

### [VULN-007] Router persistence incompatible with `state_dict`
- **Severity:** `MEDIUM`
- **Category:** Integrity / Availability
- **Location:** `DynamicRouterGate` (pre-fix)
- **Status:** `FIXED` / `VERIFIED`
- **Exploit Scenario:** Saving/loading a dynamic router lost the frozen/trainable split or failed key matching.
- **Required Remediation:** `_load_from_state_dict` split, sidecar metadata, exact weight round-trip.
- **Verification Proof:** `tests/integration/test_router_roundtrip.py`.

### [VULN-008] Test fixtures contain fake API-key-shaped strings
- **Severity:** `LOW`
- **Category:** Secret scanning noise
- **Location:** `tests/unit/test_teachers.py`, `tests/security/test_checkpoint_security.py`
- **Status:** `ACCEPTED` (documented)
- **Exploit Scenario:** None; strings are intentionally invalid fixtures used to verify redaction.
- **Required Remediation:** None required. Keep fixtures clearly fake.
- **Verification Proof:** Secret scan review; no live credential.

### [VULN-009] Metadata/provenance fields are caller-asserted
- **Severity:** `LOW`
- **Category:** Trust / Provenance
- **Location:** `ExperienceBuffer.add_sample` default `validation_method="caller_asserted"`
- **Status:** `ACCEPTED` / documented
- **Exploit Scenario:** A caller can label local data as validated; the method is explicit, and no scientific status is upgraded automatically.
- **Required Remediation:** Document that `caller_asserted` is not human/scientific validation; validation state remains gated separately.
- **Verification Proof:** `tests/unit/test_experience_record.py`.

---

## 4. AUTOMATED SECURITY TOOLING LOG

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | :--- | :--- |
| `pip-audit --path .venv/site-packages` | Dependencies | `0` | No known vulnerabilities; torch CPU local wheel skipped by auditor. |
| Secret scan (`grep -RInE "sk-...|PRIVATE KEY|api_key=..."`) | Entire repo | `0` | Only intentional fake fixtures in tests. |
| `pytest tests/security/` | Security regressions | `0` | 7/7 passed. |
| `ruff check ...` | Source | `0` | No blocking lint findings. |
| `mypy` (typed core) | Typed modules | `0` | No issues in scoped modules. |

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `YES`
- **All `HIGH` findings resolved & verified:** `YES`
- **Ready for Production Delivery:** `CONDITIONAL` — code security gate approved; scientific `PRODUCTION_READY` status is **not** claimed because no real pre-trained model, real held-out corpus, multi-seed benchmark or human review was executed in this environment. See `FINAL_DMOE_2.0_REPORT.md`.
