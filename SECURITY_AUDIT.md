# ADVERSARIAL SECURITY AUDIT REPORT — POST-REMEDIATION RE-AUDIT

- **Audit Status:** `PASS` — **0 CRITICAL / 0 HIGH OPEN**
- **Auditor Agent:** `@redteam-auditor`
- **Audit Type:** Full re-audit after remediation (not a delta-only review)
- **Target Commit / Worktree:** `1928991b560e695bab9645e61bee1fbc90328997` + D-MoE 3.0 working tree (115 modified/untracked files; frozen for this iteration)
- **Audit Date:** 2026-11-30 18:44 CET
- **Final suite:** `169 passed, 2 skipped` (CUDA-gated); targeted security/dashboard/runtime: `29 passed`.
- **Scope:** Whole repository (`dynamic_moe_system/`, `benchmarks/`, `experiments/`, `tests/`, `.github/`, packaging, docs)
- **Environment:** Python 3.12.16, `/tmp/opencode/dmoe-venv`, torch 2.15.0+cpu, transformers 5.24.1, pydantic 2.14.4, safetensors 0.8.0, cryptography 50.0.2
- **Prior audit:** `.factory/SECURITY_AUDIT.md` (2026-11-30, FAIL — 2 HIGH). This report supersedes it.

## Summary Counts

| Severity | Open | Accepted | Remediated | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `CRITICAL` | **0** | 0 | 0 | None found. |
| `HIGH` | **0** | 0 | **2** | `VULN-101`, `VULN-102` remediated and verified. |
| `MEDIUM` | **4** | 0 | 0 | `VULN-103`, `VULN-106`, `VULN-119`, `VULN-120`. Non-blocking hardening. |
| `LOW` | **9** | **2** | 0 | Open LOW + accepted residual risks. |
| **Total tracked** | **13** | **2** | **8** | 23 findings tracked across both audits. |

> **EXIT GATE RULE:** The code-security delivery gate is satisfied because there are **0 CRITICAL and 0 HIGH OPEN**. MEDIUM/LOW items remain in the hardening backlog and do not block the code-security sign-off. This approval is **not** a scientific or real-model production validation.

---

## 1. ATTACK SURFACE & THREAT MODEL

### 1.1 Assets
- Model weights, checkpoints, expert artifacts, shard files.
- Artifact manifests, Ed25519 signatures, model-registry approvals/deployment history.
- Teacher API credentials (`OPENAI_API_KEY`) and teacher responses used as training data.
- Experience buffer, experiment registry, audit event log, telemetry, dashboard snapshots.
- Scientific validation state and claims.

### 1.2 Actors
- Local researcher/operator (trusted by design).
- Untrusted checkpoint/dataset/artifact author.
- External teacher API (semi-trusted).
- Local process able to write checkpoint, registry, log or static directories.
- Optional network dashboard client (loopback by default; explicit remote opt-in).

### 1.3 Trust boundaries
```
CLI/user ──► filesystem/checkpoint ──► PyTorch/Transformers
   │                                      │
   ├──► artifact manifest/signature ──────┘
   ├──► model registry ──► promotion/rollback ──► inference plane
   ├──► teacher API ──► response parser ──► experience buffer ──► training
   └──► dashboard HTTP (127.0.0.1 default) ──► JSON snapshot
```

### 1.4 Remediation state of prior assumptions
- **Unsigned artifacts:** now `ok=False` and not promotable by default (`VULN-101` fixed).
- **Rollback:** now uses recorded `previous_version`, rejects rejected/quarantined targets, re-verifies manifest/signature (`VULN-102` fixed).
- **Path confinement:** `load_model(REAL)` and `load_pretrained_moe_model` now fail closed without roots/`DMOE_CHECKPOINT_ROOT` (`VULN-103` partially fixed; manifest policy remains).
- **Human override:** now default-disabled and requires `human_approver` (`VULN-104` partially fixed; identity/evidence trust remains).
- **Runtime rollback leases:** `acquire()` now rejects `ROLLED_BACK`/`ARCHIVED` unconditionally (`VULN-105` fixed).
- **Audit anchor:** tail truncation with intact anchor is detected (`VULN-106` partially fixed; anchor deletion/rewrite and rotation remain).
- **Dashboard:** non-loopback bind refused unless explicit opt-in; realpath and snapshot redaction applied (`VULN-109`, `VULN-116` fixed).

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

### 2.1 OWASP Top 10 (2021)

| Category | Status | Evidence |
| :--- | :--- | :--- |
| **A01 Broken Access Control** | **PASS with residual** | Registry defaults now require signature, `require_manifest=False` raises, rollback checks approval (`model_registry.py:199-249, 307-347`). Residual: caller-asserted evidence (`VULN-104`), config helper footgun (`VULN-121`). |
| **A02 Cryptographic Failures** | **PASS with residual** | Unsigned manifests `ok=False`; signature required by default (`provenance.py:191-215`, `model_registry.py:83-96`). Residual: audit anchor default has no HMAC and can be deleted (`VULN-106`); manifest coverage gap (`VULN-120`). |
| **A03 Injection** | **PASS with caveat** | No SQL/NoSQL/command construction; no `shell=True`; `subprocess.run` uses argument lists. Prometheus labels escaped; metric names still unvalidated (`VULN-123`). Teacher content schema-validated (`VULN-113` accepted). |
| **A04 Insecure Design** | **PASS with residual** | Human override default-disabled; `require_manifest=False` raises. Residual: `SecurityConfig.require_artifact_manifest` not wired into loaders (`VULN-103`); default config helper permits unsigned (`VULN-121`). |
| **A05 Security Misconfiguration** | **PASS** | Dashboard refuses non-loopback without explicit opt-in; CSP/nosniff/X-Frame-Options verified; `POST` 405; traversal 404 (`dashboard/server.py:47-54, 74-102, 132`). |
| **A06 Vulnerable & Outdated Components** | **PASS with residual** | `pip-audit` clean; CI runs `pip-audit`; dependabot added. Residual: GitHub Actions still tag-pinned (`VULN-114`). |
| **A07 Identification & Authentication** | **PASS with residual** | No server auth by design; dashboard default loopback. Explicit `--allow-remote` remains unauthenticated (documented, reverse-proxy required); `human_approver` string is not cryptographic (`VULN-104`). |
| **A08 Software & Data Integrity** | **PASS with residual** | Signed promotion/rollback verified. Residual: manifest coverage/completeness (`VULN-120`), registry JSON has no integrity envelope (`VULN-118`), audit anchor rotation bug (`VULN-119`). |
| **A09 Security Logging & Monitoring** | **PASS with residual** | Redaction now handles dicts in lists; caps applied to events/histograms/logger/proposals. Residual: list-of-list-of-dict redaction gap (`VULN-110`), `_load` unbounded (`VULN-108`), audit anchor false positives (`VULN-119`). |
| **A10 SSRF** | **PASS** | No user-controlled URL fetcher. `ProductionTeacher` uses the OpenAI SDK with a fixed endpoint; no caller-supplied base URL. |

### 2.2 ML Supply Chain

| Control | Status | Evidence |
| :--- | :--- | :--- |
| Safe weight loading | **PASS** | Safetensors preferred; `torch.load(weights_only=True)` (`security/paths.py:119-129`); transformers 5.24.1 defaults `weights_only=True`. |
| Remote code execution disabled | **PASS** | `trust_remote_code=False`, `local_files_only=True` (`loader.py:183-195`, `adapters.py:835-836`). |
| Artifact integrity (hash) | **PASS** | SHA-256 per file + manifest hash (`provenance.py:168-215`). |
| Artifact **authenticity** (signature) | **PASS** | `authentic` only on valid Ed25519; unsigned `ok=False`; registry defaults require signature. |
| Manifest coverage/completeness | **FAIL (MEDIUM)** | Signed empty manifest and unlisted files accepted (`VULN-120`). |
| Dataset provenance/contamination | **PASS** | Split hashing, dedup, contamination rejection (`benchmarks/dataset_registry.py:90-128`). |
| Dependency CVE gate | **PASS with residual** | CI `pip-audit`; dependabot; no lockfile/hashes; actions tag-pinned (`VULN-114`). |
| SBOM | **PASS with caveat** | CycloneDX 1.5, 75 components; no hashes; environment-wide. |
| CI secret scan | **PASS with residual** | Scans `.js/.html/.ts/.jsonl` etc. Residual: `tests/`/audit docs allowlisted by design, >10 MB skipped (`VULN-107`). |
| CI permissions | **PASS** | `permissions: contents: read` in both workflows. |

### 2.3 Model Provenance & Registry

| Control | Status | Evidence |
| :--- | :--- | :--- |
| Synthetic vs real mode | **PASS** | Explicit modes, provenance record, finite/non-zero weights (`loader.py:26-211`). |
| Manifest hash detects tampering | **PASS** | `test_manifest_detects_tampering`. |
| Signature optional but explicit | **PASS** | `signature_algorithm="none"` / `signature_status="unsigned"`; unsigned is integrity-only. |
| Unsigned not promotable by default | **PASS** | `test_unsigned_manifest_is_not_promotable_by_default`; PoC: approve `CANDIDATE`, promote raises. |
| Registry approval requires tests/security evidence | **PARTIAL (LOW)** | Evidence still caller-asserted (`model_registry.py:220-229`, `VULN-104`). |
| Registry rollback preserves approval gate | **PASS** | `test_rollback_cannot_reactivate_rejected_version`; PoC blocked. |
| Promotion policy requires signature | **PASS** | `PromotionPolicy.require_signature=True` default (`policies.py:72`). |
| Human override authenticated | **PARTIAL (LOW)** | Override default-off; `human_approver` is an unauthenticated string when enabled (`policies.py:168-183`, `VULN-104`). |
| Config helper matches strict defaults | **FAIL (LOW)** | `from_security_config(default SecurityConfig())` enables unsigned because `signature_algorithm="none"` (`VULN-121`). |

### 2.4 Runtime & Concurrency

| Control | Status | Evidence |
| :--- | :--- | :--- |
| Atomic promotion | **PASS** | Single pointer swap under `RLock`/`Condition`; fingerprint re-check (`inference.py:223-265`). |
| In-flight leases survive promotion | **PASS** | `_Lease` holds version reference; release/drain (`inference.py:85-200`). |
| Rollback isolates retired model | **PASS** | `acquire()` rejects `ROLLED_BACK`/`ARCHIVED` regardless of leases (`inference.py:178-200`); PoC confirmed. |
| Candidate isolation | **PASS** | `copy.deepcopy(active.model)` (`runtime/controller.py:74-83`). |
| Memory eviction respects leases | **PASS** | `_select_victim` excludes leased entries; `_evict_entry` raises (`runtime/memory.py:204-261`). |
| Deadlock / lock ordering | **PASS (review)** | `RLock` + `Condition`; no foreign lock nesting; `drain()` bounded. |
| ThreadingHTTPServer | **PASS with caveat** | Read-only, POST 405, loopback default; no auth/rate-limit for explicit remote opt-in. |
| Distributed smoke | **PASS** | `mp.spawn`, no `shell=True`; 2-process gloo smoke in CI. |
| Distributed object collectives | **ACCEPTED (LOW)** | `all_gather_object` uses pickle; single-host only (`VULN-117`). |

### 2.5 Secrets, Configuration & HTTP Hardening

| Control | Status | Evidence |
| :--- | :--- | :--- |
| No real secrets in repo | **PASS** | `scan_secrets(".")`: 0 findings; grep matches only intentional fake fixtures in tests. |
| Secret redaction | **PASS with residual** | `redact_secrets` on teacher errors; `redact_mapping` handles dicts in lists. Residual list-of-list-of-dict (`VULN-110`). |
| Security headers | **PASS** | CSP, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `no-store`; verified live. |
| POST disabled | **PASS** | 405 (`server.py:132-133`); verified live. |
| Dashboard traversal | **PASS** | realpath + prefix check (`server.py:88-102`); literal/encoded traversal 404. |
| XSS via snapshot | **PASS** | `app.js` uses `textContent`/`createTextNode`; no `innerHTML`; CSP `script-src 'self'`. |
| Local bind | **PASS** | Non-loopback refused unless `allow_non_loopback`/`--allow-remote` (`server.py:47-54`, `cli.py:46-49`). |
| Config strictness | **PASS** | Pydantic v2 `extra="forbid"`, `validate_assignment`, range/cross-field validators (`config.py:26-343`). |
| SecurityConfig fully wired | **PARTIAL (MEDIUM)** | Path roots now enforced via arg/env; `require_artifact_manifest`, `prefer_safetensors`, `signature_algorithm` still not used by loaders (`VULN-103`). |

---

## 3. FINDINGS LOG

### 3.1 Prior findings — current status

| ID | Prior severity | Current status | Severity now | Evidence / residual |
| :--- | :--- | :--- | :--- | :--- |
| **VULN-101** | HIGH | **REMEDIATED** | — | `verify_manifest`: `ok=False, integrity=True, authentic=False, status=unsigned`; unsigned `approve` -> `CANDIDATE`; `promote` raises. Test `test_unsigned_manifest_is_not_promotable_by_default`. Residual semantics: `manifest_verified=True` for integrity-only (`VULN-122`); config helper footgun (`VULN-121`). |
| **VULN-102** | HIGH | **REMEDIATED** | — | Negative approval -> `REJECTED`; `rollback` raises “Target version was rejected/quarantined”; positive rollback restores v1 `ACTIVE`. Test `test_rollback_cannot_reactivate_rejected_version`. |
| **VULN-103** | MEDIUM | **OPEN (partial)** | **MEDIUM** | Path confinement fixed: `load_model` and `load_pretrained_moe_model` raise `UnsafePathError` without roots/env. But `config.security.require_artifact_manifest`, `prefer_safetensors`, `signature_algorithm` are still not consumed by `load_model`; `load_pretrained_moe_model` validates `path` then calls `from_pretrained(path)` discarding the resolved path (TOCTOU). See §3.2. |
| **VULN-104** | MEDIUM | **OPEN (partial)** | **LOW** | `require_manifest=False` now raises; `require_signature=True` and `allow_human_override=False` defaults. Residual: `tests_ok`/`security_ok` still caller-asserted (`model_registry.py:220-229`); `human_approver` is an unauthenticated string when override is explicitly enabled (`policies.py:168-183`). |
| **VULN-105** | MEDIUM | **REMEDIATED** | — | `acquire()` rejects `ROLLED_BACK`/`ARCHIVED` regardless of leases; PoC new lease raises; after release state `ARCHIVED`. |
| **VULN-106** | MEDIUM | **OPEN (partial)** | **MEDIUM** | Tail truncation with intact anchor detected (`test_audit_chain_detects_tail_truncation`). Residual: deleting the anchor file + truncating log returns `(True, [])`; without `DMOE_AUDIT_ANCHOR_KEY`, rewriting anchor to match a truncated log also returns `(True, [])`; live verify uses in-memory events and does not re-read the file. See §3.2. |
| **VULN-107** | MEDIUM | **OPEN (partial)** | **LOW** | Scanner now detects `.js` (`app.js` finding) and scans `.html/.ts/.jsonl` up to 10 MB. Residual: `tests/` and `SECURITY_AUDIT*`/`THREAT_MODEL*` allowlisted by design; >10 MB files skipped (`big.txt` not detected). |
| **VULN-108** | MEDIUM | **OPEN (partial)** | **LOW** | Caps verified: histogram 10/10 with 90 dropped; logger 10/10 with 90 dropped; EventBus in-memory 10/10 with 90 dropped; ProposalStore cap exists. Residual: `EventBus._load` loads the full log without applying `max_events`; `ProposalStore.__init__` loads all proposals; log file grows on disk. |
| **VULN-109** | MEDIUM | **REMEDIATED** | — | `DashboardServer(host="0.0.0.0")` raises `ValueError`; live probe 200/405/404 and CSP intact. Residual accepted: explicit `allow_non_loopback=True`/`--allow-remote` remains unauthenticated by design (reverse proxy required; CLI help says so). |
| **VULN-110** | LOW | **OPEN (partial)** | **LOW** | Dict-in-list redaction fixed: `{'errors':[{'detail':'api_key=***REDACTED***'}]}`. Residual: list-of-list-of-dict not recursed: `{'e':[[{'d':'api_key=sk-...'}]]}` unchanged. |
| **VULN-111** | LOW | **REMEDIATED** | — | Prometheus label escaping fixed; newline/quote injection in labels is escaped. Residual: metric names still unvalidated (`VULN-123`). |
| **VULN-112** | LOW | **REMEDIATED** | — | `ProductionTeacher._rate_limit` now uses `threading.Lock`; window check and append are atomic. |
| **VULN-113** | LOW | **ACCEPTED** | LOW | Teacher content remains schema-validated but not content-filtered; `extra="forbid"` still absent. Accepted residual data-poisoning/prompt-injection risk for semi-trusted teacher. |
| **VULN-114** | LOW | **OPEN (partial)** | **LOW** | CI now runs `pip-audit`; `pip-audit` added to dev extras; dependabot added. Residual: GitHub Actions still tag-pinned (`@v4`, `@v5`), no lockfile/hashes. |
| **VULN-115** | LOW | **REMEDIATED** | — | `ExperimentRegistry` uses thread `RLock` + `fcntl.flock`; 20 concurrent adds -> 20 records, 0 errors. |
| **VULN-116** | LOW | **REMEDIATED** | — | Dashboard static uses `realpath`; snapshot no longer exposes `cwd`/`pid`; 503 hides exception detail (`server.py:88-116`, `snapshot.py:36-47`). |
| **VULN-117** | LOW | **ACCEPTED** | LOW | `all_gather_object` pickle remains; only single-host smoke tested; multi-node out of scope. |
| **VULN-118** | LOW | **OPEN (partial)** | **LOW** | Root validation added for model/genome/lifecycle registries (list root -> `RegistryError`/`ValueError`). Residual: no signature/hash integrity envelope; local tamper of `status`/`approvals` still undetected. |

### 3.2 Open MEDIUM findings (non-blocking hardening)

#### VULN-103 — `SecurityConfig` remains partially dead; loader does not enforce manifest policy
- **Severity:** `MEDIUM` (was MEDIUM; path traversal fixed, manifest policy still unenforced)
- **Location:**
  - `dynamic_moe_system/config.py:218-224` — `allowed_checkpoint_roots`, `prefer_safetensors`, `require_artifact_manifest`, `signature_algorithm`
  - `dynamic_moe_system/model_integration/loader.py:157-186` — real-model load validates roots but never calls `verify_manifest`
  - `dynamic_moe_system/adapters.py:834-838` — validates `path` then calls `from_pretrained(path)`, discarding the resolved path
- **Evidence:** `load_model`/`load_pretrained_moe_model` now raise without roots/env (fixed); however, `grep` shows `require_artifact_manifest`/`signature_algorithm`/`prefer_safetensors` still only in `config.py`. A real checkpoint directory can be loaded without any manifest even though `SecurityConfig.require_artifact_manifest=True`.
- **Impact:** An operator who relies on `SecurityConfig` to require a manifest/signature gets no enforcement on direct loader calls. Path traversal is fixed; the remaining issue is a declared integrity policy that is not applied.
- **Remediation:** Wire `SecurityConfig` into `load_model`/orchestrator; call `verify_manifest` before loading when `require_artifact_manifest`; use the resolved `checkpoint` path in `load_pretrained_moe_model`; add tests for config-driven manifest enforcement.
- **Verification:** `SecurityConfig(require_artifact_manifest=True)` + directory without manifest -> `CheckpointIntegrityError`; with valid signed manifest -> load succeeds.
- **Status:** `OPEN` (MEDIUM)

#### VULN-106 — Audit anchor can be deleted or rewritten; live verification does not re-read the log
- **Severity:** `MEDIUM` (was MEDIUM; naive tail truncation fixed)
- **Location:**
  - `dynamic_moe_system/core/events.py:199-224` — anchor written from in-memory `count`/`first_hash`/`head_hash`
  - `dynamic_moe_system/core/events.py:226-269` — `verify_chain`; anchor checked only if present
  - `dynamic_moe_system/core/events.py:124-133` — `_load` reads log without verifying anchor
- **Evidence (executed PoC):**
  ```
  intact: (True, [])
  truncated: (False, ['anchor count mismatch ...', 'anchor head mismatch'])
  anchor deleted + truncated: (True, [])
  live verify after external truncation: (True, [])
  ```
  With `anchor_secret`, deleting `.anchor` + truncating also returns `(True, [])` because a missing anchor is not an error. Without `DMOE_AUDIT_ANCHOR_KEY`, rewriting the anchor to match a truncated log also passes.
- **Impact:** A local actor with write access to the log directory can truncate/rewrite the audit trail by deleting the anchor or rewriting it (no HMAC by default). A live process does not notice external truncation until restart, and even then the anchor can be removed. Audit non-repudiation remains incomplete.
- **Remediation:** Require the anchor to exist when `anchor_path` is configured (fail closed); require HMAC in production; sign the anchor/head with Ed25519 or an external notary; on `verify_chain`, re-read the persisted log and compare count/head; add an `anchor_missing` error and tests for anchor deletion.
- **Verification:** Delete anchor -> verification fails; rewrite anchor without secret -> fails; live external truncation -> fails.
- **Status:** `OPEN` (MEDIUM)

#### VULN-119 — `EventBus.max_events` trimming desynchronizes the anchor from the persisted log
- **Severity:** `MEDIUM` (new regression from the audit-anchor/max-events fix)
- **Location:**
  - `dynamic_moe_system/core/events.py:173-183` — trims in-memory events, then `_write_anchor()`
  - `dynamic_moe_system/core/events.py:199-224` — anchor `count=len(self._events)` and `first_hash=self._events[0]`
  - `dynamic_moe_system/core/events.py:124-133` — `_load()` loads the full log without trimming
  - `dynamic_moe_system/core/events.py:251-257` — count/first-hash comparison
- **Evidence (executed PoC with `max_events=10`):**
  ```
  live len 10 dropped 90 anchor count 10
  reload len 100 anchor count 10
  verify after reload (False, ['anchor count mismatch (log truncated or extended)', 'anchor first hash mismatch'])
  ```
- **Impact:** After the in-memory cap is reached, every restart reports the audit chain as tampered even though no tampering occurred. Operators may disable/ignore audit verification. `_load()` also bypasses `max_events`, so a large log still loads unbounded into memory at startup.
- **Remediation:** Anchor the **persisted** log (total lines, first persisted hash, rotation generation), not the in-memory window; either rotate the log atomically with a generation/base sequence or trim on load and anchor the trimmed base; keep `dropped` and `persisted_count` separate; add a test that crosses `max_events` and restarts.
- **Verification:** publish >`max_events`, restart -> `verify_chain()` passes; truncate tail -> fails; memory bounded.
- **Status:** `OPEN` (MEDIUM)

#### VULN-120 — Manifest coverage is not enforced: empty or incomplete manifests can promote unlisted files
- **Severity:** `MEDIUM` (HIGH if the registry is exposed to untrusted artifact submission)
- **Location:**
  - `dynamic_moe_system/security/provenance.py:34-46` — `ArtifactManifest.files` has no minimum length
  - `dynamic_moe_system/security/provenance.py:93-128` — caller supplies the file list
  - `dynamic_moe_system/security/provenance.py:168-215` — verifies only listed files
  - `dynamic_moe_system/security/model_registry.py:190-303` — approve/promote trust `verify_manifest`
  - `dynamic_moe_system/model_integration/loader.py:176-196` — loads `config.json` and tokenizer, not necessarily listed
- **Evidence (executed PoC):**
  ```
  empty signed: True True True files 0
  approve: APPROVED
  promote: ACTIVE
  after config tamper: True
  ```
  A signed manifest with zero files is accepted; `config.json` and `weights.safetensors` are unpinned. After approving/promoting, modifying `config.json` still verifies `ok=True`.
- **Impact:** A signature over an empty/incomplete manifest does not protect unlisted files. An attacker with write access to the artifact directory can alter config/tokenizer/weights that the loader reads while the registry still reports integrity/signature valid. No RCE because `trust_remote_code=False`, but model behavior, resource use, or architecture selection can be tampered with.
- **Remediation:** Require `files` non-empty; require a declared critical-file set (`config.json`, all weight shards, tokenizer files) and reject unknown/omitted files; provide a `build_manifest_from_tree(root)` helper that enumerates all files; verify a directory-level Merkle root; add a test that tampering with an unlisted file fails.
- **Verification:** empty manifest -> `ManifestError`; manifest omitting `config.json` -> approve/promote fails; tamper unlisted file -> verification fails.
- **Status:** `OPEN` (MEDIUM)

### 3.3 Open LOW findings

| ID | Location | Evidence | Impact | Remediation | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VULN-104** | `model_registry.py:220-229`; `policies.py:168-183` | `require_manifest=False` raises; defaults strict. Residual: `unit_tests`/`security_high` are caller booleans; `human_approver` is a free string when override enabled. | A caller can claim tests passed or name an approver if override is explicitly enabled. | Verify CI evidence hashes; replace `human_approver` with a signed approval token; keep override default-off. | OPEN (LOW) |
| **VULN-107** | `security/scanner.py:38-45, 48-57` | `app.js` detected; `SECURITY_AUDIT.md` and 11 MB `big.txt` not detected. | CI secret gate can be bypassed by allowlisted paths or very large files. | Remove broad allowlists; inline `pragma: allowlist secret`; stream large files; add gitleaks/trufflehog. | OPEN (LOW) |
| **VULN-108** | `core/events.py:124-133`; `intelligence/agents.py:347-349` | `EventBus(max_events=10)` reloads 100 events; `ProposalStore` loads all proposals. | Startup memory remains unbounded for large persisted files; log file grows on disk. | Apply `max_events` on load; cap proposals on load; add log rotation/retention. | OPEN (LOW) |
| **VULN-110** | `security/paths.py:148-158` | `{'e':[[{'d':'api_key=sk-...'}]]}` unchanged after redaction. | Secret in list-of-list-of-dict log field is not redacted. | Recursively redact arbitrary nested containers. | OPEN (LOW) |
| **VULN-114** | `.github/workflows/ci.yml:21,24,85`; `gpu-tests.yml:17-18` | Pip-audit + dependabot added; actions still `@v4`/`@v5`. | Compromised action tag can enter the build. | Pin actions by full SHA; add lockfile/hashes. | OPEN (LOW) |
| **VULN-118** | `security/model_registry.py:101-123`; `expert_genome/registry.py:30-57`; `lifecycle/__init__.py:78-97` | Root validation added; registry JSON still has no signature/hash envelope. | Local tamper of `status`/`approvals` is undetected. | Sign/hash registry state; verify on load; reject illegal transitions. | OPEN (LOW) |
| **VULN-121** | `config.py:218-224`; `security/model_registry.py:99-110` | `SecurityConfig()` default -> `require_signature=False`, `allow_unsigned=True`; `ed25519` -> strict. | Public config helper silently permits unsigned promotion if wired with defaults. No current production caller; latent. | Default `signature_algorithm="ed25519"` or require explicit `allow_unsigned_artifacts=True`; add a warning/test. | OPEN (LOW) |
| **VULN-122** | `model_registry.py:242`; `dashboard/static/app.js:604-605, 637-638` | Unsigned record has `manifest_verified=True`; dashboard shows “verified” for manifest and “unsigned” for signature. | Operators may read “manifest verified” as authentic. | Rename to `integrity_verified` or display “integrity only” unless `authentic`. | OPEN (LOW) |
| **VULN-123** | `observability/telemetry.py:76-96` | Labels escaped; metric name containing newline/`# TYPE` still injects exposition lines. | Latent Prometheus text injection if metric names become dynamic. | Validate/escape metric names; reject unsafe characters. | OPEN (LOW) |

### 3.4 Accepted LOW residual risks

| ID | Location | Accepted risk |
| :--- | :--- | :--- |
| **VULN-113** | `teachers/schemas.py:12-48`; `teachers/production.py:140-184` | Semi-trusted teacher content is schema-validated but not content-filtered; `extra="forbid"` absent. Data-poisoning/prompt-injection residual accepted for a research distillation pipeline. |
| **VULN-117** | `distributed/process_group.py:54-59`; `distributed/smoke.py:29` | `all_gather_object` uses pickle; only single-host smoke tested. Multi-node threat is out of scope; no rank authentication. |

### 3.5 Remediated findings — verification evidence

| ID | Location | Fix evidence |
| :--- | :--- | :--- |
| **VULN-101** | `security/provenance.py:191-215`; `security/model_registry.py:83-96,190-249` | Unsigned manifest: `ok=False`, `integrity=True`, `authentic=False`, `signature_status=unsigned`; `approve` -> `CANDIDATE`; `promote` raises “Model has no successful approval”. Test: `tests/security/test_provenance_registry.py::test_unsigned_manifest_is_not_promotable_by_default`. |
| **VULN-102** | `security/model_registry.py:307-347` | Negative approval -> `REJECTED`; `rollback` raises “Target version was rejected/quarantined”; positive rollback restores the recorded previous version. Test: `::test_rollback_cannot_reactivate_rejected_version`. |
| **VULN-105** | `runtime/inference.py:178-200,267-291` | `acquire()` rejects `ROLLED_BACK`/`ARCHIVED` regardless of lease count; PoC new lease raises; after release state becomes `ARCHIVED`. |
| **VULN-109** | `dashboard/server.py:47-54,74-133`; `cli.py:46-49` | `DashboardServer(host="0.0.0.0")` raises `ValueError`; live probe: `/` 200, CSP present, `/api/snapshot` POST 405, traversal 404. Test: `test_dashboard_refuses_non_loopback_without_explicit_opt_in`. |
| **VULN-111** | `observability/telemetry.py:25-32` | Prometheus label values escape `\`, `"`, newline; injection payload rendered escaped in exposition. |
| **VULN-112** | `teachers/production.py:68-96` | `ProductionTeacher._rate_limit` guards the deque with `threading.Lock`; window check/append atomic. |
| **VULN-115** | `benchmarks/experiment_registry.py:57-121` | `ExperimentRegistry` thread + `fcntl` lock; 20 concurrent adds -> 20 records, 0 errors. |
| **VULN-116** | `dashboard/server.py:88-116`; `observability/snapshot.py:36-47` | Dashboard uses `realpath` for static paths; snapshot has no `cwd`/`pid`; 503 response is generic; symlink/prefix check. |

---

## 4. AUTOMATED SECURITY TOOLING LOG

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | :--- | :--- |
| `pytest tests/security tests/unit/test_observability_dashboard.py tests/integration/test_zero_downtime_runtime.py -q` | Security/dashboard/runtime | `0` | **29 passed**. |
| `pytest tests/ -q` | Full suite | `0` | **169 passed, 2 skipped** (CUDA-gated). |
| `ruff check dynamic_moe_system benchmarks experiments tests` | Source + tests | `0` | All checks passed. |
| `mypy ... --ignore-missing-imports` | Typed core modules | `0` | **54 source files**, no issues. |
| `pip-audit --path /tmp/opencode/dmoe-venv/lib/python3.12/site-packages --progress-spinner off` | Runtime dependencies | `0` | No known vulnerabilities; `torch`/`dynamic-moe` skipped (local/non-PyPI). |
| `dmoe sbom --output /tmp/opencode/dmoe-sbom-reaudit.json --root .` | Whole repo | `0` | CycloneDX 1.5, **75 components**, 0 secret findings. |
| `scan_secrets(".")` | Whole repo | `0` | 0 findings; tests contain intentional fake fixtures. |
| Dashboard live probe | HTTP handler | `0` | 200/405/404 as expected; CSP/nosniff/X-Frame-Options; no traversal. |
| VULN-101/102 PoCs | Provenance/registry | `0` | Unsigned blocked; negative rollback blocked; positive rollback works. |
| VULN-105 PoC | Runtime leases | `0` | New lease on rolled-back version blocked; archived after release. |
| VULN-106/119 PoCs | Audit anchor | `0` | Truncation detected with anchor; anchor deletion and max-events restart bypass/false-positive reproduced. |
| VULN-120 PoC | Manifest coverage | `0` | Signed empty manifest promoted; unlisted `config.json` tamper still `ok=True`. |
| VULN-121 PoC | Config helper | `0` | Default `SecurityConfig()` -> `require_signature=False`, `allow_unsigned=True`. |
| VULN-107/108/110/111 PoCs | Scanner/caps/redaction/metrics | `0` | Caps enforced; scanner detects JS but not allowlisted/11 MB files; nested list-of-list gap; label escaping works. |

### 4.1 Verification matrix — executed vs code-reviewed

| Finding | Verification performed | Result |
| :--- | :--- | :--- |
| **VULN-101** | Executable PoC + test `test_unsigned_manifest_is_not_promotable_by_default` | Unsigned `ok=False`, approve `CANDIDATE`, promote raises. **Verified.** |
| **VULN-102** | Executable PoC + test `test_rollback_cannot_reactivate_rejected_version` | Negative rollback blocked; positive rollback restores v1. **Verified.** |
| **VULN-103** | Executable PoC for path confinement; code review for `SecurityConfig`/manifest wiring | Loaders raise `UnsafePathError`; manifest policy still not wired. **Path fix verified; residual code-reviewed.** |
| **VULN-104** | Code review + earlier PoC of `require_manifest=False` raising and `human_approver` gate | Defaults strict; evidence/approver identity residual. **Code-reviewed.** |
| **VULN-105** | Executable PoC | New lease on `ROLLED_BACK` raises; after release `ARCHIVED`. **Verified.** |
| **VULN-106** | Executable PoC + `test_audit_chain_detects_tail_truncation` | Tail truncation detected; anchor deletion/rewrite and live re-read gaps reproduced. **Partially verified; residual open.** |
| **VULN-107** | Executable scanner PoC | `app.js` detected; `SECURITY_AUDIT.md` and 11 MB file skipped. **Verified residual.** |
| **VULN-108** | Executable caps PoC + code review of `_load`/`ProposalStore` | Histogram/logger/EventBus caps hold; load paths unbounded. **Partially verified.** |
| **VULN-109** | Executable bind refusal + live HTTP probe | `0.0.0.0` refused; 200/405/404 and CSP verified. **Verified.** |
| **VULN-110** | Executable redaction PoC | Dict-in-list fixed; list-of-list-of-dict still unredacted. **Partially verified.** |
| **VULN-111** | Code review + exposition output inspection | Label `\n`/quote escaping confirmed (`'\\n# TYPE ...'` literal, no actual newline). **Verified by code review/output.** |
| **VULN-112** | Code review | `threading.Lock` wraps the deque/window mutation. **Code-reviewed; no concurrency stress run.** |
| **VULN-113** | Code review | Teacher schemas still lack `extra="forbid"`; content not filtered. **Accepted residual.** |
| **VULN-114** | CI config review | `pip-audit`/dependabot added; actions still tag-pinned. **Code-reviewed.** |
| **VULN-115** | Executable concurrency PoC | 20 concurrent adds -> 20 records. **Verified.** |
| **VULN-116** | Code review + live traversal probe | `realpath`/prefix check; snapshot metadata removed; traversal 404. **Verified.** |
| **VULN-117** | Code review | `all_gather_object` pickle remains; single-host scope. **Accepted residual.** |
| **VULN-118** | Executable root-validation PoC + code review | List root raises `RegistryError`; no integrity envelope. **Partially verified.** |
| **VULN-119** | Executable PoC with `max_events=10` | Reload loads 100 events; anchor count 10 -> false tamper. **Verified.** |
| **VULN-120** | Executable PoC | Signed empty manifest -> approve/promote; unlisted config tamper still `ok=True`. **Verified.** |
| **VULN-121** | Executable PoC | `SecurityConfig()` -> `require_signature=False`, `allow_unsigned=True`. **Verified.** |
| **VULN-122** | Code review | Unsigned record `manifest_verified=True`; dashboard labels “verified”. **Code-reviewed.** |
| **VULN-123** | Executable PoC | Metric name with newline injects exposition; labels escaped. **Verified.** |

> `pip-audit` note: the repository still has no lockfile; `torch==2.15.0+cpu` is a local wheel variant and is skipped by the advisory matcher. Re-run against the exact production wheel at release time.

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `YES` (0 exist)
- **All `HIGH` findings resolved & verified:** `YES` (`VULN-101`, `VULN-102` remediated with tests/PoCs)
- **Open `MEDIUM`:** `4` (`VULN-103`, `VULN-106`, `VULN-119`, `VULN-120`)
- **Open `LOW`:** `9` (`VULN-104`, `VULN-107`, `VULN-108`, `VULN-110`, `VULN-114`, `VULN-118`, `VULN-121`, `VULN-122`, `VULN-123`)
- **Accepted `LOW`:** `2` (`VULN-113`, `VULN-117`)
- **Audit Status:** **`PASS`**
- **Ready for Production Delivery:** **`APPROVED — CODE SECURITY GATE`**

### 5.1 Approval caveat
This approval is for **code security** only. It does **not** claim scientific or operational production readiness. The following evidence is still absent:
- No real pre-trained multi-billion-parameter checkpoint.
- No GPU/CUDA, torch.compile, CUDA graph, NCCL, or live vLLM execution.
- No multi-node distributed run or rank authentication.
- No live external teacher API call or real rate-limit/retry test.
- No long-duration soak, fuzzing, OS sandbox/container escape, side-channel, or adversarial-ML evaluation.
- No HSM/KMS/transparency-log integration for Ed25519 keys or audit anchors.
- No external independent penetration test.

### 5.2 Recommended next actions (non-blocking)
1. **VULN-120 (MEDIUM):** enforce manifest coverage/critical-file sets and reject empty manifests.
2. **VULN-106/119 (MEDIUM):** require anchor presence + HMAC in production; fix rotation/`max_events` anchoring; re-read persisted log in `verify_chain`.
3. **VULN-103 (MEDIUM):** wire `SecurityConfig.require_artifact_manifest`/`signature_algorithm` into `load_model` and `load_pretrained_moe_model`; use the resolved path.
4. **LOW batch:** pin GitHub Actions by SHA; fix list-of-list redaction; cap `EventBus._load`/`ProposalStore` load; add registry integrity envelope; validate Prometheus metric names; clarify `manifest_verified` vs `authentic` in the UI; make `SecurityConfig` default signature policy strict.

### 5.3 Explicitly NOT tested
- GPU/CUDA: 2 tests skipped (`tests/gpu/test_cuda_contract.py`).
- Live vLLM / torch.compile / CUDA graphs.
- Multi-node gloo/NCCL, rank authentication, network partitions.
- Real teacher API / `OPENAI_API_KEY`.
- Real pretrained checkpoint.
- Fuzzing (AFL/libFuzzer/hypothesis/atheris).
- Browser XSS execution (static review + CSP only).
- Long-duration memory/thread leak soak.
- OS sandbox/container escape, side channels, adversarial ML.
- Dependency resolution against production wheels (venv audit only).
- Ed25519 external trust root/HSM/KMS/transparency log.

---

*End of report. Canonical copy: `.factory/SECURITY_AUDIT.md`. `.factory/TASKS.md` was not modified by this auditor.*
