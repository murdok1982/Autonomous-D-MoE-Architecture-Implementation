# Feature Spec: Teacher Separation

## Problem
`FrontierTeacherClient(mock_mode=True)` was the only teacher, and API failures silently fell back to synthetic answers that could be presented as frontier responses.

## Expected Behavior
- `TeacherInterface` defines `distill(failed_query, context)`.
- `MockTeacher` is deterministic, synthetic-only, and labels responses `provenance="mock"`, `is_synthetic=True`.
- `ProductionTeacher` requires credentials (env or injected client), applies timeout, bounded retries, rate limiting, schema/quality validation and secret redaction.
- Production failures raise `TeacherUnavailableError`; they never return synthetic content.
- Every response carries provenance, model, timestamp and validation status.

## Inputs / Outputs
Input: query, optional context. Output: `TeacherDistillationResponse` with `training_pairs`.

## Constraints
- Mock responses must never enter a `real_model` pipeline without explicit override.
- No credentials in logs or experiment records.
- Quality filter rejects evasive/short/low-quality/duplicate pairs.

## Edge Cases
Missing key, SDK missing, timeout, malformed JSON, zero valid pairs, rate limit exceeded.

## Acceptance Criteria
- **AC-04:** mock output is explicitly synthetic.
- **AC-05:** production without credentials raises configuration error.
- **AC-06:** exhausted retries raise `TeacherUnavailableError` without synthetic fallback.
- **AC-07:** successful production output is labelled `production`.

## Tests
`tests/unit/test_teachers.py`, `tests/test_teacher_quality.py`.

## Risks
Structured-output API differences across OpenAI SDK versions; tested with an injected fake client, not against live API.
