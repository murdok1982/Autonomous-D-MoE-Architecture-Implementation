# Feature Spec: Correct Evaluation & Loss

## Problem
Prompt masking assumed that separately tokenized prompt IDs are a prefix of jointly tokenized prompt+target IDs. Tokenizers with boundary/special-token differences can silently train/evaluate on the wrong span. Loss was a mean of per-sample means, and PPL was derived incorrectly. Hooks leaked on exceptions.

## Expected Behavior
- Tokenize once; prefer offset mappings, then suffix matching, then a conservative common prefix.
- Mask prompt tokens with `-100`; evaluate only target tokens.
- Compute total NLL with `reduction="sum"` and divide by the number of target tokens.
- `perplexity = exp(weighted_mean_nll)`.
- Skip empty/untokenizable targets and report `num_skipped` + reasons.
- Remove hooks in `finally` even when forward raises.

## Inputs / Outputs
Input: samples `{prompt,target}`. Output: loss, PPL, token counts, router metrics, performance and skip diagnostics.

## Interfaces
`tokenize_prompt_target`, `MoEEvaluator.evaluate_dataset`, `capture_router_outputs`.

## Constraints
- No per-sample mean substitution.
- No hidden omission of failed samples.
- Deterministic hook cleanup.

## Edge Cases
Empty target, target truncated away, all labels ignored, NaN/Inf loss, tokenizer without offsets, exception during forward.

## Acceptance Criteria
- **AC-10:** weighted loss equals sum(NLL)/sum(target tokens); PPL derives from it.
- **AC-11:** hooks are absent after an exception.

## Tests
`tests/unit/test_evaluator_loss.py`.

## Risks
Offset mappings differ by tokenizer; suffix/prefix fallbacks are conservative but may mask a boundary token. Tests cover variable-length targets.
