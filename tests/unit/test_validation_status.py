"""P0.4: validation states cannot overclaim."""

import pytest

from dynamic_moe_system.validation import (
    ValidationClaimError,
    ValidationEvidence,
    ValidationStatus,
    assert_claim,
    maximum_status,
)


def test_synthetic_cannot_be_marked_real_or_benchmark():
    evidence = ValidationEvidence(
        model_mode="synthetic",
        checkpoint_verified=False,
        dataset_provenance="synthetic_generated",
        dataset_versioned_holdout=True,
        unit_tests=True,
        integration_tests=True,
        multiple_seeds=True,
    )
    assert maximum_status(evidence) is ValidationStatus.SYNTHETICALLY_VALIDATED
    assert_claim(ValidationStatus.SYNTHETICALLY_VALIDATED, evidence)
    with pytest.raises(ValidationClaimError):
        assert_claim(ValidationStatus.REAL_MODEL_VALIDATED, evidence)
    with pytest.raises(ValidationClaimError):
        assert_claim(ValidationStatus.BENCHMARK_VALIDATED, evidence)


def test_real_checkpoint_but_no_multi_seed_is_real_model_only():
    evidence = ValidationEvidence(
        model_mode="real_model",
        checkpoint_verified=True,
        tokenizer_compatible=True,
        dataset_versioned_holdout=True,
        unit_tests=True,
        integration_tests=True,
        multiple_seeds=False,
    )
    assert maximum_status(evidence) is ValidationStatus.REAL_MODEL_VALIDATED


def test_benchmark_and_production_require_full_evidence():
    evidence = ValidationEvidence(
        model_mode="real_model",
        checkpoint_verified=True,
        dataset_versioned_holdout=True,
        unit_tests=True,
        integration_tests=True,
        multiple_seeds=True,
        security_clean=False,
    )
    assert maximum_status(evidence) is ValidationStatus.BENCHMARK_VALIDATED
    evidence.security_clean = True
    evidence.human_review = True
    assert maximum_status(evidence) is ValidationStatus.PRODUCTION_READY
