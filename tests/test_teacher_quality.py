"""
TESTS DE MAESTRO Y CALIDAD: tests/test_teacher_quality.py
Valida el filtrado de calidad, esquematización estructurada y fallback determinista.
"""

import pytest
from pydantic import ValidationError

from dynamic_moe_system.teacher_distiller import (
    FrontierTeacherClient,
    QualityFilter,
    StructuredTrainingPair,
)


def test_quality_filter_rejection():
    # Caso 1: Prompt muy corto es rechazado por el esquema Pydantic
    with pytest.raises(ValidationError):
        StructuredTrainingPair(prompt="hola", answer="Respuesta técnica larga y explicada")

    # Caso 2: Frase de evasión ("no puedo responder")
    p_evasion = StructuredTrainingPair(
        prompt="¿Cómo optimizar memoria?",
        answer="Lo siento, como modelo de lenguaje no puedo responder a eso.",
    )
    is_v2, reason2 = QualityFilter.is_valid_pair(p_evasion)
    assert is_v2 is False
    assert "evasion" in reason2 or "evasión" in reason2

    # Caso 3: Puntuación de calidad baja
    p_low_qual = StructuredTrainingPair(
        prompt="¿Cómo optimizar memoria?",
        answer="Usa más RAM.",
        quality_score=0.40,
    )
    is_v3, reason3 = QualityFilter.is_valid_pair(p_low_qual, min_quality=0.70)
    assert is_v3 is False


def test_teacher_distillation_structured_output():
    teacher = FrontierTeacherClient(mock_mode=True, min_quality_score=0.70)
    response = teacher.distill(failed_query="¿Cómo optimizar un kernel de reducción?")

    assert len(response.immediate_answer) > 10
    assert response.concept_domain.startswith("domain_")
    assert len(response.training_pairs) >= 1

    for pair in response.training_pairs:
        assert isinstance(pair, StructuredTrainingPair)
        assert len(pair.prompt) >= 5
        assert len(pair.answer) >= 5
        assert pair.quality_score >= 0.70
        assert pair.verification != ""
