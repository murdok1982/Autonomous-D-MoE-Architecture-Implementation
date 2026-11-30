"""Production teacher client with explicit failures and provenance."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any

from dynamic_moe_system.security.paths import redact_secrets
from dynamic_moe_system.teachers.base import (
    TeacherConfigurationError,
    TeacherInterface,
    TeacherResponseValidationError,
    TeacherUnavailableError,
)
from dynamic_moe_system.teachers.schemas import (
    QualityFilter,
    TeacherDistillationResponse,
)

try:  # Optional dependency: tests inject a fake client.
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]


SYSTEM_PROMPT = """You are the distillation teacher for a dynamic Mixture-of-Experts system.
Return a structured response containing:
1. A direct, technically precise immediate_answer.
2. A normalised concept_domain identifier.
3. A short rationale_summary (never private chain-of-thought).
4. At least two structured training pairs with prompt, answer, task_type,
   key_facts, verification and quality_score.
Answers must be verifiable and must not claim results that were not measured."""


class ProductionTeacher(TeacherInterface):
    """Real teacher adapter.

    Behaviour on failure is explicit: bounded retries, then
    ``TeacherUnavailableError``.  It never falls back to synthetic content.
    """

    provider = "production"
    is_synthetic = False

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4o",
        timeout: float = 30.0,
        max_retries: int = 2,
        requests_per_minute: int = 60,
        min_quality_score: float = 0.70,
        client: Any | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> None:
        self.model_name = model_name
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.requests_per_minute = max(1, int(requests_per_minute))
        self.min_quality_score = min_quality_score
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._timestamps: deque[float] = deque()
        self._rate_lock = threading.Lock()

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if client is not None:
            self.client = client
            self._api_key_present = True
        else:
            if resolved_key is None:
                raise TeacherConfigurationError(
                    "ProductionTeacher requires OPENAI_API_KEY or an injected client. "
                    "Use MockTeacher explicitly for synthetic runs."
                )
            if OpenAI is None:
                raise TeacherConfigurationError("The optional 'openai' package is not installed.")
            self.client = OpenAI(api_key=resolved_key, timeout=self.timeout)
            self._api_key_present = True

    def _rate_limit(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            window_start = now - 60.0
            while self._timestamps and self._timestamps[0] < window_start:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.requests_per_minute:
                wait = 60.0 - (now - self._timestamps[0]) + 0.01
                if wait > 0:
                    time.sleep(wait)
            self._timestamps.append(time.monotonic())

    def _call_once(self, messages: list[dict]) -> TeacherDistillationResponse:
        self._rate_limit()
        try:
            beta = getattr(self.client, "beta", None)
            if beta is not None and hasattr(beta, "chat"):
                completion = beta.chat.completions.parse(
                    model=self.model_name,
                    messages=messages,
                    response_format=TeacherDistillationResponse,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
            else:
                completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
        except Exception as exc:  # noqa: BLE001 - converted to domain error
            raise TeacherUnavailableError(redact_secrets(f"Teacher API call failed: {exc}")) from exc

        parsed = getattr(completion.choices[0].message, "parsed", None)
        if parsed is None:
            content = getattr(completion.choices[0].message, "content", None)
            if content is None:
                raise TeacherResponseValidationError("Teacher returned no parsed response and no content.")
            try:
                parsed = TeacherDistillationResponse.model_validate_json(content)
            except Exception as exc:  # noqa: BLE001
                raise TeacherResponseValidationError(
                    redact_secrets(f"Teacher JSON failed schema validation: {exc}")
                ) from exc
        if not isinstance(parsed, TeacherDistillationResponse):
            try:
                parsed = TeacherDistillationResponse.model_validate(parsed)
            except Exception as exc:  # noqa: BLE001
                raise TeacherResponseValidationError(
                    redact_secrets(f"Teacher response is not a valid distillation payload: {exc}")
                ) from exc
        return parsed

    def distill(
        self,
        failed_query: str,
        context: str | None = None,
    ) -> TeacherDistillationResponse:
        user_content = f"Query to solve:\n{failed_query}"
        if context:
            user_content += f"\nAdditional context:\n{context}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._call_once(messages)
                pairs = QualityFilter.filter_and_deduplicate(
                    response.training_pairs, min_quality=self.min_quality_score
                )
                if not pairs:
                    raise TeacherResponseValidationError(
                        "Production teacher returned no training pairs that pass the quality filter."
                    )
                response.training_pairs = pairs
                response = response.model_copy(
                    update={
                        "provenance": "production",
                        "is_synthetic": False,
                        "teacher_model": self.model_name,
                        "teacher_type": "production",
                        "validation_status": "schema_and_quality_validated",
                    }
                )
                return response
            except TeacherConfigurationError:
                raise
            except (TeacherUnavailableError, TeacherResponseValidationError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt * 0.1, 2.0))

        raise TeacherUnavailableError(
            redact_secrets(f"Teacher failed after {self.max_retries + 1} attempts: {last_error}")
        )
