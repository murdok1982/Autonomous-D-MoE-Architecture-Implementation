"""Model registry with provenance, approvals and deployment history."""

from __future__ import annotations

import json
import os
import threading
import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dynamic_moe_system.security.provenance import verify_manifest


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ModelStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"
    ARCHIVED = "ARCHIVED"
    ROLLED_BACK = "ROLLED_BACK"


class RegistryError(RuntimeError):
    pass


class ApprovalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approver: str
    approved: bool
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)


class DeploymentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    action: str
    reason: str = ""
    created_at: str = Field(default_factory=utc_now)
    previous_version: str | None = None


class ModelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    version: str
    checkpoint_path: str
    fingerprint: str
    manifest_hash: str | None = None
    config_hash: str | None = None
    dataset_ids: list[str] = Field(default_factory=list)
    training: dict[str, Any] = Field(default_factory=dict)
    evaluations: list[dict[str, Any]] = Field(default_factory=list)
    signature_verified: bool = False
    manifest_verified: bool = False
    status: ModelStatus = ModelStatus.CANDIDATE
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    deployment_history: list[DeploymentRecord] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def approved(self) -> bool:
        return bool(self.approvals) and self.approvals[-1].approved


class ModelRegistry:
    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: str,
        require_signature: bool = True,
        allow_unsigned: bool = False,
    ) -> None:
        self.path = os.path.abspath(os.path.expanduser(path))
        self._lock = threading.RLock()
        self._records: dict[str, ModelRecord] = {}
        # Unsigned artifacts are integrity-checkable but not authentic.  The
        # default promotion gate therefore requires a valid signature.
        self.allow_unsigned = bool(allow_unsigned)
        self.require_signature = bool(require_signature) and not self.allow_unsigned
        self._load()

    @classmethod
    def from_security_config(cls, path: str, config: Any) -> "ModelRegistry":
        """Build a registry from a validated ``SecurityConfig``-like object."""
        signature = getattr(config, "signature_algorithm", "ed25519")
        allow_unsigned = bool(
            getattr(config, "allow_unsigned_artifacts", False) or signature == "none"
        )
        return cls(
            path,
            require_signature=signature == "ed25519",
            allow_unsigned=allow_unsigned,
        )

    def _key(self, model_id: str, version: str) -> str:
        return f"{model_id}@{version}"

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("models", []), list):
            raise RegistryError("Model registry root must be an object with a models list")
        for item in payload.get("models", []):
            if not isinstance(item, dict):
                raise RegistryError("Model registry entry must be an object")
            record = ModelRecord.model_validate(item)
            self._records[self._key(record.model_id, record.version)] = record

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "models": [record.to_dict() for record in self._records.values()],
        }
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.path)

    def register(
        self,
        model_id: str,
        version: str,
        checkpoint_path: str,
        fingerprint: str,
        manifest_hash: str | None = None,
        config_hash: str | None = None,
        dataset_ids: list[str] | None = None,
        training: dict[str, Any] | None = None,
    ) -> ModelRecord:
        if not model_id or not version:
            raise RegistryError("model_id and version are required")
        with self._lock:
            key = self._key(model_id, version)
            if key in self._records:
                raise RegistryError(f"Model version already registered: {key}")
            record = ModelRecord(
                model_id=model_id,
                version=version,
                checkpoint_path=checkpoint_path,
                fingerprint=fingerprint,
                manifest_hash=manifest_hash,
                config_hash=config_hash,
                dataset_ids=list(dataset_ids or []),
                training=dict(training or {}),
            )
            self._records[key] = record
            self._save()
            return record

    def get(self, model_id: str, version: str) -> ModelRecord:
        with self._lock:
            return self._records[self._key(model_id, version)].model_copy(deep=True)

    def list(self, model_id: str | None = None, status: ModelStatus | None = None) -> list[ModelRecord]:
        with self._lock:
            records = list(self._records.values())
        if model_id is not None:
            records = [record for record in records if record.model_id == model_id]
        if status is not None:
            records = [record for record in records if record.status is status]
        return [record.model_copy(deep=True) for record in records]

    def record_evaluation(self, model_id: str, version: str, evaluation: dict[str, Any]) -> ModelRecord:
        with self._lock:
            record = self._records[self._key(model_id, version)]
            record.evaluations.append(dict(evaluation))
            record.updated_at = utc_now()
            self._save()
            return record.model_copy(deep=True)

    def approve(
        self,
        model_id: str,
        version: str,
        approver: str,
        evidence: dict[str, Any],
        require_manifest: bool = True,
        public_key_b64: str | None = None,
    ) -> ModelRecord:
        if not require_manifest:
            raise RegistryError(
                "Manifest verification cannot be disabled at approval time; "
                "use an explicit allow_unsigned policy for development only."
            )
        with self._lock:
            record = self._records[self._key(model_id, version)]
            verification = verify_manifest(
                record.checkpoint_path,
                public_key_b64,
                allow_unsigned=self.allow_unsigned,
            )
            integrity_ok = verification.integrity_ok
            signature_ok = verification.authentic
            # Prevent signature downgrade: once verified as signed, a later
            # unsigned manifest at the same path is rejected.
            if record.signature_verified and not signature_ok:
                integrity_ok = False
            if integrity_ok and record.manifest_hash:
                from dynamic_moe_system.security.provenance import load_manifest

                try:
                    integrity_ok = load_manifest(record.checkpoint_path).manifest_hash == record.manifest_hash
                except Exception:  # noqa: BLE001
                    integrity_ok = False
            tests_ok = bool(evidence.get("unit_tests") and evidence.get("integration_tests"))
            security_ok = int(evidence.get("security_critical", 0)) == 0 and int(
                evidence.get("security_high", 0)
            ) == 0
            signature_policy_ok = signature_ok or (self.allow_unsigned and not self.require_signature)
            approved = integrity_ok and tests_ok and security_ok and signature_policy_ok and bool(evidence)
            record.approvals.append(
                ApprovalRecord(
                    approver=approver,
                    approved=approved,
                    evidence={
                        **evidence,
                        "signature_status": verification.signature_status,
                        "integrity_ok": verification.integrity_ok,
                        "authentic": verification.authentic,
                    },
                )
            )
            record.manifest_verified = bool(integrity_ok)
            record.signature_verified = bool(signature_ok)
            if approved:
                record.status = ModelStatus.APPROVED
            elif not security_ok:
                record.status = ModelStatus.REJECTED
            elif record.status in {ModelStatus.ACTIVE, ModelStatus.DEGRADED}:
                record.status = ModelStatus.DEGRADED
            record.updated_at = utc_now()
            self._save()
            return record.model_copy(deep=True)

    def promote(
        self,
        model_id: str,
        version: str,
        reason: str = "",
        public_key_b64: str | None = None,
    ) -> ModelRecord:
        with self._lock:
            record = self._records[self._key(model_id, version)]
            if not record.approved:
                raise RegistryError("Model has no successful approval")
            if not record.manifest_verified:
                raise RegistryError("Manifest was not verified for this model")
            if self.require_signature and not record.signature_verified:
                raise RegistryError("Signed manifest required by policy")
            verification = verify_manifest(
                record.checkpoint_path,
                public_key_b64,
                allow_unsigned=self.allow_unsigned,
            )
            if not verification.integrity_ok:
                raise RegistryError("Artifact integrity verification failed at promotion")
            if self.require_signature and not verification.authentic:
                raise RegistryError("Artifact signature is not valid at promotion")
            previous = [
                item
                for item in self._records.values()
                if item.model_id == model_id and item.status is ModelStatus.ACTIVE
            ]
            previous_version = previous[0].version if previous else None
            for item in previous:
                item.status = ModelStatus.ROLLED_BACK
                item.deployment_history.append(
                    DeploymentRecord(
                        version=item.version,
                        action="superseded",
                        reason=reason,
                        previous_version=previous_version,
                    )
                )
            record.status = ModelStatus.ACTIVE
            record.deployment_history.append(
                DeploymentRecord(
                    version=version,
                    action="promoted",
                    reason=reason,
                    previous_version=previous_version,
                )
            )
            record.updated_at = utc_now()
            self._save()
            return record.model_copy(deep=True)

    def rollback(
        self,
        model_id: str,
        reason: str = "",
        public_key_b64: str | None = None,
    ) -> ModelRecord:
        with self._lock:
            active = [
                record
                for record in self._records.values()
                if record.model_id == model_id and record.status is ModelStatus.ACTIVE
            ]
            if not active:
                raise RegistryError("No active model to roll back")
            current = active[0]
            previous_version = None
            for deployment in reversed(current.deployment_history):
                if deployment.action == "promoted" and deployment.previous_version:
                    previous_version = deployment.previous_version
                    break
            if not previous_version:
                raise RegistryError("No recorded previous version for rollback")
            target = self._records.get(self._key(model_id, previous_version))
            if target is None:
                raise RegistryError(f"Recorded previous version {previous_version} is missing")
            if target.status in {ModelStatus.REJECTED, ModelStatus.QUARANTINED}:
                raise RegistryError("Target version was rejected/quarantined; fresh approval required")
            if not target.approved:
                raise RegistryError("Target version has no successful approval")
            verification = verify_manifest(
                target.checkpoint_path,
                public_key_b64,
                allow_unsigned=self.allow_unsigned,
            )
            if not verification.integrity_ok:
                raise RegistryError("Target artifact integrity verification failed")
            if self.require_signature and not verification.authentic:
                raise RegistryError("Target artifact signature is not valid")
            current.status = ModelStatus.ROLLED_BACK
            current.deployment_history.append(
                DeploymentRecord(version=current.version, action="rolled_back", reason=reason)
            )
            target.status = ModelStatus.ACTIVE
            target.deployment_history.append(
                DeploymentRecord(
                    version=target.version,
                    action="rollback_restored",
                    reason=reason,
                    previous_version=current.version,
                )
            )
            target.updated_at = utc_now()
            self._save()
            return target.model_copy(deep=True)

    def archive(self, model_id: str, version: str, reason: str = "") -> ModelRecord:
        with self._lock:
            record = self._records[self._key(model_id, version)]
            if record.status is ModelStatus.ACTIVE:
                raise RegistryError("Refusing to archive the active model")
            record.status = ModelStatus.ARCHIVED
            record.deployment_history.append(
                DeploymentRecord(version=version, action="archived", reason=reason)
            )
            self._save()
            return record.model_copy(deep=True)

    def active(self, model_id: str) -> ModelRecord | None:
        with self._lock:
            active = [
                record
                for record in self._records.values()
                if record.model_id == model_id and record.status is ModelStatus.ACTIVE
            ]
        return active[0].model_copy(deep=True) if active else None
