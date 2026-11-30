"""Lightweight supply-chain checks: secret scan, dependency inventory, SBOM."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SECRET_PATTERNS = {
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "generic_bearer": re.compile(r"(?i)authorization:\s*bearer\s+[A-Za-z0-9._\-]{20,}"),
}
_TEXT_SUFFIXES = {
    ".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".txt", ".sh", ".env", ".cfg", ".ini",
    ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".css", ".sql", ".xml", ".dockerfile",
}


@dataclass
class SecretFinding:
    path: str
    line: int
    kind: str
    preview: str

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "line": self.line, "kind": self.kind, "preview": self.preview}


def _is_allowlisted(path: str, line: str) -> bool:
    # Test fixtures are synthetic by design; every other file must be clean or
    # carry an explicit inline allowlist pragma.
    if "tests/" in path.replace(os.sep, "/"):
        return True
    if "SECURITY_AUDIT" in path or "THREAT_MODEL" in path:
        return True
    return "pragma: allowlist secret" in line


def scan_secrets(root: str, max_file_bytes: int = 10_000_000) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    root_path = Path(root)
    for path in root_path.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        if any(part in {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", ".ruff_cache"} for part in path.parts):
            continue
        if path.stat().st_size > max_file_bytes:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            for kind, pattern in _SECRET_PATTERNS.items():
                if pattern.search(line) and not _is_allowlisted(str(path), line):
                    findings.append(
                        SecretFinding(
                            path=str(path.relative_to(root_path)),
                            line=line_number,
                            kind=kind,
                            preview=pattern.sub("***REDACTED***", line.strip())[:160],
                        )
                    )
    return findings


def dependency_inventory() -> list[dict[str, str]]:
    inventory = []
    for distribution in importlib.metadata.distributions():
        metadata = distribution.metadata
        name = metadata["Name"] if "Name" in metadata else None
        if not name:
            continue
        inventory.append(
            {
                "name": name,
                "version": distribution.version,
                "license": (metadata["License"] if "License" in metadata else "") or "",
            }
        )
    return sorted(inventory, key=lambda item: item["name"].casefold())


def generate_sbom(path: str) -> dict[str, Any]:
    components = []
    for item in dependency_inventory():
        components.append(
            {
                "type": "library",
                "name": item["name"],
                "version": item["version"],
                "licenses": [{"license": {"name": item["license"] or "UNKNOWN"}}],
            }
        )
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {"type": "application", "name": "dynamic-moe", "version": "3.0.0"},
        },
        "components": components,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = os.path.abspath(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(sbom, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)
    return sbom


def file_sha256(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
