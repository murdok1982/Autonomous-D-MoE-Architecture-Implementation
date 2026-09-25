"""
MÓDULO: dynamic_moe_system/telemetry.py
DESCRIPCIÓN: Telemetría y observabilidad estructurada con logs en formato JSON Lines.
"""

from typing import Dict, Any, Optional
import os
import time
import json
import uuid


class TelemetryLogger:
    """
    Registrador de telemetría estructurada con soporte JSONL.
    Captura eventos del ciclo de vida (cirugía, entrenamiento, rollback, inferencia, GC).
    """

    def __init__(self, log_file_path: str = "./logs/telemetry.jsonl", run_id: Optional[str] = None) -> None:
        self.log_file_path = os.path.abspath(log_file_path)
        self.run_id = run_id or str(uuid.uuid4())[:8]
        os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)

    def log_event(self, event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Escribe un evento estructurado de forma atómica."""
        record = {
            "run_id": self.run_id,
            "timestamp": time.time(),
            "iso_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event_type": event_type,
            "payload": data,
        }
        with open(self.log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        return record

    def log_surgery(self, action: str, details: Dict[str, Any]) -> None:
        self.log_event("surgery", {"action": action, **details})

    def log_training(self, details: Dict[str, Any]) -> None:
        self.log_event("training", details)

    def log_rollback(self, reason: str, details: Dict[str, Any]) -> None:
        self.log_event("rollback", {"reason": reason, **details})

    def log_consolidation(self, details: Dict[str, Any]) -> None:
        self.log_event("consolidation", details)

    def log_inference(self, details: Dict[str, Any]) -> None:
        self.log_event("inference", details)
