"""
TESTS DE BUFFER Y VALIDACIÓN: tests/test_buffer_validation.py
Valida cumplimiento de esquema v2, deduplicación, rechazo de corrupción y persistencia atómica.
"""

import os
import tempfile
import json
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, ExperienceRecord


def test_schema_v2_and_deduplication():
    with tempfile.TemporaryDirectory() as tmp_dir:
        buf_path = os.path.join(tmp_dir, "test_buf.jsonl")
        buffer = ExperienceBuffer(buffer_file_path=buf_path)

        # 1. Inserción de muestra válida
        success = buffer.add_sample("¿Cómo compilar CUDA?", "nvcc -O3 main.cu", domain="cuda")
        assert success is True
        assert buffer.size() == 1

        # 2. Intento de insertar duplicado con espacios o mayúsculas equivalentes
        success_dup = buffer.add_sample("  ¿cómo compilar cuda?  ", "nvcc -O3 main.cu", domain="cuda")
        assert success_dup is False, "El buffer debe rechazar duplicados sintácticos"
        assert buffer.size() == 1

        # 3. Comprobar campos del esquema v2
        records = buffer.get_all()
        rec = records[0]
        assert "id" in rec
        assert "created_at" in rec
        assert rec["schema_version"] == 2
        assert rec["domain"] == "cuda"
        assert rec["validated"] is True


def test_corruption_handling_and_unvalidated_filtering():
    with tempfile.TemporaryDirectory() as tmp_dir:
        buf_path = os.path.join(tmp_dir, "test_buf.jsonl")
        buffer = ExperienceBuffer(buffer_file_path=buf_path)

        # Añadir una válida
        buffer.add_sample("Pregunta válida", "Respuesta válida", domain="test")

        # Escribir manualmente una línea corrupta y una no validada
        with open(buf_path, "a", encoding="utf-8") as f:
            f.write("CORRUPT_NOT_JSON_LINE\n")
            unvalidated = {
                "prompt": "Pregunta no validada",
                "answer": "Respuesta no validada",
                "validated": False,
            }
            f.write(json.dumps(unvalidated) + "\n")

        # El método get_validated_samples debe retornar solo los registros válidos y verificados
        validated = buffer.get_validated_samples()
        assert len(validated) == 1
        assert validated[0]["prompt"] == "Pregunta válida"
