"""
Script raíz para ejecutar las pruebas de integración del sistema D-MoE.
"""
import os
import sys

# Asegurar rutas
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynamic_moe_system.test_pipeline import (
    test_1_structural_expansion,
    test_2_zero_catastrophic_forgetting,
    test_3_dynamic_router_loss_and_confidence_gate,
    test_4_telemetry_pruning,
    test_5_cosine_task_vector_merging,
    test_6_closed_loop_orchestration,
)

if __name__ == "__main__":
    print("\n" + "#" * 70)
    print(" INICIANDO BATERÍA COMPLETA DE PRUEBAS DE ARQUITECTURA D-MOE (ROOT)")
    print("#" * 70)

    test_1_structural_expansion()
    test_2_zero_catastrophic_forgetting()
    test_3_dynamic_router_loss_and_confidence_gate()
    test_4_telemetry_pruning()
    test_5_cosine_task_vector_merging()
    test_6_closed_loop_orchestration()

    print("\n" + "#" * 70)
    print(" TODOS LOS INVARIANTES Y TESTS HAN SIDO SUPERADOS SATISFACTORIAMENTE")
    print("#" * 70 + "\n")
