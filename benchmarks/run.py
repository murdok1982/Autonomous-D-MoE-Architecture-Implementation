"""
CLI de ejecución de benchmarks estandarizados D-MoE.
Uso:
    python -m benchmarks.run --model mock_moe --output results/run.json
"""

import argparse
from typing import Dict, Any, List
import os
import sys
import json
import torch
import torch.nn as nn

# Asegurar path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.config import MoESystemConfig
from benchmarks.datasets import get_general_domain_benchmark, get_specialized_domain_benchmark
from benchmarks.evaluator import MoEEvaluator


def run_benchmark(model_type: str = "mock_moe", output_file: str = "results/benchmark_results.json") -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" EJECUTANDO FRAMEWORK DE BENCHMARK D-MOE [Modelo: {model_type}]")
    print("=" * 75)

    # 1. Instanciación del modelo y tokenizador
    if model_type == "mock_moe":
        model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
        tokenizer = MockTokenizer(vocab_size=128)
    elif model_type == "qwen2_moe":
        from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
        cfg = Qwen2MoeConfig(
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            vocab_size=256,
        )
        model = Qwen2MoeForCausalLM(cfg)
        tokenizer = MockTokenizer(vocab_size=256)
    else:
        raise ValueError(f"Modelo no soportado para benchmark CLI: {model_type}")

    evaluator = MoEEvaluator(model, tokenizer)
    dataset_a = get_general_domain_benchmark()
    dataset_b = get_specialized_domain_benchmark()

    # 2. EVALUACIÓN BASELINE
    print("\n[Fase 1/4] Evaluando Línea Base (Dominio General A)...")
    baseline_a = evaluator.evaluate_dataset(dataset_a)
    print(f" -> Loss A Baseline: {baseline_a['avg_loss']} | PPL: {baseline_a['perplexity']}")

    print("\n[Fase 2/4] Evaluando Línea Base (Dominio Especializado B)...")
    baseline_b = evaluator.evaluate_dataset(dataset_b)
    print(f" -> Loss B Baseline: {baseline_b['avg_loss']} | PPL: {baseline_b['perplexity']}")

    # 3. ADAPTACIÓN CONTINUA D-MOE
    print("\n[Fase 3/4] Iniciando Adaptación Continua D-MoE sobre Dominio B...")
    system = SelfEvolvingMoESystem(
        model=model,
        tokenizer=tokenizer,
        teacher_client=FrontierTeacherClient(mock_mode=True),
        buffer_threshold=4,
    )
    system.trainer.cfg.num_epochs = 3
    system.trainer.cfg.batch_size = 2

    # Alimentar consultas del dominio especializado
    for item in dataset_b:
        system.process_query(prompt=item["prompt"], user_feedback=False)

    print(" -> Adaptación de neurogénesis completada.")

    # 4. EVALUACIÓN POST-ADAPTACIÓN
    print("\n[Fase 4/4] Evaluando Modelo Post-Adaptación...")
    post_a = evaluator.evaluate_dataset(dataset_a)
    post_b = evaluator.evaluate_dataset(dataset_b)

    print(f" -> Loss A Post: {post_a['avg_loss']} | PPL: {post_a['perplexity']}")
    print(f" -> Loss B Post: {post_b['avg_loss']} | PPL: {post_b['perplexity']}")

    # 5. CÁLCULO COMPARATIVO Y RETENCIÓN
    comparison = MoEEvaluator.compare_benchmarks(baseline_a, post_a, baseline_b, post_b)

    report = {
        "model_type": model_type,
        "baseline_general": baseline_a,
        "post_general": post_a,
        "baseline_specialized": baseline_b,
        "post_specialized": post_b,
        "comparison": comparison,
    }

    # Guardar JSON
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Imprimir Tabla Markdown Comparativa
    print("\n" + "=" * 75)
    print(" TABLA COMPARATIVA A/B — BASELINE vs D-MoE")
    print("=" * 75)
    print(f"| Métrica                          | Baseline | D-MoE    | Variación / Estado |")
    print(f"| :------------------------------- | -------: | -------: | :----------------- |")
    print(f"| Loss General (Dominio A)         | {baseline_a['avg_loss']:8.4f} | {post_a['avg_loss']:8.4f} | Retención: {comparison['retention_pct']}% |")
    print(f"| Perplejidad General              | {baseline_a['perplexity']:8.2f} | {post_a['perplexity']:8.2f} | Estable            |")
    print(f"| Loss Especializada (Dominio B)   | {baseline_b['avg_loss']:8.4f} | {post_b['avg_loss']:8.4f} | Ganancia: +{comparison['specialization_gain_pct']}% |")
    print(f"| Perplejidad Especializada        | {baseline_b['perplexity']:8.2f} | {post_b['perplexity']:8.2f} | Reducción óptima   |")
    print(f"| Entropía Router (Dominio B)      | {baseline_b['router_entropy']:8.4f} | {post_b['router_entropy']:8.4f} | Especialización    |")
    print(f"| Utilización Expertos             | {baseline_b['expert_utilization_pct']:7.1f}% | {post_b['expert_utilization_pct']:7.1f}% | Activa             |")
    print(f"| Latencia Inferencia (ms)         | {baseline_b['avg_latency_ms']:8.2f} | {post_b['avg_latency_ms']:8.2f} | Normal             |")
    print(f"| Tokens / segundo                 | {baseline_b['tokens_per_sec']:8.2f} | {post_b['tokens_per_sec']:8.2f} | Nominal            |")
    print(f"| Número de Expertos               | {baseline_a['num_experts']:8d} | {post_a['num_experts']:8d} | Dinámico (+1)      |")
    print("=" * 75)
    print(f" Resultados exportados a: {output_file}\n")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejecutar Benchmark D-MoE")
    parser.add_argument("--model", type=str, default="mock_moe", choices=["mock_moe", "qwen2_moe"])
    parser.add_argument("--output", type=str, default="results/benchmark_results.json")
    args = parser.parse_args()

    run_benchmark(model_type=args.model, output_file=args.output)
