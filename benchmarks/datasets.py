"""Deterministic benchmark datasets.

The original five-item lists are retained for backward compatibility.  Versioned
datasets add train/validation/test splits, deduplication and explicit
``synthetic_generated`` provenance.  They are regression fixtures, not evidence
of real-world generalisation.
"""

from __future__ import annotations

import random

from benchmarks.dataset_registry import DatasetBuilder, DatasetVersion, validate_dataset

GENERAL_BENCHMARK: list[dict[str, str]] = [
    {
        "prompt": "¿Cuál es la complejidad temporal de búsqueda binaria?",
        "target": "La complejidad temporal de la búsqueda binaria es O(log n).",
        "domain": "general_algorithms",
    },
    {
        "prompt": "Explica el principio de inversión de dependencias en SOLID.",
        "target": "Los módulos de alto nivel no deben depender de módulos de bajo nivel; ambos deben depender de abstracciones.",
        "domain": "software_engineering",
    },
    {
        "prompt": "¿Qué estructura de datos implementa una cola FIFO?",
        "target": "Una cola (Queue) implementa el principio First-In, First-Out.",
        "domain": "general_algorithms",
    },
    {
        "prompt": "Calcula la derivada de f(x) = x^3 + 5x.",
        "target": "La derivada f'(x) es igual a 3x^2 + 5.",
        "domain": "mathematics",
    },
    {
        "prompt": "¿Cómo se maneja una excepción en Python?",
        "target": "Se utiliza un bloque try...except para capturar y gestionar excepciones.",
        "domain": "python_basics",
    },
]

SPECIALIZED_BENCHMARK: list[dict[str, str]] = [
    {
        "prompt": "¿Cómo optimizar la coalescencia de memoria global en un kernel CUDA?",
        "target": "Alinear los accesos de memoria de los hilos de un warp para cargar transacciones consecutivas de 32, 64 o 128 bytes.",
        "domain": "cuda_optimization",
    },
    {
        "prompt": "¿Cómo evitar bank conflicts en memoria compartida (shared memory)?",
        "target": "Añadir padding a las dimensiones de los arrays compartidos para evitar que múltiples hilos del mismo warp accedan al mismo banco.",
        "domain": "cuda_optimization",
    },
    {
        "prompt": "¿Cuál es la función del registro PTX y cómo afecta la ocupación del SM?",
        "target": "Un uso excesivo de registros por hilo limita el número de warps concurrentes asignables a un Streaming Multiprocessor.",
        "domain": "cuda_optimization",
    },
    {
        "prompt": "¿Cómo implementar una reducción paralela utilizando shuffle down (shfl_down_sync)?",
        "target": "Utilizar la instrucción intrínseca __shfl_down_sync para intercambiar registros directamente entre hilos de un warp sin memoria compartida.",
        "domain": "cuda_optimization",
    },
    {
        "prompt": "¿Cómo sincronizar bloques cooperativos en CUDA con cudaLaunchCooperativeKernel?",
        "target": "Permite utilizar grid.sync() para sincronización global determinista a través de todos los bloques de la malla.",
        "domain": "cuda_optimization",
    },
]


def get_general_domain_benchmark() -> list[dict[str, str]]:
    """Backward-compatible curated general benchmark (5 items)."""
    return [dict(item) for item in GENERAL_BENCHMARK]


def get_specialized_domain_benchmark() -> list[dict[str, str]]:
    """Backward-compatible curated specialized benchmark (5 items)."""
    return [dict(item) for item in SPECIALIZED_BENCHMARK]


_CUDA_FACTS = [
    (
        "coalesced global memory access",
        "Threads in a warp should access consecutive addresses so the hardware can merge requests into 32/64/128-byte transactions.",
    ),
    (
        "shared-memory bank conflicts",
        "Pad shared arrays or change the access pattern so threads in a warp do not target the same memory bank.",
    ),
    (
        "register pressure and occupancy",
        "Registers are allocated per thread; excessive register use reduces the number of resident warps per SM.",
    ),
    (
        "warp shuffle reductions",
        "__shfl_down_sync exchanges registers between lanes and avoids a shared-memory round trip for warp reductions.",
    ),
    (
        "cooperative groups grid sync",
        "grid.sync() synchronises all blocks in a cooperative launch and requires the cooperative launch API.",
    ),
    (
        "asynchronous copies",
        "cp.async can overlap global-to-shared transfers with computation when the pipeline is staged correctly.",
    ),
    (
        "memory fence correctness",
        "__threadfence ensures prior writes are visible before dependent reads across blocks.",
    ),
    (
        "vectorized loads",
        "Aligned 128-bit loads reduce instruction count and improve achieved memory bandwidth.",
    ),
    (
        "launch configuration",
        "Block size should be a multiple of the warp size and chosen from occupancy and register constraints.",
    ),
    (
        "unified memory migration",
        "Page migration can dominate runtime if access is not local; prefetching may reduce stalls.",
    ),
]


def _build_general(n: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for index in range(n):
        a = rng.randint(1, 99)
        b = rng.randint(1, 99)
        rows.append(
            {
                "prompt": f"Arithmetic check #{index}: what is {a} + {b}?",
                "target": f"{a} + {b} = {a + b}.",
                "domain": "general_arithmetic",
            }
        )
    # Include the curated items without duplicating generated prompts.
    rows.extend(GENERAL_BENCHMARK)
    return rows


def _build_specialized(n: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for index in range(n):
        topic, fact = _CUDA_FACTS[index % len(_CUDA_FACTS)]
        variant = rng.randint(1000, 9999)
        rows.append(
            {
                "prompt": f"CUDA review {index} (case {variant}): explain {topic}.",
                "target": fact,
                "domain": "cuda_optimization",
            }
        )
    rows.extend(SPECIALIZED_BENCHMARK)
    return rows


def get_versioned_dataset(domain: str, n_per_domain: int = 500, seed: int = 42) -> DatasetVersion:
    """Build a versioned synthetic dataset with disjoint train/val/test splits."""
    if domain == "general":
        builder = DatasetBuilder("dmoE-general", "2.0.0", "synthetic_generated")
        builder.add_many(_build_general(n_per_domain, seed))
    elif domain == "specialized":
        builder = DatasetBuilder("dmoE-specialized", "2.0.0", "synthetic_generated")
        builder.add_many(_build_specialized(n_per_domain, seed))
    else:
        raise ValueError(f"Unknown built-in dataset domain: {domain}")
    builder.assign_splits(seed=seed)
    dataset = builder.build()
    validate_dataset(dataset)
    return dataset


def get_all_versioned_datasets(n_per_domain: int = 500, seed: int = 42) -> dict[str, DatasetVersion]:
    return {
        "general": get_versioned_dataset("general", n_per_domain=n_per_domain, seed=seed),
        "specialized": get_versioned_dataset("specialized", n_per_domain=n_per_domain, seed=seed),
    }
