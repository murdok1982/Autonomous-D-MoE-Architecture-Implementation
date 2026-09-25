"""
MÓDULO: benchmarks/datasets.py
DESCRIPCIÓN: Generador determinista de benchmarks para evaluación de retención y especialización.
- Dominio A: Conocimiento general / fundacional (lógica, matemáticas, python básico).
- Dominio B: Conocimiento especializado nuevo (optimización CUDA, tensores avanzados, neurogénesis).
"""

from typing import List, Dict, Any


def get_general_domain_benchmark() -> List[Dict[str, str]]:
    """Benchmark A: Evalúa retención de capacidades generales preexistentes."""
    return [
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


def get_specialized_domain_benchmark() -> List[Dict[str, str]]:
    """Benchmark B: Evalúa la asimilación del nuevo dominio de especialización técnica."""
    return [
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
