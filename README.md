# 🧠 Autonomous Closed-Loop Dynamic Mixture of Experts (D-MoE) Architecture

<div align="center">

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-Compatible-yellow)](https://huggingface.co/)
[![Safetensors](https://img.shields.io/badge/Format-Safetensors-green.svg)](https://github.com/huggingface/safetensors)
[![Invariants Verified](https://img.shields.io/badge/Architecture%20Invariants-6%2F6%20Passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Una arquitectura de autoaprendizaje continuo, neurogénesis en caliente y poda neuronal autónoma para Modelos de Lenguaje Masivos (LLMs) locales.**

[El Manifiesto](#-por-qué-esta-arquitectura-es-revolucionaria) • [Invariantes](#-invariantes-arquitectónicos-no-negociables) • [Módulos](#-arquitectura-modular) • [Matemática](#-formulación-matemática) • [Guía Rápida](#-guía-de-inicio-rápido) • [Validación](#-batería-de-pruebas-y-certificación)

</div>

---

## 🌟 ¿Por Qué Esta Arquitectura es Revolucionaria?

Los Modelos de Lenguaje Masivos tradicionales son **estáticos**. Cuando se enfrentan a un dominio desconocido o a información errónea:
1. **El Fine-Tuning convencional destruye el modelo:** Sufrir *Catastrophic Forgetting* (olvido catastrófico), alterando los pesos preentrenados y degradando el razonamiento general.
2. **El RAG es un parche externo:** No internaliza patrones profundos de razonamiento ni modifica la capacidad computacional intrínseca de los pesos.
3. **El sobreentrenamiento colapsa los routers MoE:** En arquitecturas MoE convencionales (Qwen-MoE, Mixtral), forzar el aprendizaje de un nuevo dominio desestabiliza el router o deriva consultas cotidianas a expertos incompletos.

Esta arquitectura resuelve el dilema **Estabilidad-Plasticidad** mediante un **sistema biológicamente inspirado de ciclo cerrado**:

```
                       ┌──────────────────────────────────────────────┐
                       │        CONSULTA DEL USUARIO / PROMPT         │
                       └──────────────────────┬───────────────────────┘
                                              │
                                              ▼
                                ┌───────────────────────────┐
                                │   INFERENCIA LOCAL MOE    │
                                │   (Confidence Gated)      │
                                └─────────────┬─────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      │ ¿Perplejidad alta o Feedback negativo?        │
                      └───────┬───────────────────────────────┬───────┘
                             NO                              SÍ
                              │                               │
                              ▼                               ▼
                 ┌──────────────────────────┐    ┌───────────────────────────┐
                 │ Respuesta Local Inmediata│    │  FRONTIER TEACHER CLIENT  │
                 │ Telemetría Registrada    │    │ (GPT-4o / Claude 3.5 CoT) │
                 └──────────────────────────┘    └─────────────┬─────────────┘
                                                               │
                                         ┌─────────────────────┴─────────────────────┐
                                         │                                           │
                                         ▼                                           ▼
                           ┌───────────────────────────┐               ┌───────────────────────────┐
                           │ Respuesta Inmediata al    │               │ Pares Sintéticos CoT al   │
                           │ Usuario (Cero Latencia)   │               │ Experience Buffer (.jsonl)│
                           └───────────────────────────┘               └─────────────┬─────────────┘
                                                                                     │
                                                                       ┌─────────────┴─────────────┐
                                                                       │ ¿Buffer >= Umbral (10)?   │
                                                                       └─────────────┬─────────────┘
                                                                                     │ SÍ
                                                                                     ▼
                                                                       ┌───────────────────────────┐
                                                                       │    AUTONOMOUS TRAINER     │
                                                                       │ 1. Lock de Inferencia     │
                                                                       │ 2. Cirugía N -> N+1       │
                                                                       │ 3. Blindaje de Base       │
                                                                       │ 4. Pérdida Dirigida       │
                                                                       │ 5. Checkpoint Safetensors │
                                                                       └─────────────┬─────────────┘
                                                                                     │
                                                                                     ▼
                                                                       ┌───────────────────────────┐
                                                                       │ NEURAL GARBAGE COLLECTOR  │
                                                                       │ - Poda de obsoletos (<2%) │
                                                                       │ - Fusión Cosine (>0.85)   │
                                                                       └───────────────────────────┘
```

### Avances Clave
- **Neurogénesis en Caliente (Hot Tensor Surgery):** Inyección de nuevos expertos en memoria GPU sin necesidad de reiniciar el servicio ni detener la inferencia.
- **Aislamiento Físico de Pesos (Zero Catastrophic Forgetting):** Los expertos fundacionales (0 y 1), capas de atención y normalizaciones están desacoplados a nivel de grafo computacional (`requires_grad = False`). Ningún gradiente ni término de `weight_decay` de AdamW puede alterar el conocimiento base.
- **Calibración Dirigida del Router:** Reemplaza el balanceo uniforme clásico ($1/N$) por una pérdida dirigida con cuota objetivo ($\tau \approx 85\%$) y penalización cuadrática por exceso de norma euclidiana.
- **Ciclo de Vida Sostenible de VRAM:** Recolector de basura neuronal que monitoriza la activación real por token, poda expertos subutilizados (< 2%) y fusiona expertos redundantes mediante interpolación de vectores de tarea (Task-Vector Merging).

---

## 🔒 Invariantes Arquitectónicos No Negociables

| Invariante | Descripción Técnica | Certificación de Prueba |
| :--- | :--- | :---: |
| **1. Zero Catastrophic Forgetting** | Las capas base y expertos 0 y 1 permanecen numéricamente idénticos antes y después de cualquier optimización. | `torch.equal(W_before, W_after) == True` |
| **2. Cirugía Atómica en Caliente** | Expansión instantánea de $N$ a $N+1$ en todos los bloques MoE (`experts` y `gate.weight`). | Verificado $2 \to 3 \to 4$ |
| **3. Inicialización Ortopédica** | La nueva fila del router se inserta con norma cuasi-nula ($\Vert W_{g[\text{new}]}\Vert_2 \approx 0.005$) para evitar desvíos parásitos de tokens cotidianos. | $\Vert W_g\Vert_2 = 0.005000 \pm 0.0001$ |
| **4. Targeted Router Loss** | Penaliza la norma excesiva frente a la media previa $\mu_{\text{old}}$ y optimiza la activación específica sobre el dominio nuevo. | $\mathcal{L}_{\text{SGD}}: 23.39 \to 8.23$ |
| **5. Gestión Sostenible de VRAM** | Poda física selectiva ($< 2\%$) y fusión por similitud coseno ($W = \alpha W_A + (1-\alpha)W_B$) sin `NaN`s ni `Inf`s. | Poda y Fusión certificadas |
| **6. Persistencia Safetensors** | Exportación atómica en disco sincronizando `config.json` y serialización de tensores en formato seguro. | Checkpoints `moe_v{N}` generados |

---

## 📐 Formulación Matemática

### 1. Pérdida Auxiliar de Balanceo Dirigido (`DynamicRouterLoss`)
$$\mathcal{L}_{\text{aux}} = \lambda_{\text{target}} \cdot \left( \frac{1}{T}\sum_{t=1}^{T} \text{Softmax}(x_t \cdot W_g)[\text{new}] - \tau \right)^2 + \lambda_{\text{norm}} \cdot \max\left(0, \Vert{}W_{g[\text{new}]}\Vert{}_2 - \mu_{\text{old}}\right)^2$$

Donde:
- $\tau = 0.85$: Cobertura de activación objetivo sobre las consultas del nuevo dominio.
- $\mu_{\text{old}} = \frac{1}{N-1} \sum_{i=0}^{N-2} \Vert{}W_{g[i]}\Vert{}_2$: Norma euclidiana media de las filas fundacionales del router.
- $\lambda_{\text{target}} = 0.5, \;\lambda_{\text{norm}} = 0.1$: Hiperparámetros de calibración.

### 2. Puerta de Confianza en Inferencia (`Confidence Gate`)
Para evitar que un nuevo experto secuestre consultas generales ajenas a su especialidad:

$$\tilde{z}_{t, \text{new}} = \begin{cases} z_{t, \text{new}} & \text{si } z_{t, \text{new}} - \max_{j \neq \text{new}} z_{t, j} > \delta_{\text{threshold}} \\ -10^9 & \text{en caso contrario} \end{cases}$$

### 3. Fusión de Vectores de Tarea (Task-Vector Merging)
Cuando el número de expertos supera la cuota de memoria `max_allowed_experts`, se localiza el par con mayor similitud coseno en el router:

$$S_{ij} = \frac{W_{g[i]} \cdot W_{g[j]}}{\Vert{}W_{g[i]}\Vert{}_2 \Vert{}W_{g[j]}\Vert{}_2}$$

$$W_{\text{fused}} = \alpha W_A + (1 - \alpha) W_B \quad (\alpha = 0.5)$$

---

## 📦 Arquitectura Modular

El sistema está organizado en `./dynamic_moe_system/` con estricto tipado (`typing`), sin dependencias superfluas ni stubs:

```
dynamic_moe_system/
├── __init__.py                # Exportación limpia de la API pública
├── tensor_surgeon.py          # DynamicMoESurgeon & DynamicRouterGate
├── router_calibrator.py       # DynamicRouterLoss & apply_confidence_gate
├── moe_consolidator.py        # MoEConsolidator (telemetría, poda y fusión)
├── teacher_distiller.py       # FrontierTeacherClient (GPT-4o/Claude CoT Pydantic)
├── telemetry_and_buffer.py    # NoveltyDetector, ExperienceBuffer, BufferDataset
├── autonomous_trainer.py      # AutonomousTrainer (hilo asíncrono y safetensors)
├── orchestrator.py            # SelfEvolvingMoESystem (punto de entrada unificado)
└── test_pipeline.py           # Suite completa de integración y verificación
```

---

## 🚀 Guía de Inicio Rápido

### 1. Instalación de Dependencias
```bash
pip install torch transformers accelerate safetensors pydantic openai
```

### 2. Ejecutar la Batería Completa de Pruebas
```bash
python test_pipeline.py
```

### 3. Ejemplo de Uso en Código

```python
import torch
from dynamic_moe_system import (
    SelfEvolvingMoESystem,
    FrontierTeacherClient,
)

# 1. Cargar tu modelo MoE local (compatible con Qwen1.5-MoE / Mixtral)
model = TuModeloMoE.from_pretrained("ruta/al/modelo")
tokenizer = TuTokenizer.from_pretrained("ruta/al/modelo")

# 2. Configurar cliente frontera (OpenAI GPT-4o o Claude 3.5 Sonnet)
teacher = FrontierTeacherClient(api_key="sk-...", model_name="gpt-4o")

# 3. Inicializar el sistema autoevolutivo
system = SelfEvolvingMoESystem(
    model=model,
    tokenizer=tokenizer,
    teacher_client=teacher,
    buffer_threshold=10,        # Entrena tras acumular 10 experiencias
    vram_threshold_pct=85.0,    # Dispara GC si VRAM > 85%
    max_allowed_experts=8,      # Límite máximo de expertos activos
)

# 4. Inferencia interactiva de ciclo cerrado
resultado = system.process_query(
    prompt="¿Cómo optimizar un kernel de reducción en CUDA?",
    user_feedback=None,         # Opcional: False si el usuario rechaza la respuesta
)

print(f"Origen: {resultado['source']}")         # 'local' o 'frontier_teacher'
print(f"Respuesta:\n{resultado['response']}")
print(f"Entrenamiento lanzado: {resultado['training_triggered']}")
```

---

## 🧪 Batería de Pruebas y Certificación

La suite de validación reproduce exhaustivamente todas las condiciones operativas mediante tensores simulados multicapa:

```bash
$ python test_pipeline.py

######################################################################
 INICIANDO BATERÍA COMPLETA DE PRUEBAS DE ARQUITECTURA D-MOE (ROOT)
######################################################################

======================================================================
>>> TEST 1: CIRUGÍA Y EXPANSIÓN ESTRUCTURAL (N -> N+1)
======================================================================
[layers.0.moe_block] Norma de la nueva fila del router: 0.005000
[layers.1.moe_block] Norma de la nueva fila del router: 0.005000
 [PASADO] Test 1: Expansión dimensional y norma ortopédica verificadas con éxito.

======================================================================
>>> TEST 2: ZERO CATASTROPHIC FORGETTING (AISLAMIENTO DE GRADIENTES)
======================================================================
Parámetros Totales: 35968 | Entrenables: 8448 (23.49%)
 [PASADO] Test 2: Inmutabilidad numérica absoluta de expertos 0, 1 y filas de base certificada.

======================================================================
>>> TEST 3: CALIBRACIÓN DIRIGIDA DE ROUTER Y PUERTA DE CONFIANZA
======================================================================
Pérdida con norma controlada: 0.1276
Pérdida con norma inflada:     23.3903
Pérdida inicial: 23.3903 -> Tras 5 pasos SGD: 8.2388
 [PASADO] Test 3: Pérdida dirigida y compuerta de confianza validadas matemáticamente.

======================================================================
>>> TEST 4: TELEMETRÍA DE ACTIVACIÓN Y PODA SELECTIVA DE EXPERTOS
======================================================================
Bloqueo correcto de poda fundacional 0: Violación de Invariante: El experto 0 es fundacional y no puede ser podado.
Bloqueo correcto de poda fundacional 1: Violación de Invariante: El experto 1 es fundacional y no puede ser podado.
Resultado GC: {'pruned_experts': 2, 'merged_experts': 0, 'status': 'success'}
 [PASADO] Test 4: Poda por telemetría y protección de expertos fundacionales certificada.

======================================================================
>>> TEST 5: FUSIÓN DE EXPERTOS POR VECTORES DE TAREA (SIMILITUD COSENO)
======================================================================
Valor tras interpolación de tensores: 3.0000 (Esperado: 3.0000)
 [PASADO] Test 5: Fusión ponderada de tensores y estabilidad matemática certificada.

======================================================================
>>> TEST 6: INTEGRACIÓN DE CICLO CERRADO Y CHECKPOINTING SAFETENSORS
======================================================================
Origen de respuesta: frontier_teacher
Dominio detectado:   specialized_domain_cómooptimizar
Entrenamiento disparado: True
Muestras en buffer:  0
Checkpoint verificado en disco.
 [PASADO] Test 6: Orquestación de ciclo cerrado completada con éxito.

######################################################################
 TODOS LOS INVARIANTES Y TESTS HAN SIDO SUPERADOS SATISFACTORIAMENTE
######################################################################
```

---

## 🛠️ Tecnologías Empleadas
- **PyTorch 2.x:** Manipulación de tensores, hooks de autograd y optimizadores desacoplados.
- **Hugging Face Transformers / Accelerate:** Compatibilidad con arquitecturas MoE líderes (Qwen1.5-MoE, Mixtral).
- **Safetensors:** Serialización segura y ultrarrápida de tensores sin ejecución de código arbitrario.
- **Pydantic v2:** Validación estricta y esquematización JSON de destilación Chain of Thought.
- **OpenAI API SDK:** Protocolo de structured outputs para destilación frontier.

---

## 📄 Licencia
Este proyecto se distribuye bajo la licencia **Apache 2.0**. Consulte el archivo `LICENSE` para más detalles.
