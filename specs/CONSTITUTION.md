# CONSTITUCIÓN DEL PROYECTO D-MoE 3.0

> Principios heredados de D-MoE 2.0 y vigentes para 3.0. Son innegociables. Cualquier cambio que los viole debe rechazarse en revisión, aunque haga pasar un test.

## 1. Arquitectura modular
Cada subsistema (adapters, routing, neurogénesis, continual learning, lifecycle, consolidación, benchmark, ejecución, seguridad) debe poder evolucionar sin reescribir los demás. Las dependencias apuntan hacia interfaces estables.

## 2. Separación de responsabilidades
- Los adaptadores son el único lugar que muta la topología de expertos.
- El evaluador mide; no entrena.
- El teacher produce datos; no decide el entrenamiento.
- El buffer persiste; no valida científicamente.
- El registro de experimentos almacena evidencia; no la fabrica.

## 3. Tipado estático progresivo
El núcleo nuevo (model integration, seguridad, persistencia, teachers, continual learning, benchmarks) debe pasar `mypy`. El código legado con tensores dinámicos puede usar tipos progresivos, pero no debe introducir nuevos `Any` sin justificación.

## 4. Interfaces desacopladas
`TeacherInterface`, `MoEAdapter`, `ExperimentRegistry`, `ExpertLifecycleManager` y `ResourcePlan` son contratos. Un cambio incompatible requiere ADR y actualización de tests.

## 5. Validación científica
Ningún resultado se declara válido sin:
- dataset identificado y versionado;
- seed;
- hardware;
- configuración;
- métrica medida;
- limitaciones explícitas.

Los estados permitidos son `NOT_TESTED`, `UNIT_TESTED`, `INTEGRATION_TESTED`, `SYNTHETICALLY_VALIDATED`, `REAL_MODEL_VALIDATED`, `BENCHMARK_VALIDATED`, `PRODUCTION_READY`. El estado máximo lo determina la evidencia, no la intención.

## 6. Reproducibilidad experimental
Todo experimento debe poder repetirse con la misma seed y el mismo dataset. Las métricas se persisten de forma inmutable. Un resultado sin comando de reproducción no es evidencia.

## 7. Seguridad de checkpoints y datos
- Safetensors por defecto.
- `torch.load(weights_only=True)` cuando sea imprescindible.
- `trust_remote_code=False`.
- Rutas restringidas a raíces permitidas.
- Sin secretos en logs.
- Sin ejecución de código de datasets o modelos no confiables.

## 8. Compatibilidad documentada
Una arquitectura solo se declara compatible después de superar tests de carga, modificación, inferencia y persistencia. La tabla de capacidades debe citar la evidencia.

## 9. Observabilidad
Toda operación sensible (cirugía, entrenamiento, rollback, consolidación, inferencia) emite telemetría estructurada con `run_id`, timestamp y payload redactado.

## 10. Trazabilidad de decisiones
Las decisiones arquitectónicas se registran como ADR en `.factory/ARCHITECTURE.md`. Los cambios de comportamiento se registran en `CHANGELOG.md`.

## 11. Ausencia de métricas inventadas
Prohibido:
- hardcodear ganancias;
- presentar mocks como resultados reales;
- declarar entrenamiento real con pesos aleatorios;
- ocultar resultados negativos;
- afirmar compatibilidad no testeada;
- certificar producción sin revisión humana.

## 12. Tests automatizados
- Unitarios para cada componente.
- Integración para fronteras entre módulos.
- Regresión para cada bug corregido.
- Científicos para métricas y reproducibilidad.
- Seguridad para rutas, deserialización y secretos.
- Un test que omite silenciosamente una operación esencial no cuenta como aprobado.

## 13. Compatibilidad con hardware heterogéneo
Ningún camino debe asumir CUDA. Debe existir un plan CPU funcional, y las decisiones de batch/mixed precision/offload deben derivarse del perfil real de hardware.

## 14. Honestidad de estado
Si una funcionalidad no puede validarse por falta de checkpoint, datos, GPU o revisión humana, se implementa hasta donde sea verificable y se documenta la limitación. No se declara completada.

## 15. Conservación del trabajo válido
No se reescribe el proyecto por conveniencia. Se conservan las implementaciones correctas, se aíslan las defectuosas y se corrigen con tests de regresión.
