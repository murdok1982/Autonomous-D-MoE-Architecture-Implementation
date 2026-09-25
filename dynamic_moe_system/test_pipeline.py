"""
SCRIPT DE PRUEBAS DE INTEGRACIÓN: test_pipeline.py
OBJETIVO: Validar los 5 invariantes arquitectónicos no negociables y el ciclo de vida completo.

1. Expansión estructural N -> N+1 en todas las capas.
2. Invariante Zero Catastrophic Forgetting (inmutabilidad numérica absoluta de expertos 0 y 1).
3. Convergencia de DynamicRouterLoss y penalización cuadrática por exceso de norma.
4. Poda selectiva por telemetría baja (< 2%) y reducción atómica del router.
5. Fusión por similitud coseno e interpolación de tensores de tarea.
"""

import os
import sys

# Garantizar que el directorio raíz del proyecto esté en el PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import shutil
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon
from dynamic_moe_system.router_calibrator import DynamicRouterLoss, apply_confidence_gate
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, BufferDataset, NoveltyDetector
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem


# =====================================================================
# ARQUITECTURA SINTÉTICA PARA VALIDACIÓN CONTROLADA
# =====================================================================

class MockMoEBlock(nn.Module):
    """Bloque MoE sintético representativo de Qwen1.5-MoE / Mixtral."""
    def __init__(self, hidden_dim: int = 32, num_experts: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, hidden_dim]
        b, s, h = x.shape
        flat_x = x.view(-1, h)
        router_logits = self.gate(flat_x)
        probs = F.softmax(router_logits, dim=-1)

        # Enrutamiento combinado de expertos
        combined_output = torch.zeros_like(flat_x)
        for i, expert in enumerate(self.experts):
            weight_i = probs[:, i : i + 1]
            expert_out = expert(flat_x)
            combined_output += weight_i * expert_out

        return combined_output.view(b, s, h)


class MockMoELayer(nn.Module):
    def __init__(self, hidden_dim: int = 32, num_experts: int = 2) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        # Autoatención sintética
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.moe_block = MockMoEBlock(hidden_dim=hidden_dim, num_experts=num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual attention
        x = x + self.attn(self.ln1(x))
        # Residual MoE
        x = x + self.moe_block(self.ln2(x))
        return x


class MockConfig:
    def __init__(self, num_experts: int = 2, hidden_dim: int = 32, vocab_size: int = 128) -> None:
        self.num_experts = num_experts
        self.num_local_experts = num_experts
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size


class MockMoEModel(nn.Module):
    """Modelo Transformer MoE completo de 2 capas."""
    def __init__(self, vocab_size: int = 128, hidden_dim: int = 32, num_experts: int = 2) -> None:
        super().__init__()
        self.config = MockConfig(num_experts=num_experts, hidden_dim=hidden_dim, vocab_size=vocab_size)
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([
            MockMoELayer(hidden_dim=hidden_dim, num_experts=num_experts),
            MockMoELayer(hidden_dim=hidden_dim, num_experts=num_experts),
        ])
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
    ) -> Any:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        class Output:
            def __init__(self, loss, logits):
                self.loss = loss
                self.logits = logits

        return Output(loss, logits)


class MockTokenizer:
    """Tokenizer sintético reproducible para pruebas unitarias."""
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        # Codificación determinista por código ASCII módulo vocab_size
        tokens = [max(1, (ord(c) % (self.vocab_size - 1)) + 1) for c in text]
        if not tokens:
            tokens = [1]
        return tokens

    def decode(self, tokens: list, skip_special_tokens: bool = True) -> str:
        return f"Decoded_{len(tokens)}_tokens"

    def __call__(self, text: str, return_tensors: str = "pt") -> dict:
        ids = self.encode(text)
        tensor_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": tensor_ids,
            "attention_mask": torch.ones_like(tensor_ids),
        }


# =====================================================================
# BATERÍA DE PRUEBAS DE INTEGRACIÓN
# =====================================================================

def test_1_structural_expansion():
    """TEST 1: Expansión de N a N+1 expertos en todas las capas."""
    print("\n" + "=" * 70)
    print(">>> TEST 1: CIRUGÍA Y EXPANSIÓN ESTRUCTURAL (N -> N+1)")
    print("=" * 70)

    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    moe_blocks = DynamicMoESurgeon.find_moe_blocks(model)
    assert len(moe_blocks) == 2, f"Se esperaban 2 capas MoE, encontradas {len(moe_blocks)}"

    for name, block in moe_blocks:
        assert len(block.experts) == 2
        assert block.gate.weight.shape == (2, 32)

    # Ejecutar cirugía de expansión
    new_idx = DynamicMoESurgeon.expand_layers(model)
    assert new_idx == 2, f"Índice de nuevo experto incorrecto: {new_idx}"

    for name, block in moe_blocks:
        assert len(block.experts) == 3, f"Fallo en {name}: {len(block.experts)} expertos"
        assert block.gate.weight.shape == (3, 32), f"Fallo en dimensión router: {block.gate.weight.shape}"

        # Verificar inicialización ortopédica con norma cuasi-nula (~0.005)
        new_row_norm = block.gate.weight[2].norm(p=2).item()
        print(f"[{name}] Norma de la nueva fila del router: {new_row_norm:.6f}")
        assert abs(new_row_norm - 0.005) < 1e-3, f"Norma fuera de tolerancia: {new_row_norm}"

    assert model.config.num_local_experts == 3
    print(" [PASADO] Test 1: Expansión dimensional y norma ortopédica verificadas con éxito.")


def test_2_zero_catastrophic_forgetting():
    """TEST 2: Inmutabilidad numérica absoluta de expertos fundacionales 0 y 1."""
    print("\n" + "=" * 70)
    print(">>> TEST 2: ZERO CATASTROPHIC FORGETTING (AISLAMIENTO DE GRADIENTES)")
    print("=" * 70)

    torch.manual_seed(42)
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)

    # 1. Expandir a experto 2
    DynamicMoESurgeon.expand_layers(model)

    # 2. Guardar instantánea exacta de tensores antes de optimizar
    moe_blocks = DynamicMoESurgeon.find_moe_blocks(model)
    snapshot_before = {}
    for name, block in moe_blocks:
        snapshot_before[f"{name}.exp0"] = [p.clone() for p in block.experts[0].parameters()]
        snapshot_before[f"{name}.exp1"] = [p.clone() for p in block.experts[1].parameters()]
        snapshot_before[f"{name}.exp2"] = [p.clone() for p in block.experts[2].parameters()]
        snapshot_before[f"{name}.gate_01"] = block.gate.weight[:2].clone()
        snapshot_before[f"{name}.gate_2"] = block.gate.weight[2:].clone()

    # 3. Aplicar blindaje estricto
    total_p, train_p, pct = DynamicMoESurgeon.freeze_for_expansion(model)
    print(f"Parámetros Totales: {total_p} | Entrenables: {train_p} ({pct:.2f}%)")

    # 4. Ejecutar 5 pasos de optimización agresivos
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-2)
    x = torch.randint(1, 128, (4, 16))
    y = torch.randint(1, 128, (4, 16))

    for step in range(5):
        optimizer.zero_grad()
        out = model(x, labels=y)
        loss = out.loss
        loss.backward()
        optimizer.step()

    # 5. ASERCIÓN ESTRICTA DE INMUTABILIDAD CON torch.equal
    for name, block in moe_blocks:
        # Verificar experto fundacional 0
        for p_before, p_after in zip(snapshot_before[f"{name}.exp0"], block.experts[0].parameters()):
            assert torch.equal(p_before, p_after), f"VIOLACIÓN CRÍTICA: Experto fundacional 0 alterado en {name}!"

        # Verificar experto fundacional 1
        for p_before, p_after in zip(snapshot_before[f"{name}.exp1"], block.experts[1].parameters()):
            assert torch.equal(p_before, p_after), f"VIOLACIÓN CRÍTICA: Experto fundacional 1 alterado en {name}!"

        # Verificar filas 0 y 1 del router
        assert torch.equal(snapshot_before[f"{name}.gate_01"], block.gate.weight[:2]), (
            f"VIOLACIÓN CRÍTICA: Filas 0 y 1 del router alteradas en {name}!"
        )

        # Verificar que el experto dinámico 2 SÍ mutó y aprendió
        exp2_changed = any(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(snapshot_before[f"{name}.exp2"], block.experts[2].parameters())
        )
        assert exp2_changed, f"El experto 2 no aprendió nada en {name}"

        gate2_changed = not torch.equal(snapshot_before[f"{name}.gate_2"], block.gate.weight[2:])
        assert gate2_changed, f"La fila 2 del router no recibió gradientes en {name}"

    print(" [PASADO] Test 2: Inmutabilidad numérica absoluta de expertos 0, 1 y filas de base certificada.")


def test_3_dynamic_router_loss_and_confidence_gate():
    """TEST 3: Convergencia de DynamicRouterLoss, penalización de norma y puerta de confianza."""
    print("\n" + "=" * 70)
    print(">>> TEST 3: CALIBRACIÓN DIRIGIDA DE ROUTER Y PUERTA DE CONFIANZA")
    print("=" * 70)

    loss_fn = DynamicRouterLoss(tau=0.85, lambda_target=0.5, lambda_norm=0.1)

    # 1. Simular router con 3 expertos
    num_experts = 3
    hidden_dim = 16
    gate_weight = nn.Parameter(torch.randn(num_experts, hidden_dim))

    # Logits no calibrados
    router_logits = torch.randn(10, num_experts, requires_grad=True)

    # Caso A: Norma del nuevo experto pequeña (< mu_old) -> exceso de norma = 0
    with torch.no_grad():
        gate_weight[2] = gate_weight[2] * 0.01

    loss_a = loss_fn(router_logits, gate_weight, new_expert_idx=2)

    # Caso B: Norma del nuevo experto forzada a valor gigante (> mu_old) -> penalización activa
    gate_weight_inflated = nn.Parameter(gate_weight.clone())
    with torch.no_grad():
        current_norm = gate_weight_inflated[2].norm(p=2) + 1e-8
        gate_weight_inflated[2] = (gate_weight_inflated[2] / current_norm) * 20.0

    loss_b = loss_fn(router_logits, gate_weight_inflated, new_expert_idx=2)

    print(f"Pérdida con norma controlada: {loss_a.item():.4f}")
    print(f"Pérdida con norma inflada:     {loss_b.item():.4f}")
    assert loss_b.item() > loss_a.item(), "DynamicRouterLoss debe penalizar estrictamente el exceso de norma."

    # 2. Prueba de optimización: la pérdida debe decrecer tras retropropagación reduciendo exceso de norma
    opt = torch.optim.SGD([gate_weight_inflated], lr=0.5)
    initial_loss = loss_fn(router_logits, gate_weight_inflated, new_expert_idx=2).item()
    for _ in range(5):
        opt.zero_grad()
        l = loss_fn(router_logits, gate_weight_inflated, new_expert_idx=2)
        l.backward()
        opt.step()
    final_loss = loss_fn(router_logits, gate_weight_inflated, new_expert_idx=2).item()
    print(f"Pérdida inicial: {initial_loss:.4f} -> Tras 5 pasos SGD: {final_loss:.4f}")
    assert final_loss <= initial_loss, "La función de pérdida dirigida debe converger mediante gradiente."

    # 3. Puerta de confianza (Confidence Gate)
    # Logits: [0.5, 0.4, 0.55] -> new_expert (idx=2) supera a old_max (0.5) solo por 0.05 (< delta=0.25)
    test_logits = torch.tensor([[0.5, 0.4, 0.55]])
    gated = apply_confidence_gate(test_logits, new_expert_idx=2, delta_threshold=0.25)
    assert gated[0, 2].item() <= -1e8, f"El nuevo experto debía haber sido enmascarado: {gated}"

    # Logits: [0.5, 0.4, 1.2] -> new_expert (idx=2) supera a old_max (0.5) por 0.70 (> delta=0.25)
    test_logits_high = torch.tensor([[0.5, 0.4, 1.2]])
    gated_high = apply_confidence_gate(test_logits_high, new_expert_idx=2, delta_threshold=0.25)
    assert abs(gated_high[0, 2].item() - 1.2) < 1e-5, "El experto especializado no debió ser silenciado."

    print(" [PASADO] Test 3: Pérdida dirigida y compuerta de confianza validadas matemáticamente.")


def test_4_telemetry_pruning():
    """TEST 4: Poda selectiva por telemetría baja (< 2%) y blindaje de fundacionales."""
    print("\n" + "=" * 70)
    print(">>> TEST 4: TELEMETRÍA DE ACTIVACIÓN Y PODA SELECTIVA DE EXPERTOS")
    print("=" * 70)

    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    # Expandir dos veces para tener expertos 0, 1, 2, 3
    DynamicMoESurgeon.expand_layers(model)
    DynamicMoESurgeon.expand_layers(model)

    consolidator = MoEConsolidator(model, prune_threshold=0.02)
    moe_block = model.layers[0].moe_block

    assert len(moe_block.experts) == 4
    assert moe_block.gate.weight.shape == (4, 32)

    # 1. Blindaje: Intentar podar experto fundacional 0 o 1 debe fallar
    try:
        consolidator.prune_expert(layer_idx=0, expert_idx=0)
        assert False, "Violación: Se permitió podar el experto fundacional 0!"
    except ValueError as e:
        print(f"Bloqueo correcto de poda fundacional 0: {e}")

    try:
        consolidator.prune_expert(layer_idx=0, expert_idx=1)
        assert False, "Violación: Se permitió podar el experto fundacional 1!"
    except ValueError as e:
        print(f"Bloqueo correcto de poda fundacional 1: {e}")

    # 2. Simular telemetría:
    # Exp 0: 500 tokens, Exp 1: 500 tokens, Exp 2: 10 tokens (< 2%), Exp 3: 200 tokens
    consolidator.usage_counters[0] = torch.tensor([500.0, 500.0, 10.0, 200.0], dtype=torch.float64)
    consolidator.usage_counters[1] = torch.tensor([500.0, 500.0, 10.0, 200.0], dtype=torch.float64)

    # Ejecutar recolección de basura
    gc_result = consolidator.run_garbage_collection(max_allowed_experts=8)
    print(f"Resultado GC: {gc_result}")

    # El experto 2 debió ser podado por telemetría baja en ambas capas
    for layer_idx, layer in enumerate(model.layers):
        blk = layer.moe_block
        assert len(blk.experts) == 3, f"Capa {layer_idx} debió quedar con 3 expertos, tiene {len(blk.experts)}"
        assert blk.gate.weight.shape == (3, 32), f"Capa {layer_idx} router debió ser (3, 32)"

    # Inferencia post-poda debe funcionar sin errores
    dummy_in = torch.randint(1, 128, (2, 8))
    out = model(dummy_in)
    assert out.logits.shape == (2, 8, 128)
    print(" [PASADO] Test 4: Poda por telemetría y protección de expertos fundacionales certificada.")


def test_5_cosine_task_vector_merging():
    """TEST 5: Fusión de expertos redundantes por similitud coseno e interpolación de pesos."""
    print("\n" + "=" * 70)
    print(">>> TEST 5: FUSIÓN DE EXPERTOS POR VECTORES DE TAREA (SIMILITUD COSENO)")
    print("=" * 70)

    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    # Expandir dos expertos dinámicos: expertos 2 y 3
    DynamicMoESurgeon.expand_layers(model)
    DynamicMoESurgeon.expand_layers(model)

    consolidator = MoEConsolidator(model)
    blk = model.layers[0].moe_block

    # Asignar pesos conocidos a expertos 2 y 3
    exp2_p0 = blk.experts[2][0].weight.data
    exp3_p0 = blk.experts[3][0].weight.data

    exp2_p0.fill_(2.0)
    exp3_p0.fill_(4.0)

    # Configurar router para que expertos 2 y 3 sean idénticos en dirección (similitud coseno = 1.0)
    blk.gate.weight.data[2].fill_(0.5)
    blk.gate.weight.data[3].fill_(0.5)

    # Fusión con alpha = 0.5 (W_fused = 0.5 * 2.0 + 0.5 * 4.0 = 3.0)
    consolidator.merge_two_experts(layer_idx=0, idx_a=2, idx_b=3, alpha=0.5)

    # Verificar que el experto 3 fue absorbido y el experto 2 resultante tiene peso 3.0
    assert len(blk.experts) == 3, f"Se esperaban 3 expertos tras fusión, encontrados {len(blk.experts)}"
    assert blk.gate.weight.shape == (3, 32)

    fused_val = blk.experts[2][0].weight.data[0, 0].item()
    print(f"Valor tras interpolación de tensores: {fused_val:.4f} (Esperado: 3.0000)")
    assert abs(fused_val - 3.0) < 1e-4, f"Fallo en interpolación de pesos: {fused_val}"

    # Validar estabilidad numérica (sin NaNs ni Infs)
    dummy_in = torch.randint(1, 128, (2, 8))
    out = model(dummy_in)
    assert not torch.isnan(out.logits).any(), "La salida contiene NaNs tras la fusión!"
    assert not torch.isinf(out.logits).any(), "La salida contiene Infs tras la fusión!"

    print(" [PASADO] Test 5: Fusión ponderada de tensores y estabilidad matemática certificada.")


def test_6_closed_loop_orchestration():
    """TEST 6: Integración de ciclo cerrado (Buffer, Teacher, Trainer y Checkpoints)."""
    print("\n" + "=" * 70)
    print(">>> TEST 6: INTEGRACIÓN DE CICLO CERRADO Y CHECKPOINTING SAFETENSORS")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir:
        buffer_path = os.path.join(tmp_dir, "test_buffer.jsonl")
        checkpoints_dir = os.path.join(tmp_dir, "test_checkpoints")

        model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
        tokenizer = MockTokenizer(vocab_size=128)

        buffer = ExperienceBuffer(buffer_file_path=buffer_path)
        teacher = FrontierTeacherClient(mock_mode=True)

        system = SelfEvolvingMoESystem(
            model=model,
            tokenizer=tokenizer,
            teacher_client=teacher,
            buffer_threshold=4,
            gc_query_interval=10,
        )
        # Sobreescribir rutas temporales
        system.buffer = buffer
        system.trainer.buffer = buffer
        system.trainer.checkpoints_dir = checkpoints_dir
        system.trainer.buffer_threshold = 4
        system.trainer.num_epochs = 1
        system.trainer.batch_size = 2

        # 1. Ejecutar consulta con feedback negativo explícito del usuario
        result = system.process_query(prompt="¿Cómo optimizar un kernel CUDA?", user_feedback=False)

        print(f"Origen de respuesta: {result['source']}")
        print(f"Dominio detectado:   {result['concept_domain']}")
        print(f"Entrenamiento disparado: {result['training_triggered']}")
        print(f"Muestras en buffer:  {result['buffer_size']}")

        assert result["source"] == "frontier_teacher"
        assert result["training_triggered"] is True
        assert result["buffer_size"] == 0, "El buffer debe vaciarse tras entrenar"

        # Verificar que el modelo fue expandido a 3 expertos
        assert len(model.layers[0].moe_block.experts) == 3

        # Verificar que se generó el checkpoint en disco
        ckpt_folder = os.path.join(checkpoints_dir, "moe_v2")
        assert os.path.exists(ckpt_folder), f"El checkpoint {ckpt_folder} no fue creado en disco"
        print(f"Checkpoint verificado en: {ckpt_folder}")

        print(" [PASADO] Test 6: Orquestación de ciclo cerrado completada con éxito.")


# =====================================================================
# EJECUCIÓN PRINCIPAL
# =====================================================================

if __name__ == "__main__":
    print("\n" + "#" * 70)
    print(" INICIANDO BATERÍA COMPLETA DE PRUEBAS DE ARQUITECTURA D-MOE")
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
