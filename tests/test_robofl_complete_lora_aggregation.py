import importlib.util
import logging
from pathlib import Path
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_robofl_utils():
    path = REPO_ROOT / "src" / "lerobot" / "utils" / "robofl_weight_mapping.py"
    spec = importlib.util.spec_from_file_location(
        "robofl_weight_mapping_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_aggregation_helpers():
    from lerobot.utils.robofl_utils import path_consensus_expert_weights

    class LocalDist:
        @staticmethod
        def is_initialized():
            return False

    path = REPO_ROOT / "src" / "lerobot" / "scripts" / "lerobot_fl_robotwin.py"
    source = path.read_text()
    start = source.index("def _normalized_entropy")
    end = source.index("def clear_router_runtime_caches")
    namespace = {
        "torch": torch,
        "dist": LocalDist,
        "logging": logging,
        "path_consensus_expert_weights": path_consensus_expert_weights,
    }
    exec(source[start:end], namespace)
    return namespace


def _update(adapter):
    return adapter["scaling"] * (adapter["lora_B"].float() @ adapter["lora_A"].float())


def _rank_r_approximation(matrix, rank):
    u, singular_values, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
    return u[:, :rank] * singular_values[:rank] @ vh[:rank]


def test_complete_lora_average_factorizes_the_weighted_update_matrix():
    utils = _load_robofl_utils()
    torch.manual_seed(0)
    adapter_0 = {
        "lora_A": torch.randn(3, 5),
        "lora_B": torch.randn(4, 3),
        "scaling": 2.0,
    }
    adapter_1 = {
        "lora_A": torch.randn(3, 5),
        "lora_B": torch.randn(4, 3),
        "scaling": 2.0,
    }
    weights = torch.tensor([0.25, 0.75])
    averaged = utils.average_complete_lora_adapters(
        [adapter_0, adapter_1], weights=weights
    )
    target = 0.25 * _update(adapter_0) + 0.75 * _update(adapter_1)
    expected = _rank_r_approximation(target, rank=adapter_0["lora_A"].shape[0])
    torch.testing.assert_close(_update(averaged), expected, atol=2e-05, rtol=2e-05)
    assert averaged["scaling"] == 2.0


def test_complete_lora_local_global_mix_is_exactly_half_and_half():
    utils = _load_robofl_utils()
    torch.manual_seed(1)
    local = {"lora_A": torch.randn(2, 7), "lora_B": torch.randn(6, 2), "scaling": 1.0}
    global_adapter = {
        "lora_A": torch.randn(2, 7),
        "lora_B": torch.randn(6, 2),
        "scaling": 1.0,
    }
    mixed = utils.average_complete_lora_adapters(
        [local, global_adapter], weights=torch.tensor([0.5, 0.5])
    )
    target = 0.5 * _update(local) + 0.5 * _update(global_adapter)
    expected = _rank_r_approximation(target, rank=local["lora_A"].shape[0])
    torch.testing.assert_close(_update(mixed), expected, atol=2e-05, rtol=2e-05)


def test_expert_aggregation_uses_complete_numeric_adapters_in_router_order():
    utils = _load_robofl_utils()

    class LoRALayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = nn.ModuleDict(
                {key: nn.Linear(5, 2, bias=False) for key in ("default", "0", "1")}
            )
            self.lora_B = nn.ModuleDict(
                {key: nn.Linear(2, 4, bias=False) for key in ("default", "0", "1")}
            )
            self.scaling = {"default": 1.0, "0": 1.0, "1": 1.0}

    model = nn.Module()
    model.layer = LoRALayer()
    torch.manual_seed(3)
    model.layer.lora_A["default"].weight.data.fill_(1000.0)
    model.layer.lora_B["default"].weight.data.fill_(1000.0)
    a0 = model.layer.lora_A["0"].weight.data.clone()
    a1 = model.layer.lora_A["1"].weight.data.clone()
    b0 = model.layer.lora_B["0"].weight.data.clone()
    b1 = model.layer.lora_B["1"].weight.data.clone()
    router_weights = torch.tensor([0.25, 0.75])
    aggregated = utils.aggregate_experts_to_global(
        model, expert_weights={"layer": router_weights}
    )["layer"]
    target = 0.25 * (b0 @ a0) + 0.75 * (b1 @ a1)
    expected = _rank_r_approximation(target, rank=a0.shape[0])
    torch.testing.assert_close(_update(aggregated), expected, atol=2e-05, rtol=2e-05)


def test_complete_lora_average_rejects_incompatible_adapters():
    utils = _load_robofl_utils()
    adapter = {"lora_A": torch.randn(3, 8), "lora_B": torch.randn(5, 3), "scaling": 1.0}
    incompatible = [
        adapter,
        {"lora_A": torch.randn(3, 8), "lora_B": torch.randn(5, 3), "scaling": 1.0},
    ]
    incompatible[1]["scaling"] = 2.0
    try:
        utils.average_complete_lora_adapters(incompatible)
    except ValueError as error:
        assert "scaling" in str(error)
    else:
        raise AssertionError(
            "Expected incompatible complete LoRA adapters to be rejected"
        )


def test_pcea_finalization_uses_only_consensus_evidence_and_never_blends_fedavg():
    namespace = _load_aggregation_helpers()
    finalize = namespace["finalize_pcea_scores"]
    weights, agreements = finalize(
        {"layer": torch.tensor([9.0, 1.0])},
        {"layer": 10},
        num_experts=2,
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(weights["layer"], torch.tensor([0.9, 0.1]))
    assert agreements["layer"] == 1.0


def test_pcea_finalization_rejects_missing_evidence_instead_of_falling_back():
    namespace = _load_aggregation_helpers()
    finalize = namespace["finalize_pcea_scores"]
    try:
        finalize({}, {}, num_experts=2, device=torch.device("cpu"))
    except RuntimeError as error:
        assert "no path-consensus scores" in str(error)
    else:
        raise AssertionError("Expected missing PCEA evidence to fail")


def test_incomplete_lora_state_is_rejected():
    utils = _load_robofl_utils()
    incomplete_state = {"model.layer.lora_A.default.weight": torch.randn(2, 3)}
    try:
        utils.validate_complete_lora_state_dict(incomplete_state, context="test")
    except ValueError as error:
        assert "incomplete" in str(error)
    else:
        raise AssertionError("Expected incomplete LoRA state to be rejected")


def test_client_server_global_client_round_trip_smoke():
    utils = _load_robofl_utils()

    class LoRALayer(nn.Module):
        def __init__(self, adapter_names):
            super().__init__()
            self.base_layer = nn.Linear(5, 4, bias=False)
            self.lora_A = nn.ModuleDict(
                {name: nn.Linear(5, 2, bias=False) for name in adapter_names}
            )
            self.lora_B = nn.ModuleDict(
                {name: nn.Linear(2, 4, bias=False) for name in adapter_names}
            )
            self.scaling = {name: 1.0 for name in adapter_names}
            self.stack_count = 0

        def _stack_lora_weights(self):
            self.stack_count += 1

    class Policy(nn.Module):
        def __init__(self, adapter_names):
            super().__init__()
            self.model = nn.Module()
            self.model.layer = LoRALayer(adapter_names)

    torch.manual_seed(4)
    client_states = {}
    original_adapters = []
    for client_id in range(2):
        lora_a = torch.randn(2, 5)
        lora_b = torch.randn(4, 2)
        original_adapters.append({"lora_A": lora_a, "lora_B": lora_b, "scaling": 1.0})
        client_states[client_id] = {
            "model.layer.lora_A.default.weight": lora_a.clone(),
            "model.layer.lora_B.default.weight": lora_b.clone(),
        }
    server = Policy(["0", "1"])
    for client_id in range(2):
        utils.inject_state_to_expert(server, client_states, client_id)
    router_weights = torch.tensor([0.25, 0.75])
    global_adapter = utils.aggregate_experts_to_global(
        server, expert_weights={"layer": router_weights}
    )["layer"]
    expected_global = utils.average_complete_lora_adapters(
        original_adapters, weights=router_weights
    )
    torch.testing.assert_close(
        _update(global_adapter), _update(expected_global), atol=2e-05, rtol=2e-05
    )
    mixed_adapter = utils.average_complete_lora_adapters(
        [original_adapters[0], global_adapter], weights=torch.tensor([0.5, 0.5])
    )
    next_client_state = {
        0: {
            "model.layer.lora_A.default.weight": mixed_adapter["lora_A"].clone(),
            "model.layer.lora_B.default.weight": mixed_adapter["lora_B"].clone(),
        }
    }
    restored_client = Policy(["default"])
    utils.load_client_state_to_model(restored_client, next_client_state, 0)
    torch.testing.assert_close(
        restored_client.model.layer.lora_A["default"].weight, mixed_adapter["lora_A"]
    )
    torch.testing.assert_close(
        restored_client.model.layer.lora_B["default"].weight, mixed_adapter["lora_B"]
    )


def test_complete_lora_broadcast_uses_one_packed_payload():
    utils = _load_robofl_utils()
    calls = []

    def fake_broadcast(payload, src):
        calls.append((payload.numel(), src))
        payload.add_(1.0)

    utils.dist.broadcast = fake_broadcast
    lora_a = torch.zeros(2, 3)
    lora_b = torch.zeros(4, 2)
    utils._broadcast_lora_adapter(lora_a, lora_b, src_rank=1)
    assert calls == [(lora_a.numel() + lora_b.numel(), 1)]
    torch.testing.assert_close(lora_a, torch.ones_like(lora_a))
    torch.testing.assert_close(lora_b, torch.ones_like(lora_b))
