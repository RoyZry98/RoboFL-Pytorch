from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model, inject_adapter_in_model

from lerobot.policies.InternVLA_A1_3B.modeling_internvla_a1 import QwenA1Policy
from lerobot.utils.robofl_compat import migrate_robofl_config


class RoutedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(5, 4, bias=False)

    def forward(self, x):
        return self.q_proj(x)


def test_vendored_router_matches_complete_adapter_operator_and_has_gradients():
    torch.manual_seed(1)
    config = LoraConfig(r=2, lora_alpha=4, lora_dropout=0,
                        target_modules=["q_proj"], enable_robofl=True,
                        num_experts=3, router_top_k=2)
    model = get_peft_model(RoutedLinear(), config, adapter_name="0")
    for i in range(1, 3):
        inject_adapter_in_model(config, model, str(i))
    layer = model.base_model.model.q_proj
    layer.init_lora_router(num_experts=3, top_k=2)
    layer.set_robofl_mode(True)
    for i in range(3):
        layer.lora_A[str(i)].weight.requires_grad_(True)
        layer.lora_B[str(i)].weight.requires_grad_(True)
        torch.nn.init.normal_(layer.lora_B[str(i)].weight)
    x = torch.randn(2, 3, 5)
    actual = layer(x)
    probs, indices, flat = layer.lora_router_forward(x)
    expected = layer.base_layer(x)
    for i in range(3):
        weights = ((indices == i) * probs).sum(-1).reshape(2, 3, 1)
        expected = expected + weights * layer.lora_B[str(i)](layer.lora_A[str(i)](x)) * layer.scaling[str(i)]
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert layer.lora_router.grad is not None and layer.lora_router.grad.abs().sum() > 0
    assert all(layer.lora_B[str(i)].weight.grad is not None for i in range(3))
    cache = layer._last_router_observables["router"]
    assert cache["p"].shape == (6, 3)
    assert cache["sample_idx"].tolist() == [0, 0, 0, 1, 1, 1]


class RouterObservation(torch.nn.Module):
    def __init__(self, logits, tokens):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))
        self.tokens = tokens

    def observe(self):
        self._last_router_observables = {"router": {
            "p": self.logits.softmax(-1).expand(self.tokens, -1),
            "sample_idx": torch.zeros(self.tokens, dtype=torch.long),
        }}


@pytest.mark.parametrize("fard,pcea", [(False,False),(True,False),(False,True),(True,True)])
def test_switches_and_fard_stop_gradient(fard, pcea):
    # Use the production routing-loss implementation and module discovery,
    # without constructing the pretrained VLA backbone.
    policy = QwenA1Policy.__new__(QwenA1Policy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(enable_fard=fard, enable_pcea=pcea,
                                    lambda_fard=0.01, fard_eps=1e-8,
                                    fard_current_round=10, fard_warmup_rounds=10)
    policy.model = torch.nn.Module()
    policy.model.cosmos_feat_shape = (1, 3, 1, 16, 1, 1)
    routers = []
    for name, logits, tokens in [("und_expert",[3.,0.,-1.],2),
                                  ("gen_expert",[2.,0.,-1.],3),
                                  ("act_expert",[0.,1.,-1.],3)]:
        branch = torch.nn.Module()
        branch.layers = torch.nn.ModuleList([RouterObservation(logits, tokens)])
        setattr(policy.model, name, branch)
        branch.layers[0].observe()
        routers.append(branch.layers[0])
    batch = {"action": torch.zeros(1,2,14),
             "observation.attention_mask": torch.ones(1,2,dtype=torch.bool)}
    for i in range(3):
        batch[f"observation.images.image{i}_mask"] = torch.ones(1,dtype=torch.bool)
    loss, metrics = policy._compute_robofl_losses(batch, torch.tensor(0.))
    assert bool(policy.get_last_pcea_scores()) == pcea
    if fard:
        assert loss.item() > 0
        loss.backward()
        assert routers[0].logits.grad is None
        assert routers[1].logits.grad is None
        assert routers[2].logits.grad.abs().sum() > 0
    else:
        assert loss.item() == 0


def test_legacy_fields_convert_and_active_retired_design_is_rejected():
    old = dict(type="qwena1", use_lora_moe=True, loramoe_num_experts=8,
               loramoe_router_top_k=4, loramoe_enable_a_experts=True,
               loramoe_enable_b_experts=True, loramoe_share_a_across_experts=False,
               loramoe_ab_routing=False, enable_fard=True, enable_pcea=True,
               enable_tcr=False, tcr_margin=0.1, use_visual_token_prune=False)
    migrated = migrate_robofl_config(old)
    assert migrated["use_robofl"] and migrated["robofl_num_experts"] == 8
    assert not any(k.startswith("loramoe") for k in migrated)
    assert old["use_lora_moe"]  # Migration never edits the original object.
    with pytest.raises(ValueError, match="Unsupported checkpoint design"):
        migrate_robofl_config({**old, "enable_affordance": True})
