"""Checkpoint-only migration of historical experiment configuration fields.

The CLI and newly saved configs expose only release fields. Tensor keys are
unchanged. This module deliberately does not accept legacy CLI spellings.
"""
from copy import deepcopy


def migrate_robofl_config(config: dict) -> dict:
    config = deepcopy(config)
    if config.get("type") not in ("qwena1", "internvla_a1_3b"):
        return config
    aliases = {
        "use_lora_moe": "use_robofl",
        "loramoe_num_experts": "robofl_num_experts",
        "loramoe_router_top_k": "robofl_router_top_k",
    }
    for old, new in aliases.items():
        if old in config:
            value = config.pop(old)
            if new in config and config[new] != value:
                raise ValueError(f"Conflicting checkpoint fields: {old} and {new}")
            config[new] = value
    expected = {
        "use_lora_moe_forced_last": False,
        "loramoe_enable_a_experts": True,
        "loramoe_enable_b_experts": True,
        "loramoe_share_a_across_experts": False,
        "loramoe_ab_routing": False,
        "enable_affordance": False,
        "enable_affordance_v2": False,
        "enable_affordance_v3": False,
        "enable_tcr": False,
        "tcr_enable_loss": False,
        "use_visual_token_prune": False,
        "use_ptq": False,
    }
    routed = bool(config.get("use_robofl", False))
    for name, value in expected.items():
        if name in config:
            actual = config.pop(name)
            # Full A/B constraints only apply to routed checkpoints. Native base
            # configs historically have shared-A defaults but no routed adapters.
            layout_field = name.startswith("loramoe_")
            if actual != value and (routed or not layout_field):
                raise ValueError(f"Unsupported checkpoint design: {name}={actual}")
    retired = {"loramoe_router_hidden_dim", "robofl_router_hidden_dim",
               "loramoe_router_top_k_a", "loramoe_router_top_k_b", "lambda_ot"}
    for name in list(config):
        if name in retired or name.startswith(("affordance_", "lambda_affordance", "tcr_", "ptq_")):
            config.pop(name)
    # Missing historical flags mean disabled, not the new training defaults.
    config.setdefault("enable_fard", False)
    config.setdefault("enable_pcea", False)
    return config
