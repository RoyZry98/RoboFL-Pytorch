#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# RoboTwin Federated Learning + RoboFL Training Script.
#
# Usage:
#   torchrun --nproc_per_node=3 src/lerobot/scripts/lerobot_fl_robotwin_moe.py
#
# Environment variables for FL parameters:
#   FL_NUM_CLIENTS=4
#   FL_CLIENT_GPUS=1 (2 requires eight ranks, four clients/experts; batch_size is per client)
#   FL_LOCAL_STEPS=100
#   FL_NUM_ROUNDS=50
#   FL_AGGREGATION=fedavg
#   FL_PARTITION_STRATEGY=by_task
#   ROBOFL_STEPS=50
#   ROBOFL_K_EXPERTS=2
#
# 5-Phase Training Flow (RoboFL Federated Learning):
#   Phase 1: Local Client Training (Standard LoRA mode)
#   Phase 2: Expert Injection & Sync (Broadcast trained experts to all ranks)
#   Phase 3: Server expert/router training with optional FARD
#   Phase 4: Global Aggregation (AllReduce sync + mean of all experts)
#   Phase 5: Weight Mixing & Distribution (new_local = 0.5 * local + 0.5 * global)
#   Then: Next round

import logging
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from pprint import pformat

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import torch
import torch.distributed as dist
from accelerate import Accelerator
from safetensors.torch import save_file
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.robotwin_federated_dataset import (
    ROBOTWIN_TASKS,
    create_robottwin_partitioner,
)
from lerobot.datasets.utils import write_json, serialize_dict
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import format_time, AverageMeter, MetricsTracker
from lerobot.utils.robofl_weight_mapping import (
    inject_standard_to_expert,
    inject_state_to_expert,
    extract_expert_to_standard,
    aggregate_experts_to_global,
    average_complete_lora_adapters,
    get_lora_adapter_scaling,
    sync_expert_weights,
    load_client_state_to_model,
    validate_complete_lora_state_dict,
)
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import get_step_checkpoint_dir, save_checkpoint
from lerobot.utils.federated_utils import fedavg_aggregate_state_dicts
from lerobot.utils.grouped_client import (
    average_client_metrics,
    client_sampler,
    create_client_group,
    cycle_client_batches,
    global_client_sampler,
    unwrap_client_policy,
    validate_client_gpus,
    validate_sequential_clients,
    wrap_client_policy,
)
from lerobot.utils.robofl_utils import (
    path_consensus_expert_weights,
    smooth_and_impute_pcea_weights,
)
from lerobot.rl.wandb_utils import WandBLogger


def save_trainable_checkpoint(
    checkpoint_dir: Path,
    step: int,
    cfg: TrainPipelineConfig,
    policy,
    data_stats: dict | None = None,
) -> None:
    """Save only trainable parameters (LoRA + Action Head) to checkpoint."""
    import logging

    logger = logging.getLogger()
    pretrained_dir = checkpoint_dir / "pretrained_model"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    trainable_state = {}
    action_head_keys = []
    for name, param in policy.named_parameters():
        if param.requires_grad:
            trainable_state[name] = param.data.cpu().clone()
            if (
                "action_in_proj" in name
                or "action_out_proj" in name
                or "action_time_mlp" in name
            ):
                action_head_keys.append(name)
    logger.info(f"Saving trainable params: {len(trainable_state)} keys")
    if action_head_keys:
        logger.info(f"  Action head keys: {action_head_keys}")
    else:
        logger.warning(f"  No action head keys found in trainable params!")
    save_file(trainable_state, str(pretrained_dir / "model.safetensors"))
    if hasattr(policy, "config"):
        policy.config.save_pretrained(pretrained_dir)
    cfg.save_pretrained(pretrained_dir)
    if data_stats is not None:
        write_json(serialize_dict(data_stats), pretrained_dir / "stats.json")
    from lerobot.utils.train_utils import save_training_state

    save_training_state(checkpoint_dir, step, None, None)


def save_moe_checkpoint(
    checkpoint_dir: Path,
    step: int,
    fl_round: int,
    policy,
    cfg: TrainPipelineConfig,
    data_stats: dict | None = None,
) -> None:
    """Save MoE model checkpoint (router + all expert weights).

    This saves only the MoE-related parameters (router weights and expert LoRA weights).
    """
    import logging

    logger = logging.getLogger()
    moe_dir = checkpoint_dir / "moe_model"
    moe_dir.mkdir(parents=True, exist_ok=True)
    moe_state = {}
    action_head_keys = []
    state_proj_keys = []
    for name, param in policy.named_parameters():
        if "lora_router" in name:
            moe_state[name] = param.data.cpu().clone()
        elif ".lora_A." in name or ".lora_B." in name:
            moe_state[name] = param.data.cpu().clone()
        elif (
            "state_proj_router" in name
            or "state_proj_lora_A_moe" in name
            or "state_proj_lora_B_moe" in name
        ):
            moe_state[name] = param.data.cpu().clone()
            state_proj_keys.append(name)
        elif (
            any(
                (
                    x in name
                    for x in ["action_in_proj", "action_out_proj", "action_time_mlp"]
                )
            )
            and "weight" in name
        ):
            moe_state[name] = param.data.cpu().clone()
            action_head_keys.append(name)
    logger.info(f"Saving MoE params: {len(moe_state)} keys")
    if action_head_keys:
        logger.info(f"  Action head keys: {action_head_keys}")
    save_file(moe_state, str(moe_dir / "moe_weights.safetensors"))
    moe_config = {
        "fl_round": fl_round,
        "step": step,
        "num_experts": getattr(cfg.policy, "robofl_num_experts", 4),
        "router_top_k": getattr(cfg.policy, "robofl_router_top_k", 2),
    }
    write_json(moe_config, moe_dir / "moe_config.json")
    if hasattr(policy, "config"):
        policy.config.save_pretrained(moe_dir)
    cfg.save_pretrained(moe_dir)
    if data_stats is not None:
        write_json(serialize_dict(data_stats), moe_dir / "stats.json")
    from lerobot.utils.train_utils import save_training_state

    save_training_state(checkpoint_dir, step, None, None)
    logger.info(f"MoE checkpoint saved to {moe_dir}")


def get_fl_config():
    """Get FL configuration from environment variables."""
    return {
        "num_clients": int(os.environ.get("FL_NUM_CLIENTS", "4")),
        "client_gpus": int(os.environ.get("FL_CLIENT_GPUS", "1")),
        "sequential_clients": os.environ.get("FL_SEQUENTIAL_CLIENTS", "false").lower()
        == "true",
        "num_gpus": int(os.environ.get("NUM_GPUS", "3")),
        "local_steps": int(os.environ.get("FL_LOCAL_STEPS", "100")),
        "local_epochs": int(os.environ.get("FL_LOCAL_EPOCHS", "1")),
        "num_rounds": int(os.environ.get("FL_NUM_ROUNDS", "50")),
        "aggregation_strategy": os.environ.get("FL_AGGREGATION", "fedavg"),
        "fedprox_mu": float(os.environ.get("FL_FEDPROX_MU", "0.01")),
        "seed": int(os.environ.get("FL_SEED", "42")),
        "save_freq": int(os.environ.get("FL_SAVE_FREQ", "10")),
        "log_freq": int(os.environ.get("FL_LOG_FREQ", "200")),
        "output_dir": os.environ.get("FL_OUTPUT_DIR", None),
        "partition_strategy": os.environ.get("FL_PARTITION", "by_task"),
        "held_out_tasks": int(os.environ.get("FL_HELD_OUT_TASKS", "5")),
        "dirichlet_alpha": float(os.environ.get("FL_DIRICHLET_ALPHA", "0.5")),
        "moe_steps": int(os.environ.get("ROBOFL_STEPS", "50")),
        "moe_debug_freq": int(os.environ.get("ROBOFL_DEBUG_FREQ", "10")),
        "moe_save_freq": int(os.environ.get("ROBOFL_SAVE_FREQ", "5")),
        "moe_batch_size": int(os.environ.get("ROBOFL_BATCH_SIZE", "1")),
        "moe_profiling": os.environ.get("ROBOFL_PROFILING", "false").lower() == "true",
    }


def assign_clients_to_gpu(
    local_rank: int, num_gpus: int, num_clients: int
) -> list[int]:
    """Assign clients to each GPU (round-robin)."""
    clients = []
    for i in range(local_rank, num_clients, num_gpus):
        clients.append(i)
    return clients


def setup_distributed():
    """Initialize distributed training."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        print(f"==> [PID {os.getpid()}] Pre-binding to GPU {local_rank}")
    if world_size > 1:
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        master_port = os.environ.get("MASTER_PORT", "29501")
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://{}:{}".format(master_addr, master_port),
            world_size=world_size,
            rank=local_rank,
        )
    return (local_rank, world_size)


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def broadcast_model(model, src_rank=0):
    """Broadcast model parameters from source rank."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    for param in model.parameters():
        dist.broadcast(param.data, src=src_rank)


def sync_experts(model, my_client_ids, local_rank=0):
    """Broadcast each client's expert weights to all other ranks.

    After Phase 1, each rank has trained different experts. This function
    broadcasts each trained expert to all other ranks so that all ranks have
    all expert weights (the ones they trained themselves + ones from other ranks).

    This is NOT averaging - it's broadcasting and overwriting.
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if hasattr(model, "model"):
        target_model = model.model
    else:
        target_model = model
    my_expert_ids = list(my_client_ids)
    for expert_id in my_expert_ids:
        exp_key = str(expert_id)
        expert_params = []
        for module in target_model.modules():
            if hasattr(module, "lora_A") and exp_key in module.lora_A:
                expert_params.append(module.lora_A[exp_key].weight.data)
            if hasattr(module, "lora_B") and exp_key in module.lora_B:
                expert_params.append(module.lora_B[exp_key].weight.data)
        for param in expert_params:
            dist.broadcast(param, src=rank)


def update_policy(policy, batch, grad_clip_norm, local_rank=0):
    """Single training step (no accelerator)."""
    policy.train()
    try:
        loss, output_dict = policy(batch)
        loss.backward()
    except Exception as e:
        print(f"[ERROR rank{local_rank}] Exception in forward/backward: {e}")
        import traceback

        traceback.print_exc()
        raise
    if grad_clip_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1e309, error_if_nonfinite=False
        )
    return (loss.item(), output_dict, grad_norm.item())


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move all tensors in batch dictionary to device."""
    if not isinstance(batch, dict):
        if hasattr(batch, "to"):
            return batch.to(device)
        return batch
    moved_batch = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved_batch[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            moved_batch[key] = move_batch_to_device(value, device)
        elif isinstance(value, list):
            moved_batch[key] = [
                v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for v in value
            ]
        else:
            moved_batch[key] = value
    return moved_batch


def move_to_cpu_recursive(obj):
    """Recursively move all tensors in nested structure to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    elif isinstance(obj, dict):
        return {k: move_to_cpu_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_to_cpu_recursive(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple((move_to_cpu_recursive(v) for v in obj))
    else:
        return obj


def detach_to_cpu_recursive(obj):
    """Recursively detach tensors and move them to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    elif isinstance(obj, dict):
        return {k: detach_to_cpu_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [detach_to_cpu_recursive(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple((detach_to_cpu_recursive(v) for v in obj))
    else:
        return obj


def move_to_device_recursive(obj, device):
    """Recursively move all tensors in nested structure to specified device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device_recursive(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_to_device_recursive(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple((move_to_device_recursive(v, device) for v in obj))
    else:
        return obj


def set_all_experts_trainable(model):
    """
    Set all experts as trainable (for MoE training).
    Also sets router weights, state_proj LoRA, and full fine-tuning params as trainable.

    Note: Supports PEFT RoboFL with lora_A/lora_B ModuleDict.
    """
    if hasattr(model, "model"):
        target_model = model.model
    else:
        target_model = model
    for module in target_model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            if hasattr(module, "lora_router") and module.lora_router is not None:
                module.lora_router.requires_grad = True
            for exp_key in module.lora_A:
                for param in module.lora_A[exp_key].parameters():
                    param.requires_grad = True
            for exp_key in module.lora_B:
                for param in module.lora_B[exp_key].parameters():
                    param.requires_grad = True
    if hasattr(target_model, "state_proj_lora_A_moe"):
        for layer in target_model.state_proj_lora_A_moe:
            for param in layer.parameters():
                param.requires_grad = True
    if hasattr(target_model, "state_proj_lora_B_moe"):
        for layer in target_model.state_proj_lora_B_moe:
            for param in layer.parameters():
                param.requires_grad = True
    if hasattr(target_model, "state_proj_router"):
        target_model.state_proj_router.requires_grad = True


def set_robofl_mode(
    model,
    mode: str = "lora",
    active_client_id: int = 0,
    num_experts: int = None,
    router_top_k: int = None,
    temperature: float = 1.0,
):
    """
    Set RoboFL mode for all LoRA layers in the model.

    Args:
        model: PEFT model with RoboFL layers (QwenA1Policy wrapper)
        mode: "lora" (standard LoRA) or "robofl" (Mixture of Experts)
        active_client_id: Which client to use in lora mode
        num_experts: Number of experts (if None, auto-detect from model)
        router_top_k: Number of top experts to select (if None, auto-detect)
        temperature: Temperature for routing
    """
    if hasattr(model, "model"):
        target_model = model.model
    else:
        target_model = model
    internal_mode = "robofl" if mode == "moe" else "lora"
    if hasattr(target_model, "set_lora_mode"):
        target_model.set_lora_mode(internal_mode)
    else:
        for module in target_model.modules():
            if hasattr(module, "set_robofl_mode"):
                enabled = mode == "moe"
                module.set_robofl_mode(enabled)


def sync_client_to_expert(policy, client_id: int, adapter_name: str = "default"):
    """
    Sync a client's trained LoRA weights to its expert slot.

    Args:
        policy: PEFT model with RoboFL layers
        client_id: Client ID (0 to num_experts-1)
        adapter_name: Name of the adapter to sync from
    """
    exp_key = str(client_id)
    if hasattr(policy, "model"):
        target_model = policy.model
    else:
        target_model = policy
    for name, module in target_model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            if adapter_name in module.lora_A and exp_key in module.lora_A:
                module.lora_A[exp_key].weight.data.copy_(
                    module.lora_A[adapter_name].weight.data
                )
                module.lora_B[exp_key].weight.data.copy_(
                    module.lora_B[adapter_name].weight.data
                )


def sync_expert_to_client(policy, client_id: int, adapter_name: str = "default"):
    """Sync an expert's weights back to the adapter."""
    exp_key = str(client_id)
    if hasattr(policy, "model"):
        target_model = policy.model
    else:
        target_model = policy
    for name, module in target_model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            if exp_key in module.lora_A and adapter_name in module.lora_A:
                module.lora_A[adapter_name].weight.data.copy_(
                    module.lora_A[exp_key].weight.data
                )
                module.lora_B[adapter_name].weight.data.copy_(
                    module.lora_B[exp_key].weight.data
                )


def extract_action_head_from_client_states(
    client_states: dict, num_clients: int
) -> dict:
    """
    Extract action head parameters from client_states.

    Action head includes: action_in_proj, action_out_proj, action_time_mlp

    Args:
        client_states: Dict mapping client_id to their state_dict
        num_clients: Total number of clients

    Returns:
        Dict mapping client_id to their action head state dict
    """
    import logging

    logger = logging.getLogger()
    action_head_params = {}
    for client_id in range(num_clients):
        if client_id not in client_states:
            continue
        client_state = client_states[client_id]
        action_head_state = {}
        for name, param in client_state.items():
            if (
                "action_in_proj" in name
                or "action_out_proj" in name
                or "action_time_mlp" in name
            ):
                action_head_state[name] = param.clone()
        if action_head_state:
            action_head_params[client_id] = action_head_state
    logger.info(f"Extracted action head from {len(action_head_params)} clients")
    if action_head_params:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            sample_client = list(action_head_params.keys())[0]
            logger.info(
                f"  Sample keys from client {sample_client}: {list(action_head_params[sample_client].keys())[:5]}"
            )
    return action_head_params


def extract_action_head_from_model(policy) -> dict:
    """
    Extract action head parameters from policy model.
    Only extracts weights (not biases).

    Args:
        policy: The policy model

    Returns:
        Dict of action head parameters (weights only)
    """
    action_head_state = {}
    for name, param in policy.named_parameters():
        if (
            "action_in_proj.weight" in name
            or "action_out_proj.weight" in name
            or "action_time_mlp_in.weight" in name
            or ("action_time_mlp_out.weight" in name)
        ):
            action_head_state[name] = param.data.clone()
    return action_head_state


def aggregate_action_heads(action_head_list: list[dict]) -> dict:
    """
    FedAvg aggregation of action head parameters from multiple clients.

    Args:
        action_head_list: List of action head state dicts from clients

    Returns:
        Aggregated action head state dict
    """
    import logging

    logger = logging.getLogger()
    if not action_head_list:
        return {}
    num_clients = len(action_head_list)
    weights = [1.0 / num_clients] * num_clients
    param_names = list(action_head_list[0].keys())
    aggregated = {}
    for param_name in param_names:
        aggregated_param = None
        for client_state, weight in zip(action_head_list, weights):
            if param_name not in client_state:
                continue
            client_param = client_state[param_name].float()
            if aggregated_param is None:
                aggregated_param = weight * client_param
            else:
                aggregated_param += weight * client_param
        if aggregated_param is not None:
            aggregated[param_name] = aggregated_param
    logger.info(f"Aggregated action head: {len(aggregated)} parameters")
    if aggregated:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            logger.info(f"  Sample keys: {list(aggregated.keys())[:5]}")
    return aggregated


def inject_action_head_to_model(policy, action_head_state: dict):
    """
    Inject action head parameters to policy model.

    Args:
        policy: The policy model to update
        action_head_state: Dict of action head parameters to inject
    """
    import logging

    logger = logging.getLogger()
    if not action_head_state:
        logger.warning("No action head state to inject!")
        return
    updated_count = 0
    skipped_count = 0
    sample_updates = []
    for name, param in policy.named_parameters():
        if name in action_head_state:
            source_data = action_head_state[name]
            if torch.isnan(source_data).any() or torch.isinf(source_data).any():
                logger.warning(
                    f"[inject_action_head] Skipping {name} - contains NaN/Inf"
                )
                skipped_count += 1
                continue
            param.data.copy_(source_data.to(param.device))
            updated_count += 1
            if len(sample_updates) < 3:
                sample_updates.append(
                    {
                        "name": name,
                        "norm": param.data.norm().item(),
                        "mean": param.data.mean().item(),
                    }
                )
    if sample_updates:
        logger.info(
            f"[inject_action_head] Injected {updated_count} params, skipped {skipped_count}"
        )
        for s in sample_updates:
            logger.info(f"  {s['name']}: norm={s['norm']:.6f}, mean={s['mean']:.6f}")
    else:
        logger.warning(
            f"[inject_action_head] WARNING: No params were injected! updated={updated_count}, skipped={skipped_count}"
        )
    policy_ah_params = [
        n
        for n, _ in policy.named_parameters()
        if "action_in_proj" in n or "action_out_proj" in n or "action_time_mlp" in n
    ]
    missing_params = [n for n in policy_ah_params if n not in action_head_state]
    if missing_params:
        logger.warning(
            f"[inject_action_head] Missing params (not in action_head_state): {missing_params[:5]}"
        )


def broadcast_action_head(action_head_state: dict, src_rank: int = 0):
    """
    Broadcast action head parameters across all ranks using distributed communication.

    Args:
        action_head_state: Dict of action head parameters (only valid on src_rank)
        src_rank: Source rank that has the valid action head

    Returns:
        Dict of action head parameters on all ranks
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return action_head_state
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank}")
    for name in action_head_state:
        param = action_head_state[name]
        param_gpu = param.to(device)
        dist.broadcast(param_gpu, src=src_rank)
        action_head_state[name] = param_gpu.cpu()
    return action_head_state


def get_trainable_weights(policy):
    """Get trainable weights while keeping every serialized LoRA adapter complete."""
    policy = unwrap_client_policy(policy)
    import logging

    logger = logging.getLogger()
    trainable_state = {}
    for name, param in policy.named_parameters():
        is_lora_factor = "lora_A" in name or "lora_B" in name
        if param.requires_grad or is_lora_factor:
            trainable_state[name] = param.data.cpu().clone()
    if not hasattr(get_trainable_weights, "_logged"):
        get_trainable_weights._logged = True
        lora_keys = [
            k for k in trainable_state.keys() if "lora_A" in k or "lora_B" in k
        ]
        logger.info(
            f"[DEBUG get_trainable_weights] Total trainable params: {len(trainable_state)}"
        )
        logger.info(f"[DEBUG get_trainable_weights] Sample LoRA keys: {lora_keys[:5]}")
        if lora_keys:
            has_base_layer = any((".base_layer" in k for k in lora_keys))
            logger.info(
                f"[DEBUG get_trainable_weights] Keys have .base_layer: {has_base_layer}"
            )
    validate_complete_lora_state_dict(trainable_state, context="client upload")
    return trainable_state


def set_trainable_weights(policy, state_dict):
    """Set trainable weights to policy."""
    for name, param in policy.named_parameters():
        if name in state_dict and param.requires_grad:
            param.data.copy_(state_dict[name].to(param.device))


def run_local_training(
    policy,
    dl_iter,
    optimizer,
    cfg,
    fl_cfg,
    lr_scheduler=None,
    local_rank=0,
    wandb_logger=None,
    global_start_step=0,
):
    """Run local training for one federated round."""
    import logging

    logger = logging.getLogger()
    policy.train()
    local_steps = fl_cfg["local_steps"]
    local_epochs = fl_cfg["local_epochs"]
    log_freq = fl_cfg["log_freq"]
    batch_size = cfg.batch_size
    if cfg.policy.type in ["a1", "qwena1"]:
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "loss_action": AverageMeter("loss_action", ":.3f"),
            "loss_gen": AverageMeter("loss_gen", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
    else:
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
    train_tracker = MetricsTracker(
        batch_size=batch_size,
        num_frames=local_steps * batch_size,
        num_episodes=local_steps,
        metrics=train_metrics,
        initial_step=global_start_step,
    )
    metrics_history = []
    optimizer.zero_grad()
    device = next(policy.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.reset_accumulated_memory_stats(device)
    for _ in range(local_epochs):
        for step in range(local_steps):
            start_time = time.perf_counter()
            batch = next(dl_iter)
            batch = move_batch_to_device(batch, device)
            data_loading_time = time.perf_counter() - start_time
            loss_val, output_dict, grad_norm = update_policy(
                policy, batch, cfg.optimizer.grad_clip_norm, local_rank
            )
            optimizer.step()
            optimizer.zero_grad()
            if lr_scheduler is not None:
                lr_scheduler.step()
            update_time = time.perf_counter() - start_time
            train_tracker.loss = loss_val
            train_tracker.grad_norm = grad_norm
            train_tracker.lr = optimizer.param_groups[0]["lr"]
            train_tracker.dataloading_s = data_loading_time
            train_tracker.update_s = update_time
            if "loss_action" in output_dict:
                train_tracker.loss_action = output_dict["loss_action"]
            if "loss_gen" in output_dict:
                train_tracker.loss_gen = output_dict["loss_gen"]
            metrics_history.append(
                {
                    "loss": loss_val,
                    "grad_norm": grad_norm,
                    "lr": optimizer.param_groups[0]["lr"],
                    "dataloading_s": data_loading_time,
                    "update_s": update_time,
                    "loss_action": output_dict.get("loss_action"),
                    "loss_gen": output_dict.get("loss_gen"),
                }
            )
            train_tracker.step()
            del batch, loss_val, output_dict
    avg_metrics = {
        "loss": sum((m["loss"] for m in metrics_history)) / len(metrics_history),
        "grad_norm": sum((m["grad_norm"] for m in metrics_history))
        / len(metrics_history),
        "lr": sum((m["lr"] for m in metrics_history)) / len(metrics_history),
        "dataloading_s": sum((m["dataloading_s"] for m in metrics_history))
        / len(metrics_history),
        "update_s": sum((m["update_s"] for m in metrics_history))
        / len(metrics_history),
    }
    if (
        "loss_action" in metrics_history[0]
        and metrics_history[0]["loss_action"] is not None
    ):
        avg_metrics["loss_action"] = sum(
            (m.get("loss_action", 0) for m in metrics_history)
        ) / len(metrics_history)
    if "loss_gen" in metrics_history[0] and metrics_history[0]["loss_gen"] is not None:
        avg_metrics["loss_gen"] = sum(
            (m.get("loss_gen", 0) for m in metrics_history)
        ) / len(metrics_history)
    model_state = get_trainable_weights(policy)
    return {"metrics": avg_metrics, "model_state": model_state}


def get_moe_params(policy):
    """
    Get MoE-specific parameters for the separate optimizer:
    - Router weights (lora_router)
    - Expert LoRA weights (lora_A.0, lora_B.1, etc.)
    - State projection LoRA weights (state_proj_lora_A_moe)
    - Full fine-tuning parameters (action_in_proj, action_out_proj, action_time_mlp)

    Note: Uses PEFT RoboFL with lora_A/lora_B ModuleDict.
    """
    import logging

    logger = logging.getLogger()
    router_params = []
    expert_lora_params = []
    state_proj_params = []
    action_params = []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_router" in name:
            router_params.append(param)
        elif ".lora_A." in name or ".lora_B." in name:
            expert_lora_params.append(param)
        elif "state_proj_lora_A_moe" in name or "state_proj_lora_B_moe" in name:
            state_proj_params.append(param)
        elif "state_proj_router" in name:
            state_proj_params.append(param)
        elif (
            any(
                (
                    x in name
                    for x in ["action_in_proj", "action_out_proj", "action_time_mlp"]
                )
            )
            and "weight" in name
        ):
            action_params.append(param)
    logger.info(f"[get_moe_params] Router params: {len(router_params)}")
    logger.info(f"[get_moe_params] Expert LoRA params: {len(expert_lora_params)}")
    logger.info(f"[get_moe_params] State proj params: {len(state_proj_params)}")
    logger.info(f"[get_moe_params] Action params: {len(action_params)}")
    if router_params:
        sample_router = [
            n
            for n, p in policy.named_parameters()
            if id(p) in {id(x) for x in router_params}
        ][:2]
        logger.info(f"[get_moe_params] Router sample: {sample_router}")
    if expert_lora_params:
        expert_ids = {id(x) for x in expert_lora_params}
        sample_expert = [
            n for n, p in policy.named_parameters() if id(p) in expert_ids
        ][:3]
        logger.info(f"[get_moe_params] Expert LoRA sample: {sample_expert}")
    if state_proj_params:
        state_ids = {id(x) for x in state_proj_params}
        sample_state = [n for n, p in policy.named_parameters() if id(p) in state_ids][
            :3
        ]
        logger.info(f"[get_moe_params] State proj sample: {sample_state}")
    return router_params + expert_lora_params + state_proj_params + action_params


def create_moe_optimizer(policy, optimizer_config):
    """
    Create a separate optimizer for MoE parameters (router + experts).
    Uses the same LR as client optimizer (no 2x).
    """
    moe_params = get_moe_params(policy)
    if not moe_params:
        return None
    opt_config = deepcopy(optimizer_config)
    optimizer = opt_config.build(moe_params)
    return optimizer


def debug_router_stats(policy, step, log_freq=10):
    """Debug function to print router selection statistics and expert usage distribution.

    This monitors the MoE routing to detect:
    - Expert collapse (one expert dominates)
    - Unbalanced expert usage
    - Router weight instability
    """
    import logging

    logger = logging.getLogger()
    if step % log_freq != 0:
        return
    if hasattr(policy, "model"):
        target_model = policy.model
    else:
        target_model = policy
    all_expert_counts = {}
    total_selections = 0
    num_layers = 0
    num_layers_with_counts = 0
    try:
        for name, module in target_model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                num_layers += 1
                has_counts_attr = hasattr(module, "_expert_usage_counts")
                counts_attr = getattr(module, "_expert_usage_counts", None)
                if has_counts_attr and counts_attr is not None:
                    num_layers_with_counts += 1
                    counts = counts_attr.cpu()
                    for exp_id in range(len(counts)):
                        if exp_id not in all_expert_counts:
                            all_expert_counts[exp_id] = 0
                        all_expert_counts[exp_id] += counts[exp_id].item()
                        total_selections += counts[exp_id].item()
                else:
                    pass
        if num_layers > 0 and total_selections == 0:
            logger.info(
                f"[MoE Monitor] Step {step}: {num_layers} MoE layers, {num_layers_with_counts} with counts, no selections yet"
            )
        if num_layers > 0:
            logger.info(f"[MoE Monitor] Step {step}: {num_layers} MoE layers")
            if total_selections > 0:
                num_experts = len(all_expert_counts)
                usage_rates = {
                    exp_id: count / total_selections
                    for exp_id, count in all_expert_counts.items()
                }
                mean_usage = 1.0 / num_experts if num_experts > 0 else 0
                variance = (
                    sum(((rate - mean_usage) ** 2 for rate in usage_rates.values()))
                    / num_experts
                )
                std_dev = variance**0.5
                sorted_usage = sorted(
                    usage_rates.items(), key=lambda x: x[1], reverse=True
                )
                most_used = sorted_usage[0]
                least_used = sorted_usage[-1]
                logger.info(
                    f"[MoE Monitor] Step {step}: {num_layers} MoE layers, {total_selections} total selections"
                )
                logger.info(
                    f"[MoE Monitor] Expert usage distribution (uniform={mean_usage * 100:.1f}%):"
                )
                for exp_id in sorted(all_expert_counts.keys()):
                    count = all_expert_counts[exp_id]
                    rate = usage_rates[exp_id]
                    deviation = (rate - mean_usage) * 100
                    bar = "█" * int(rate * 50)
                    logger.info(
                        f"  Expert {exp_id}: {rate * 100:5.1f}% ({count:6d}) [{bar}] {deviation:+.1f}%"
                    )
                logger.info(
                    f"[MoE Monitor] Balance: std={std_dev * 100:.2f}%, most={most_used[0]}({most_used[1] * 100:.1f}%), least={least_used[0]}({least_used[1] * 100:.1f}%)"
                )
                if std_dev > 0.2:
                    logger.warning(
                        f"[MoE Monitor] WARNING: Expert usage severely imbalanced! (std={std_dev * 100:.1f}%)"
                    )
                if most_used[1] > 0.8:
                    logger.warning(
                        f"[MoE Monitor] WARNING: Expert collapse! Expert {most_used[0]} used {most_used[1] * 100:.1f}%"
                    )
            else:
                logger.info(
                    f"[MoE Monitor] Step {step}: No expert usage counts yet (counts will accumulate)"
                )
        if step == 0 or step % (log_freq * 10) == 0:
            router_count = 0
            for name, module in target_model.named_modules():
                if hasattr(module, "lora_router") and module.lora_router is not None:
                    router_weight = module.lora_router.data
                    weight_norm = router_weight.norm().item()
                    router_std = router_weight.std().item()
                    router_max = router_weight.abs().max().item()
                    logger.info(
                        f"[MoE Router] Step {step} router_{router_count}: norm={weight_norm:.4f}, std={router_std:.4f}, max={router_max:.4f}"
                    )
                    router_count += 1
    except Exception as e:
        import traceback

        logger.warning(f"[MoE Monitor] Error: {e}")


def _unwrap_policy_model(policy):
    if hasattr(policy, "module"):
        policy = policy.module
    return policy.model if hasattr(policy, "model") else policy


_ROUTER_AGG_MASK_WARNED: set[str] = set()


def _router_valid_mask(
    target_model, module_name: str, batch: dict, num_rows: int, device: torch.device
):
    if "und_expert" in module_name:
        mask = batch.get("observation.attention_mask")
        if mask is None:
            return None
        mask = mask.to(device=device, dtype=torch.bool).reshape(-1)
    elif "gen_expert" in module_name:
        feature_shape = getattr(target_model, "cosmos_feat_shape", None)
        image_masks = [batch.get(f"observation.images.image{i}_mask") for i in range(3)]
        if feature_shape is None or any((mask is None for mask in image_masks)):
            return None
        batch_size, num_views, num_frames, _, height, width = feature_shape
        image_masks = [mask.reshape(batch_size, -1)[:, 0] for mask in image_masks]
        view_mask = torch.stack(image_masks, dim=1).to(device=device, dtype=torch.bool)
        if tuple(view_mask.shape) != (batch_size, num_views):
            return None
        mask = (
            view_mask[:, :, None, None, None]
            .expand(batch_size, num_views, num_frames, height, width)
            .reshape(-1)
        )
    elif "act_expert" in module_name:
        return torch.ones((num_rows,), device=device, dtype=torch.bool)
    else:
        return torch.ones((num_rows,), device=device, dtype=torch.bool)
    if mask.numel() != num_rows:
        return None
    return mask


def _normalized_entropy(weights: torch.Tensor) -> torch.Tensor:
    if weights.numel() <= 1:
        return weights.new_ones(())
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum()
    return entropy / torch.log(weights.new_tensor(float(weights.numel())))


def mean_router_aggregation_weights(
    expert_weights: dict[str, torch.Tensor] | None, num_experts: int
) -> tuple[int, torch.Tensor | None]:
    if not expert_weights:
        return (0, None)
    vectors = [
        weights.detach().float().cpu().reshape(-1)
        for weights in expert_weights.values()
        if weights.numel() == num_experts
    ]
    if not vectors:
        return (0, None)
    return (len(vectors), torch.stack(vectors).mean(dim=0))


def _unwrap_model_for_robofl(policy):
    if hasattr(policy, "module"):
        policy = policy.module
    if hasattr(policy, "_orig_mod"):
        policy = policy._orig_mod
    return policy


def accumulate_pcea_scores(
    policy, score_sums: dict[str, torch.Tensor], sample_counts: dict[str, int]
) -> None:
    target_policy = _unwrap_model_for_robofl(policy)
    score_getter = getattr(target_policy, "get_last_pcea_scores", None)
    count_getter = getattr(target_policy, "get_last_pcea_counts", None)
    if score_getter is None or count_getter is None:
        return
    counts = count_getter()
    for name, scores in score_getter().items():
        count = int(counts.get(name, 0))
        if count <= 0:
            continue
        scores = scores.detach().float().cpu().reshape(-1)
        if name not in score_sums:
            score_sums[name] = torch.zeros_like(scores)
        score_sums[name].add_(scores)
        sample_counts[name] = sample_counts.get(name, 0) + count


def clear_robofl_caches(policy) -> None:
    target_policy = _unwrap_model_for_robofl(policy)
    clearer = getattr(target_policy, "clear_robofl_router_caches", None)
    if clearer is not None:
        clearer()


def finalize_pcea_scores(
    score_sums: dict[str, torch.Tensor],
    sample_counts: dict[str, int],
    num_experts: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if not score_sums:
        raise RuntimeError(
            "PCEA is enabled but no path-consensus scores were collected"
        )
    if dist.is_initialized() and dist.get_world_size() > 1:
        gathered_keys = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_keys, sorted(score_sums.keys()))
        all_keys = sorted({key for rank_keys in gathered_keys for key in rank_keys})
    else:
        all_keys = sorted(score_sums.keys())
    if not all_keys:
        raise RuntimeError(
            "PCEA is enabled but distributed score synchronization produced no module keys"
        )
    normalized = {}
    mean_agreements = {}
    for name in all_keys:
        scores = score_sums.get(name)
        if scores is None:
            scores = torch.zeros(num_experts, dtype=torch.float32)
        scores = scores.to(device=device, dtype=torch.float32).reshape(-1)
        if scores.numel() != num_experts:
            raise RuntimeError(
                f"PCEA score shape mismatch for {name}: expected {num_experts}, got {scores.numel()}"
            )
            continue
        count = torch.tensor(
            float(sample_counts.get(name, 0)), device=device, dtype=torch.float32
        )
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        total_score = scores.sum()
        if (
            float(count.item()) <= 0.0
            or float(total_score.item()) <= 0.0
            or (not bool(torch.isfinite(scores).all()))
        ):
            raise RuntimeError(
                f"PCEA received invalid consensus evidence for {name}: count={float(count.item())}, total_score={float(total_score.item())}"
            )
        weights, mean_agreement = path_consensus_expert_weights(scores, count)
        normalized[name] = weights.detach().cpu()
        mean_agreements[name] = float(mean_agreement.item())
    if not normalized:
        raise RuntimeError("PCEA did not produce any expert aggregation weights")
    return (normalized, mean_agreements)


def get_pcea_eligible_module_names(policy) -> set[str]:
    """Return U/G/A RoboFL modules that must receive PCEA weights."""
    target_model = _unwrap_policy_model(policy)
    eligible = set()
    for name, module in target_model.named_modules():
        if not any(
            (marker in name for marker in ("und_expert.", "gen_expert.", "act_expert."))
        ):
            continue
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        expert_keys = [
            key for key in module.lora_A if str(key).isdigit() and key in module.lora_B
        ]
        if len(expert_keys) > 1:
            eligible.add(name)
    return eligible


def clear_router_runtime_caches(policy) -> None:
    """Drop non-parameter runtime tensors that can keep CUDA memory alive across phases."""
    target_model = _unwrap_policy_model(policy)
    model_attrs = [
        "_last_state_proj_router_probs",
        "_state_proj_router_observables",
        "_last_phi_features",
        "state_proj_aux_loss",
    ]
    for attr in model_attrs:
        if hasattr(target_model, attr):
            setattr(target_model, attr, None)
    module_attrs = ["_last_router_observables", "aux_loss"]
    for module in target_model.modules():
        for attr in module_attrs:
            if hasattr(module, attr):
                setattr(module, attr, None)


def sync_router_gradients(model):
    """
    同步所有rank上router参数的梯度（用于分布式MoE训练）。

    在load balancing loss的backward之后调用，确保所有rank的router梯度一致。
    """
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    world_size = dist.get_world_size()
    if hasattr(model, "model"):
        target_model = model.model
    else:
        target_model = model
    for module in target_model.modules():
        if hasattr(module, "lora_router") and module.lora_router is not None:
            if module.lora_router.grad is not None:
                dist.all_reduce(module.lora_router.grad, op=dist.ReduceOp.SUM)
                module.lora_router.grad /= world_size
    if (
        hasattr(target_model, "state_proj_router")
        and target_model.state_proj_router.grad is not None
    ):
        dist.all_reduce(target_model.state_proj_router.grad, op=dist.ReduceOp.SUM)
        target_model.state_proj_router.grad /= world_size


def run_moe_training(
    policy,
    dl_iter,
    optimizer,
    cfg,
    fl_cfg,
    lr_scheduler=None,
    local_rank=0,
    wandb_logger=None,
    global_start_step=0,
):
    """
    Run MoE training (router + expert weights) as a unique client.

    This trains the router network and expert weights in MoE mode,
    using a separate optimizer for MoE-specific parameters.
    """
    import logging

    logger = logging.getLogger()
    policy.train()
    moe_steps = fl_cfg.get("moe_steps", 50)
    batch_size = cfg.batch_size
    device = next(policy.parameters()).device
    grad_clip_norm = cfg.optimizer.grad_clip_norm
    load_balance_weight = fl_cfg.get("moe_load_balance_weight", 0.1)
    debug_freq = fl_cfg.get("moe_debug_freq", 10)

    def log_memory(prefix=""):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            logger.info(
                f"[Memory {prefix}] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Max: {max_allocated:.2f}GB"
            )

    torch.cuda.reset_peak_memory_stats(device)
    log_memory("init")
    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "loss_action": AverageMeter("loss_action", ":.3f"),
        "loss_gen": AverageMeter("loss_gen", ":.3f"),
        "loss_aux": AverageMeter("loss_lb", ":.3f"),
        "loss_aux_weighted": AverageMeter("loss_lb_w", ":.3f"),
        "loss_fard": AverageMeter("loss_fard", ":.3f"),
        "loss_fard_weighted": AverageMeter("loss_fard_w", ":.3f"),
        "fard_confidence": AverageMeter("fard_conf", ":.3f"),
        "fard_ug_agreement": AverageMeter("fard_agree", ":.3f"),
        "fard_reliability": AverageMeter("fard_rel", ":.3f"),
        "fard_js_fg_a": AverageMeter("fard_js", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    metrics_history = []
    optimizer.zero_grad()
    log_memory("after_optimizer_zero")
    for step in range(moe_steps):
        start_time = time.perf_counter()
        dataloading_start = start_time
        try:
            log_memory(f"step{step}_start")
            batch = next(dl_iter)
            batch = move_batch_to_device(batch, device)
            log_memory(f"step{step}_after_load")
            dataloading_time = time.perf_counter() - dataloading_start
            policy.train()
            log_memory(f"step{step}_before_forward")
            loss, output_dict = policy.forward(batch)
            log_memory(f"step{step}_after_forward")
            log_memory(f"step{step}_after_compute_loss")
            t3 = time.perf_counter()
            loss.backward()
            t_backward = time.perf_counter() - t3
            if step == 0 and 0 > 0:
                logger.info(
                    "[AffordanceRouterLeadIn] Lead-in complete; restored joint router-expert training"
                )
            if grad_clip_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), grad_clip_norm
                )
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), 1e309, error_if_nonfinite=False
                )
            grad_norm = grad_norm.item()
            log_memory(f"step{step}_after_gradclip")
            optimizer.step()
            optimizer.zero_grad()
            if lr_scheduler is not None:
                lr_scheduler.step()
            update_time = time.perf_counter() - start_time
            train_metrics["loss"].update(loss.item())
            train_metrics["loss_action"].update(output_dict.get("loss_action", 0.0))
            train_metrics["loss_gen"].update(output_dict.get("loss_gen", 0.0))
            train_metrics["loss_aux"].update(output_dict.get("loss_aux", 0.0))
            train_metrics["loss_aux_weighted"].update(
                output_dict.get("loss_aux_weighted", 0.0)
            )
            train_metrics["loss_fard"].update(output_dict.get("loss_fard", 0.0))
            train_metrics["loss_fard_weighted"].update(
                output_dict.get("loss_fard_weighted", 0.0)
            )
            train_metrics["fard_confidence"].update(
                output_dict.get("fard_confidence", 0.0)
            )
            train_metrics["fard_ug_agreement"].update(
                output_dict.get("fard_ug_agreement", 0.0)
            )
            train_metrics["fard_reliability"].update(
                output_dict.get("fard_reliability", 0.0)
            )
            train_metrics["fard_js_fg_a"].update(output_dict.get("fard_js_fg_a", 0.0))
            train_metrics["grad_norm"].update(grad_norm)
            train_metrics["lr"].update(optimizer.param_groups[0]["lr"])
            train_metrics["update_s"].update(update_time)
            train_metrics["dataloading_s"].update(dataloading_time)
            metrics_history.append(
                {
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "lr": optimizer.param_groups[0]["lr"],
                    "update_s": update_time,
                    "loss_action": output_dict.get("loss_action"),
                    "loss_gen": output_dict.get("loss_gen"),
                    "loss_aux": output_dict.get("loss_aux", 0.0),
                    "loss_aux_weighted": output_dict.get("loss_aux_weighted", 0.0),
                    "loss_fard": output_dict.get("loss_fard", 0.0),
                    "loss_fard_weighted": output_dict.get("loss_fard_weighted", 0.0),
                    "fard_confidence": output_dict.get("fard_confidence", 0.0),
                    "fard_ug_agreement": output_dict.get("fard_ug_agreement", 0.0),
                    "fard_reliability": output_dict.get("fard_reliability", 0.0),
                    "fard_js_fg_a": output_dict.get("fard_js_fg_a", 0.0),
                }
            )
            del batch, loss, output_dict
        except Exception as e:
            logger.warning(
                f"[Rank {local_rank}] MoE training error at step {step}: {e}"
            )
            break
    avg_metrics = {
        "loss": train_metrics["loss"].avg,
        "loss_action": train_metrics["loss_action"].avg,
        "loss_gen": train_metrics["loss_gen"].avg,
        "loss_aux": train_metrics["loss_aux"].avg,
        "loss_aux_weighted": train_metrics["loss_aux_weighted"].avg,
        "loss_fard": train_metrics["loss_fard"].avg,
        "loss_fard_weighted": train_metrics["loss_fard_weighted"].avg,
        "fard_confidence": train_metrics["fard_confidence"].avg,
        "fard_ug_agreement": train_metrics["fard_ug_agreement"].avg,
        "fard_reliability": train_metrics["fard_reliability"].avg,
        "fard_js_fg_a": train_metrics["fard_js_fg_a"].avg,
        "grad_norm": train_metrics["grad_norm"].avg,
        "lr": train_metrics["lr"].avg,
    }
    return {"metrics": avg_metrics}


def run_moe_training_distributed(
    policy, dataset, optimizer, cfg, fl_cfg, accelerator, lr_scheduler=None
):
    """
    Run distributed MoE training using Accelerator for DDP.

    This trains the router network and expert weights in true distributed mode,
    where all GPUs collaboratively train a single MoE model using data parallelism.

    Args:
        policy: The MoE policy model (will be wrapped by accelerator)
        dataset: The dataset for MoE training (will be sharded across ranks)
        optimizer: Optimizer for MoE parameters
        cfg: Training configuration
        fl_cfg: FL configuration with MoE parameters
        accelerator: Accelerator instance for distributed training
        lr_scheduler: Optional learning rate scheduler

    Returns:
        Dictionary with average metrics
    """
    import logging
    from torch.utils.data import DistributedSampler
    from accelerate.utils import send_to_device
    from lerobot.datasets.utils import cycle

    logger = logging.getLogger()
    is_main_process = accelerator.is_main_process
    policy.train()
    moe_steps = fl_cfg.get("moe_steps", 50)
    moe_batch_size = fl_cfg.get("moe_batch_size", 1)
    batch_size = moe_batch_size
    grad_clip_norm = cfg.optimizer.grad_clip_norm
    load_balance_weight = fl_cfg.get("moe_load_balance_weight", 0.1)
    debug_freq = fl_cfg.get("moe_debug_freq", 10)
    log_freq = fl_cfg.get("log_freq", 10)
    sampler = DistributedSampler(
        dataset,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        shuffle=True,
        drop_last=True,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
        num_workers=cfg.num_workers
        if hasattr(cfg, "num_workers") and cfg.num_workers > 0
        else 4,
        prefetch_factor=2,
    )
    dataloader_iter = iter(cycle(dataloader))
    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "loss_action": AverageMeter("loss_action", ":.3f"),
        "loss_gen": AverageMeter("loss_gen", ":.3f"),
        "loss_aux": AverageMeter("loss_lb", ":.3f"),
        "loss_aux_weighted": AverageMeter("loss_lb_w", ":.3f"),
        "loss_fard": AverageMeter("loss_fard", ":.3f"),
        "loss_fard_weighted": AverageMeter("loss_fard_w", ":.3f"),
        "fard_confidence": AverageMeter("fard_conf", ":.3f"),
        "fard_ug_agreement": AverageMeter("fard_agree", ":.3f"),
        "fard_reliability": AverageMeter("fard_rel", ":.3f"),
        "fard_js_fg_a": AverageMeter("fard_js", ":.3f"),
        "lambda_fard_effective": AverageMeter("fard_lam", ":.3e"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    metrics_history = []
    optimizer.zero_grad()
    device = accelerator.device
    pcea_enabled = bool(getattr(cfg.policy, "enable_pcea", False))
    pcea_score_sums = {} if pcea_enabled else None
    pcea_sample_counts = {} if pcea_score_sums is not None else None
    moe_profiling = fl_cfg.get("moe_profiling", False)
    if moe_profiling:
        logger.info("[MoE] Enabling profiling in PEFT RoboFL layers")
        from peft.tuners.lora.layer import set_robofl_config

        set_robofl_config(profiling_enabled=True)
    for step in range(moe_steps):
        start_time = time.perf_counter()
        t_dataloader = 0
        t_forward = 0
        t_lb_loss = 0
        t_backward = 0
        t_sync_router = 0
        t_grad_clip = 0
        t_optimizer = 0
        dataloading_start = start_time
        try:
            t0 = time.perf_counter()
            batch = next(dataloader_iter)
            batch = send_to_device(batch, device, non_blocking=True)
            t_dataloader = time.perf_counter() - t0
            t1 = time.perf_counter()
            policy.train()
            with accelerator.autocast():
                loss, output_dict = policy.forward(batch)
            t_forward = time.perf_counter() - t1
            if pcea_score_sums is not None:
                accumulate_pcea_scores(policy, pcea_score_sums, pcea_sample_counts)
            t3 = time.perf_counter()
            accelerator.backward(loss)
            t_backward = time.perf_counter() - t3
            if is_main_process and step == 0 and (0 > 0):
                logger.info(
                    "[AffordanceRouterLeadIn] Lead-in complete; restored joint router-expert training"
                )
            if is_main_process and step % 20 == 0:
                grad_count = sum((1 for p in policy.parameters() if p.grad is not None))
                logger.info(
                    f"[Backward-Debug] step={step} backward_time={t_backward:.3f}s grads_computed={grad_count}"
                )
            t_sync_router = 0
            t5 = time.perf_counter()
            if grad_clip_norm > 0:
                grad_norm = accelerator.clip_grad_norm_(
                    policy.parameters(), grad_clip_norm
                )
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), 1e309, error_if_nonfinite=False
                )
            grad_norm = grad_norm.item()
            t_grad_clip = time.perf_counter() - t5
            t6 = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad()
            t_optimizer = time.perf_counter() - t6
            if lr_scheduler is not None:
                lr_scheduler.step()
            clear_robofl_caches(policy)
            update_time = time.perf_counter() - start_time
            if is_main_process and step % 10 == 0:
                logger.info(
                    f"[MoE-Timing] Step {step}: data={t_dataloader:.3f}s forward={t_forward:.3f}s lb_loss={t_lb_loss:.3f}s backward={t_backward:.3f}s sync_router={t_sync_router:.3f}s grad_clip={t_grad_clip:.3f}s optimizer={t_optimizer:.3f}s total={update_time:.3f}s"
                )
            train_metrics["loss"].update(loss.item())
            train_metrics["loss_action"].update(output_dict.get("loss_action", 0.0))
            train_metrics["loss_gen"].update(output_dict.get("loss_gen", 0.0))
            train_metrics["loss_aux"].update(output_dict.get("loss_aux", 0.0))
            train_metrics["loss_aux_weighted"].update(
                output_dict.get("loss_aux_weighted", 0.0)
            )
            train_metrics["loss_fard"].update(output_dict.get("loss_fard", 0.0))
            train_metrics["loss_fard_weighted"].update(
                output_dict.get("loss_fard_weighted", 0.0)
            )
            train_metrics["fard_confidence"].update(
                output_dict.get("fard_confidence", 0.0)
            )
            train_metrics["fard_ug_agreement"].update(
                output_dict.get("fard_ug_agreement", 0.0)
            )
            train_metrics["fard_reliability"].update(
                output_dict.get("fard_reliability", 0.0)
            )
            train_metrics["fard_js_fg_a"].update(output_dict.get("fard_js_fg_a", 0.0))
            train_metrics["lambda_fard_effective"].update(
                output_dict.get("lambda_fard_effective", 0.0)
            )
            train_metrics["grad_norm"].update(grad_norm)
            train_metrics["lr"].update(optimizer.param_groups[0]["lr"])
            train_metrics["update_s"].update(update_time)
            train_metrics["dataloading_s"].update(t_dataloader)
            metrics_history.append(
                {
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "lr": optimizer.param_groups[0]["lr"],
                    "update_s": update_time,
                    "loss_action": output_dict.get("loss_action"),
                    "loss_gen": output_dict.get("loss_gen"),
                    "loss_aux": output_dict.get("loss_aux", 0.0),
                    "loss_aux_weighted": output_dict.get("loss_aux_weighted", 0.0),
                    "loss_fard": output_dict.get("loss_fard", 0.0),
                    "loss_fard_weighted": output_dict.get("loss_fard_weighted", 0.0),
                    "fard_confidence": output_dict.get("fard_confidence", 0.0),
                    "fard_ug_agreement": output_dict.get("fard_ug_agreement", 0.0),
                    "fard_reliability": output_dict.get("fard_reliability", 0.0),
                    "fard_js_fg_a": output_dict.get("fard_js_fg_a", 0.0),
                    "lambda_fard_effective": output_dict.get(
                        "lambda_fard_effective", 0.0
                    ),
                }
            )
            agg_weight_summary = None
            if is_main_process and step % log_freq == 0:
                agg_weights_text = (
                    [round(float(value), 4) for value in agg_weight_summary.tolist()]
                    if agg_weight_summary is not None
                    else []
                )
            del batch, loss, output_dict
        except Exception as e:
            logger.exception(
                f"[MoE-Dist] Training error at step {step}; aborting the round: {e}"
            )
            raise
        if step % log_freq == 0:
            accelerator.wait_for_everyone()
    avg_metrics = {
        "loss": train_metrics["loss"].avg,
        "loss_action": train_metrics["loss_action"].avg,
        "loss_gen": train_metrics["loss_gen"].avg,
        "loss_aux": train_metrics["loss_aux"].avg,
        "loss_aux_weighted": train_metrics["loss_aux_weighted"].avg,
        "loss_fard": train_metrics["loss_fard"].avg,
        "loss_fard_weighted": train_metrics["loss_fard_weighted"].avg,
        "fard_confidence": train_metrics["fard_confidence"].avg,
        "fard_ug_agreement": train_metrics["fard_ug_agreement"].avg,
        "fard_reliability": train_metrics["fard_reliability"].avg,
        "fard_js_fg_a": train_metrics["fard_js_fg_a"].avg,
        "lambda_fard_effective": train_metrics["lambda_fard_effective"].avg,
        "grad_norm": train_metrics["grad_norm"].avg,
        "lr": train_metrics["lr"].avg,
    }
    pcea_expert_weights = None
    pcea_mean_agreements = {}
    if pcea_score_sums is not None:
        pcea_expert_weights, pcea_mean_agreements = finalize_pcea_scores(
            pcea_score_sums,
            pcea_sample_counts,
            num_experts=int(cfg.policy.robofl_num_experts),
            device=device,
        )
        if is_main_process and pcea_expert_weights:
            logger.info(
                f"[PCEA] Finalized path-consensus expert weights for {len(pcea_expert_weights)} modules"
            )
            for layer_name, weights in list(pcea_expert_weights.items())[:3]:
                uniform = torch.full_like(weights, 1.0 / float(weights.numel()))
                logger.info(
                    f"[PCEA] {layer_name}: agreement={pcea_mean_agreements[layer_name]:.4f} entropy={float(_normalized_entropy(weights)):.4f} uniform_l1={float((weights - uniform).abs().sum()):.4f} weights={[round(float(v), 4) for v in weights.tolist()]}"
                )
        if pcea_mean_agreements:
            avg_metrics["pcea_mean_agreement"] = sum(
                pcea_mean_agreements.values()
            ) / len(pcea_mean_agreements)
            pcea_entropies = [
                float(_normalized_entropy(weights))
                for weights in pcea_expert_weights.values()
            ]
            pcea_uniform_l1 = []
            for weights in pcea_expert_weights.values():
                uniform = torch.full_like(weights, 1.0 / float(weights.numel()))
                pcea_uniform_l1.append(float((weights - uniform).abs().sum()))
            avg_metrics["pcea_weight_entropy"] = sum(pcea_entropies) / len(
                pcea_entropies
            )
            avg_metrics["pcea_uniform_l1"] = sum(pcea_uniform_l1) / len(pcea_uniform_l1)
    if is_main_process:
        aggregation_weights_for_summary = pcea_expert_weights
        _, final_agg_weights = mean_router_aggregation_weights(
            aggregation_weights_for_summary,
            num_experts=int(cfg.policy.robofl_num_experts),
        )
        final_agg_weights_text = (
            [round(float(value), 4) for value in final_agg_weights.tolist()]
            if final_agg_weights is not None
            else []
        )
        if moe_profiling:
            from peft.tuners.lora.layer import get_moe_profiling_stats

            stats = get_moe_profiling_stats(policy)
            total = stats["total"]
            if total["calls"] > 0:
                logger.info("=" * 80)
                logger.info("[MoE-Prof-Summary] Aggregated over all steps:")
                logger.info(f"  Total RoboFL layers: {len(stats['per_layer_type'])}")
                logger.info(f"  Total calls: {total['calls']}")
                logger.info(f"  Total MoE time: {total['total']:.3f}s")
                logger.info(
                    f"    - base_layer:  {total['base']:.3f}s ({100 * total['base'] / total['total']:.1f}%)"
                )
                logger.info(
                    f"    - router:      {total['router']:.3f}s ({100 * total['router'] / total['total']:.1f}%)"
                )
                logger.info(
                    f"    - expert_calc: {total['expert']:.3f}s ({100 * total['expert'] / total['total']:.1f}%)"
                )
                logger.info(
                    f"    - gather:       {total['gather']:.3f}s ({100 * total['gather'] / total['total']:.1f}%)"
                )
                logger.info(
                    f"  Avg per call: {total['total'] / total['calls'] * 1000:.2f}ms"
                )
                logger.info("=" * 80)
    clear_router_runtime_caches(policy)
    return {
        "metrics": avg_metrics,
        "router_expert_weights": None,
        "pcea_expert_weights": pcea_expert_weights,
        "pcea_mean_agreements": pcea_mean_agreements,
    }


@parser.wrap()
def fl_train(cfg: TrainPipelineConfig):
    """Main federated learning + RoboFL training function."""
    local_rank, world_size = setup_distributed()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    formatter = logging.Formatter(f"[rank{local_rank}] %(asctime)s - %(message)s")
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    fl_cfg = get_fl_config()
    if fl_cfg["num_gpus"] != world_size:
        raise ValueError("NUM_GPUS must equal the launched process count")
    cfg.validate()
    if local_rank == 0:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        write_json({**fl_cfg, "enable_fard": cfg.policy.enable_fard,
                    "enable_pcea": cfg.policy.enable_pcea,
                    "robofl_num_experts": cfg.policy.robofl_num_experts,
                    "robofl_router_top_k": cfg.policy.robofl_router_top_k},
                   cfg.output_dir / "robofl_run_config.json")
    cfg.optimizer = cfg.policy.get_optimizer_preset()
    cfg.scheduler = cfg.policy.get_scheduler_preset()
    num_clients = fl_cfg["num_clients"]
    client_gpus = fl_cfg["client_gpus"]
    validate_client_gpus(
        client_gpus,
        world_size,
        num_clients,
        int(cfg.policy.robofl_num_experts),
        cfg.batch_size,
    )
    if fl_cfg.get("sequential_clients", False):
        validate_sequential_clients(
            world_size, num_clients, int(cfg.policy.robofl_num_experts), cfg.batch_size
        )
    client_group = None
    client_group_rank = 0
    if client_gpus == 2:
        client_group, grouped_client_id, client_group_rank = create_client_group()
    if not bool(getattr(cfg.policy, "use_robofl", False)):
        raise ValueError("The RoboFL trainer requires use_robofl=True.")
    if int(cfg.policy.robofl_num_experts) != num_clients:
        raise ValueError(
            f"The original federated RoboFL mapping requires one server expert slot per client: robofl_num_experts={cfg.policy.robofl_num_experts}, num_clients={num_clients}."
        )
    if local_rank == 0:
        logger.info("=" * 60)
        logger.info("ROBOTWIN FEDERATED LEARNING + RoboFL")
        logger.info("=" * 60)
        logger.info(pformat(fl_cfg))
        logger.info(f"World size: {world_size}, Num clients: {num_clients}")
        logger.info(f"MoE steps per round: {fl_cfg.get('moe_steps', 50)}")
    set_seed(fl_cfg["seed"])
    torch.backends.cudnn.benchmark = True
    wandb_logger = None
    if local_rank == 0 and cfg.wandb.enable and cfg.wandb.project:
        logger.info("Initializing WandB for FL+MoE training...")
        wandb_logger = WandBLogger(cfg)
        logger.info("WandB initialized successfully!")
    if local_rank == 0:
        logger.info("Creating dataset")
    dataset, data_stats = make_dataset(cfg)
    if world_size > 1:
        dist.barrier()
    if world_size > 1:
        if local_rank == 0:
            all_data_stats = [None] * world_size
            dist.gather_object(data_stats, all_data_stats, dst=0)
        else:
            dist.gather_object(data_stats, None, dst=0)
    else:
        all_data_stats = [data_stats]
    if local_rank == 0:
        merged_data_stats = {}
        for rank_stats in all_data_stats:
            if rank_stats is not None:
                merged_data_stats.update(rank_stats)
        data_stats = merged_data_stats
    else:
        data_stats = None
    num_gpus = fl_cfg["num_gpus"]
    my_client_ids = assign_clients_to_gpu(local_rank, num_gpus, num_clients)
    if client_gpus == 2:
        my_client_ids = [grouped_client_id]
    contributing_client_ids = my_client_ids if client_group_rank == 0 else []
    if client_gpus == 2 and local_rank == 0:
        logger.info(
            f"[ClientDDP] groups=[[0,4],[1,5],[2,6],[3,7]], leaders=[0,1,2,3], batch_per_client={cfg.batch_size}, batch_per_rank={cfg.batch_size // 2}; server uses all eight ranks"
        )
    if fl_cfg.get("sequential_clients", False):
        my_client_ids = list(range(num_clients))
        contributing_client_ids = my_client_ids if local_rank == 0 else []
        if local_rank == 0:
            logger.info(
                f"[SequentialClients] clients trained one at a time on all {world_size} ranks; per-rank batch={cfg.batch_size}"
            )
    logger.info(
        f"[Rank {local_rank}] Total clients: {num_clients}, Num GPUs: {num_gpus}"
    )
    logger.info(f"[Rank {local_rank}] Responsible for clients: {my_client_ids}")
    partitioner = create_robottwin_partitioner(
        strategy=fl_cfg["partition_strategy"],
        tasks_per_client=None,
        held_out_tasks=fl_cfg["held_out_tasks"],
        alpha=fl_cfg["dirichlet_alpha"],
    )
    device = torch.device(f"cuda:{local_rank}")
    cfg.policy.device = str(device)
    if local_rank == 0:
        logger.info("Creating client policy (standard LoRA)")
    original_use_robofl = cfg.policy.use_robofl
    original_robofl_num_experts = cfg.policy.robofl_num_experts
    original_robofl_router_top_k = cfg.policy.robofl_router_top_k
    cfg.policy.use_robofl = False
    cfg.policy.use_lora = True
    client_policy = make_policy(cfg=cfg.policy)
    client_policy.to(device)
    logger.info("Creating server policy (RoboFL)")
    cfg.policy.use_robofl = original_use_robofl
    cfg.policy.robofl_num_experts = original_robofl_num_experts
    cfg.policy.robofl_router_top_k = original_robofl_router_top_k
    server_policy = make_policy(cfg=cfg.policy)
    server_policy.to(device)
    moe_module_count = sum(
        hasattr(module, "lora_A") and hasattr(module, "lora_B") and len(module.lora_A) > 1
        for module in server_policy.modules()
    )
    robofl_enabled = moe_module_count > 0
    if robofl_enabled:
        logger.info("RoboFL enabled in %d server policy modules", moe_module_count)
    else:
        logger.warning("No multi-expert LoRA modules found in the server policy")
    policy = client_policy
    if world_size > 1:
        broadcast_model(policy, src_rank=0)
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    initial_lr_scheduler_state = (
        lr_scheduler.state_dict() if lr_scheduler is not None else None
    )
    initial_optimizer_state = move_to_cpu_recursive(optimizer.state_dict())
    client_optimizer_states = {}
    client_scheduler_states = {}
    moe_optimizer_states = None
    moe_optimizer = None
    moe_lr_scheduler = None
    initial_moe_optimizer_state = None
    server_policy_ddp = None
    moe_accelerator = None
    if robofl_enabled:
        logger.info(
            f"[Rank {local_rank}] Creating moe_optimizer and moe_lr_scheduler (global, reused across rounds)"
        )
        router_top_k = getattr(cfg.policy, "robofl_router_top_k", 2)
        logger.info(
            f"[Rank {local_rank}] Setting RoboFL mode with router_top_k={router_top_k}"
        )
        if hasattr(server_policy, "model"):
            server_policy.model.set_lora_mode("robofl")
        else:
            server_policy.set_lora_mode("robofl")
        set_all_experts_trainable(server_policy)
        moe_optimizer = create_moe_optimizer(server_policy, cfg.optimizer)
        moe_lr_scheduler = (
            cfg.scheduler.build(moe_optimizer, cfg.steps)
            if cfg.scheduler is not None
            else None
        )
        if moe_optimizer is not None:
            logger.info(
                f"[Rank {local_rank}] moe_optimizer created with {len(moe_optimizer.param_groups[0]['params'])} params"
            )
            initial_moe_optimizer_state = move_to_cpu_recursive(
                moe_optimizer.state_dict()
            )
        else:
            logger.warning(f"[Rank {local_rank}] No MoE parameters found!")
    if local_rank == 0:
        total_optimizer_params = sum(
            (p.numel() for group in optimizer.param_groups for p in group["params"])
        )
        logger.info(f"[Optimizer] Trainable params: {total_optimizer_params:,}")
    if world_size > 1:
        broadcast_model(policy, src_rank=0)
    if fl_cfg.get("sequential_clients", False):
        round_initial_client_state = get_trainable_weights(client_policy)
    from lerobot.datasets.utils import cycle

    client_dataloaders = {}
    for client_id in my_client_ids:
        ds = partitioner(dataset, num_clients, client_id, fl_cfg["seed"])
        num_workers = (
            cfg.num_workers
            if hasattr(cfg, "num_workers") and cfg.num_workers > 0
            else 4
        )
        prefetch_factor = 2 if num_workers > 0 else None
        if fl_cfg.get("sequential_clients", False):
            sampler = global_client_sampler(ds, local_rank, world_size, fl_cfg["seed"])
            dl = torch.utils.data.DataLoader(
                ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                sampler=sampler,
                pin_memory=True,
                drop_last=False,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
            )
            client_dataloaders[client_id] = iter(cycle_client_batches(dl))
            logger.info(
                f"[Rank {local_rank}] Client {client_id}: {len(ds)} samples initialized"
            )
            continue
        sampler = (
            client_sampler(ds, client_group_rank, fl_cfg["seed"])
            if client_gpus == 2
            else None
        )
        dl = torch.utils.data.DataLoader(
            ds,
            batch_size=cfg.batch_size // client_gpus,
            shuffle=sampler is None,
            sampler=sampler,
            pin_memory=True,
            drop_last=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )
        client_dataloaders[client_id] = iter(
            cycle_client_batches(dl) if client_gpus == 2 else cycle(dl)
        )
        logger.info(
            f"[Rank {local_rank}] Client {client_id}: {len(ds)} samples initialized"
        )
    if robofl_enabled:
        if fl_cfg["partition_strategy"] == "robofl_category":
            logger.info(
                f"[Rank {local_rank}] Creating MoE dataloader (RoboFL residual server tasks)"
            )
            server_partitioner = create_robottwin_partitioner(strategy="robofl_server")
            moe_dataset = server_partitioner(dataset, num_clients, 0, fl_cfg["seed"])
        else:
            logger.info(
                f"[Rank {local_rank}] Creating MoE dataloader ({fl_cfg['partition_strategy']} server holdout)"
            )
            moe_dataset = partitioner(
                dataset, num_clients + 1, num_clients, fl_cfg["seed"]
            )
        moe_batch_size = fl_cfg.get("moe_batch_size", 1)
        num_workers = (
            cfg.num_workers
            if hasattr(cfg, "num_workers") and cfg.num_workers > 0
            else 4
        )
        prefetch_factor = 2 if num_workers > 0 else None
        moe_dl = torch.utils.data.DataLoader(
            moe_dataset,
            batch_size=moe_batch_size,
            shuffle=True,
            pin_memory=True,
            drop_last=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )
        moe_dl_iter = iter(cycle(moe_dl))
        logger.info(
            f"[Rank {local_rank}] MoE dataloader: {len(moe_dataset)} samples, batch_size={moe_batch_size}"
        )
    if local_rank == 0:
        logger.info(f"Starting FL+RoboFL training: {fl_cfg['num_rounds']} rounds")
        training_start_time = time.perf_counter()
    global_step = 0
    client_states = {}
    for fl_round in range(fl_cfg["num_rounds"]):
        if local_rank == 0:
            logger.info(f"\n{'=' * 50}")
            logger.info(f"FL+RoboFL Round {fl_round + 1}/{fl_cfg['num_rounds']}")
            logger.info(f"{'=' * 50}")
        round_lr_scheduler_state = (
            lr_scheduler.state_dict() if lr_scheduler is not None else None
        )
        logger.info(f"[Rank {local_rank}] Phase 1: Client training")
        clear_router_runtime_caches(server_policy)
        server_policy.to("cpu")
        torch.cuda.empty_cache()
        logger.info(
            f"[Rank {local_rank}] Moved server_policy to CPU to save GPU memory"
        )
        all_client_metrics = []
        for client_id in my_client_ids:
            logger.info(
                f"[Rank {local_rank}] Training client {client_id}/{num_clients}"
            )
            if client_id in client_states:
                logger.info(
                    f"[Phase1 Debug] client_states[{client_id}] has {len(client_states[client_id])} keys before loading"
                )
                if local_rank == 0 and client_id == my_client_ids[0]:
                    state_keys = list(client_states[client_id].keys())
                    policy_params = list(client_policy.named_parameters())
                    policy_lora_keys = [
                        n for n, _ in policy_params if "lora_A" in n or "lora_B" in n
                    ]
                    logger.info(
                        f"[Phase1 Debug] Sample state_keys (first 3): {state_keys[:3]}"
                    )
                    logger.info(
                        f"[Phase1 Debug] Sample policy_lora_keys (first 3): {policy_lora_keys[:3]}"
                    )
                    direct_matches = sum(
                        (1 for k in state_keys if k in [n for n, _ in policy_params])
                    )
                    logger.info(
                        f"[Phase1 Debug] Direct matches: {direct_matches}/{len(state_keys)}"
                    )
            if client_id in client_states and local_rank == 0:
                sample_name = None
                sample_before = None
                for name, param in client_policy.named_parameters():
                    if (
                        "lora_A.default.weight" in name
                        and "language_model.layers.0.self_attn.q_proj" in name
                    ):
                        sample_name = name
                        sample_before = param.data.clone()
                        break
            if client_id in client_states:
                validate_complete_lora_state_dict(
                    client_states[client_id], context=f"Phase1 client {client_id}"
                )
            load_client_state_to_model(client_policy, client_states, client_id)
            if client_id in client_states and local_rank == 0:
                loaded_count = sum(
                    (
                        1
                        for name, _ in client_policy.named_parameters()
                        if name in client_states[client_id]
                        and (
                            "lora_A.default.weight" in name
                            or "lora_B.default.weight" in name
                        )
                    )
                )
                total_lora_params = sum(
                    (
                        1
                        for name, _ in client_policy.named_parameters()
                        if "lora_A.default.weight" in name
                        or "lora_B.default.weight" in name
                    )
                )
                logger.info(
                    f"[Phase1 Debug] Loaded {loaded_count} LoRA params from state_dict, model has {total_lora_params} LoRA params"
                )
                if sample_name and sample_before is not None:
                    for name, param in client_policy.named_parameters():
                        if name == sample_name:
                            changed = not torch.allclose(sample_before, param.data)
                            logger.info(
                                f"[Phase1 Debug] Sample param {sample_name.split('.')[-3:]}: changed={changed}"
                            )
                            break
            if lr_scheduler is not None and round_lr_scheduler_state is not None:
                lr_scheduler.load_state_dict(round_lr_scheduler_state)
            optimizer.state.clear()
            if client_id in client_optimizer_states:
                opt_state_on_gpu = move_to_device_recursive(
                    client_optimizer_states[client_id], device
                )
                optimizer.load_state_dict(opt_state_on_gpu)
                logger.info(f"  Loaded optimizer state for client {client_id}")
            else:
                opt_state_on_gpu = move_to_device_recursive(
                    initial_optimizer_state, device
                )
                optimizer.load_state_dict(opt_state_on_gpu)
                logger.info(f"  Using initial optimizer state for client {client_id}")
            if client_gpus == 2 and lr_scheduler is not None:
                lr_scheduler.load_state_dict(
                    deepcopy(
                        client_scheduler_states.get(
                            client_id, initial_lr_scheduler_state
                        )
                    )
                )
            local_training_policy = (
                wrap_client_policy(client_policy, client_group)
                if client_gpus == 2
                else client_policy
            )
            if fl_cfg.get("sequential_clients", False):
                local_training_policy = wrap_client_policy(client_policy, None)
            train_result = run_local_training(
                policy=local_training_policy,
                dl_iter=client_dataloaders[client_id],
                optimizer=optimizer,
                cfg=cfg,
                fl_cfg=fl_cfg,
                lr_scheduler=lr_scheduler,
                local_rank=client_id,
                wandb_logger=None,
                global_start_step=0,
            )
            del local_training_policy
            if client_gpus == 2:
                train_result["metrics"] = average_client_metrics(
                    train_result["metrics"], client_group, device
                )
            if fl_cfg.get("sequential_clients", False):
                train_result["metrics"] = average_client_metrics(
                    train_result["metrics"], None, device
                )
            if client_id in contributing_client_ids:
                all_client_metrics.append(train_result["metrics"])
            client_states[client_id] = train_result["model_state"]
            logger.info(
                f"[Rank {local_rank}] Client {client_id} training complete, LR={optimizer.param_groups[0]['lr']:.2e}"
            )
            client_optimizer_states[client_id] = move_to_cpu_recursive(
                optimizer.state_dict()
            )
            if client_gpus == 2 and lr_scheduler is not None:
                client_scheduler_states[client_id] = deepcopy(lr_scheduler.state_dict())
            optimizer.state.clear()
        server_policy.to(device)
        logger.info(f"[Rank {local_rank}] Moved server_policy back to GPU for Phase 2")
        if robofl_enabled:
            logger.info(
                f"[Rank {local_rank}] Phase 2: Expert injection from client to server"
            )
            for client_id in my_client_ids:
                inject_state_to_expert(server_policy, client_states, client_id)
            target_model = (
                server_policy.model
                if hasattr(server_policy, "model")
                else server_policy
            )
            for name, module in target_model.named_modules():
                if hasattr(module, "lora_A") and hasattr(module, "_stack_lora_weights"):
                    module._stack_lora_weights()
            logger.info(
                f"[Rank {local_rank}] Called _stack_lora_weights() after all expert injections"
            )
            sync_expert_weights(server_policy, num_clients, world_size)
            for module in target_model.modules():
                if hasattr(module, "_stack_lora_weights"):
                    module._stack_lora_weights()
            logger.info(
                f"[Rank {local_rank}] Restacked LoRA experts after distributed synchronization"
            )
            logger.info(
                f"[Rank {local_rank}] Expert injection complete (LoRA weights only, no action head)"
            )
            local_action_heads_list = []
            for client_id in contributing_client_ids:
                if client_id in client_states:
                    client_state = client_states[client_id]
                    action_head_state = {}
                    for name, param in client_state.items():
                        if (
                            "action_in_proj.weight" in name
                            or "action_out_proj.weight" in name
                            or "action_time_mlp_in.weight" in name
                            or ("action_time_mlp_out.weight" in name)
                        ):
                            action_head_state[name] = param.clone()
                    if action_head_state:
                        local_action_heads_list.append(action_head_state)
            logger.info(
                f"[Rank {local_rank}] Local clients: {len(local_action_heads_list)}, clients: {my_client_ids}"
            )
            if local_action_heads_list:
                logger.info(
                    f"[Rank {local_rank}] Action head sample keys: {list(local_action_heads_list[0].keys())}"
                )
            if len(local_action_heads_list) > 1:
                local_aggregated = aggregate_action_heads(local_action_heads_list)
            elif len(local_action_heads_list) == 1:
                local_aggregated = local_action_heads_list[0]
            else:
                dummy_action_head = {}
                for name, param in server_policy.named_parameters():
                    if (
                        "action_in_proj.weight" in name
                        or "action_out_proj.weight" in name
                        or "action_time_mlp_in.weight" in name
                        or ("action_time_mlp_out.weight" in name)
                    ):
                        dummy_action_head[name] = torch.zeros_like(param.data)
                local_aggregated = dummy_action_head
            logger.info(
                f"[Rank {local_rank}] Local aggregated: {len(local_aggregated)} params"
            )
            if world_size > 1 and local_aggregated:
                num_local_clients = (
                    len(local_action_heads_list) if local_action_heads_list else 1
                )
                for name in local_aggregated:
                    local_aggregated[name] = local_aggregated[name] * num_local_clients
                    tensor = local_aggregated[name].float().cuda()
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                    local_aggregated[name] = (tensor / num_clients).cpu()
                logger.info(
                    f"[Rank {local_rank}] FedAvg action head via AllReduce from {num_clients} clients"
                )
                aggregated_action_head = local_aggregated
            elif world_size == 1:
                aggregated_action_head = local_aggregated
                logger.info(
                    f"[Rank {local_rank}] Using aggregated action head from {len(local_action_heads_list)} clients"
                )
            else:
                aggregated_action_head = {}
            if aggregated_action_head:
                inject_action_head_to_model(server_policy, aggregated_action_head)
                logger.info(
                    f"[Rank {local_rank}] Injected FedAvg action head to server_policy for MoE training"
                )
            else:
                logger.info(
                    f"[Rank {local_rank}] No action head to inject, using pretrained from server_policy"
                )
        if robofl_enabled:
            logger.info(f"[Rank {local_rank}] Phase 3: MoE distributed training")
            client_policy.to("cpu")
            torch.cuda.empty_cache()
            logger.info(
                f"[Rank {local_rank}] Moved client_policy to CPU to free GPU memory"
            )
            router_top_k = getattr(cfg.policy, "robofl_router_top_k", 2)
            logger.info(
                f"[Rank {local_rank}] Setting RoboFL mode with router_top_k={router_top_k}"
            )
            if hasattr(server_policy, "config"):
                server_policy.config.fard_current_round = fl_round
            cfg.policy.fard_current_round = fl_round
            if hasattr(server_policy, "model"):
                server_policy.model.set_lora_mode("robofl")
            else:
                server_policy.set_lora_mode("robofl")
            set_all_experts_trainable(server_policy)
            if moe_optimizer is None:
                logger.warning(
                    f"[Rank {local_rank}] No MoE optimizer found, skipping MoE training"
                )
            elif fl_round > 0 and moe_optimizer_states is not None:
                moe_state_on_gpu = move_to_device_recursive(
                    moe_optimizer_states, device
                )
                moe_optimizer.load_state_dict(moe_state_on_gpu)
                logger.info(
                    f"[Rank {local_rank}] Restored MoE optimizer state from previous round"
                )
            elif initial_moe_optimizer_state is not None:
                moe_state_on_gpu = move_to_device_recursive(
                    initial_moe_optimizer_state, device
                )
                moe_optimizer.load_state_dict(moe_state_on_gpu)
                logger.info(
                    f"[Rank {local_rank}] Using initial MoE optimizer state for round 0"
                )
            from accelerate import Accelerator
            from accelerate.utils import DistributedDataParallelKwargs

            if server_policy_ddp is not None:
                del server_policy_ddp
                torch.cuda.empty_cache()
            moe_accelerator = Accelerator(
                step_scheduler_with_optimizer=False,
                kwargs_handlers=[
                    DistributedDataParallelKwargs(find_unused_parameters=True)
                ],
            )
            server_policy = server_policy.to(f"cuda:{local_rank}")
            torch_compile_enabled = fl_cfg.get("moe_torch_compile", False)
            torch_compile_mode = fl_cfg.get("moe_torch_compile_mode", "reduce-overhead")
            compiled_model = None
            if torch_compile_enabled and local_rank == 0:
                logger.info(
                    f"[Rank {local_rank}] Applying torch.compile with mode='{torch_compile_mode}'"
                )
            if torch_compile_enabled:
                if fl_round == 0:
                    compiled_model = torch.compile(
                        server_policy,
                        mode=torch_compile_mode,
                        backend="inductor",
                        fullgraph=False,
                        dynamic=False,
                    )
                    server_policy = compiled_model
                    if local_rank == 0:
                        logger.info(
                            f"[Rank {local_rank}] torch.compile applied successfully"
                        )
                else:
                    if hasattr(server_policy, "_orig_mod"):
                        server_policy = server_policy._orig_mod
                    if local_rank == 0:
                        logger.info(
                            f"[Rank {local_rank}] Reusing compiled model from round {fl_round}"
                        )
            server_policy_ddp, moe_optimizer, moe_lr_scheduler = (
                moe_accelerator.prepare(server_policy, moe_optimizer, moe_lr_scheduler)
            )
            logger.info(
                f"[Rank {local_rank}] Created Accelerator with DDP wrapper (find_unused_parameters=True)"
            )
            moe_result = run_moe_training_distributed(
                policy=server_policy_ddp,
                dataset=moe_dataset,
                optimizer=moe_optimizer,
                cfg=cfg,
                fl_cfg=fl_cfg,
                accelerator=moe_accelerator,
                lr_scheduler=moe_lr_scheduler,
            )
            server_policy = moe_accelerator.unwrap_model(server_policy_ddp)
            clear_router_runtime_caches(server_policy)
            moe_accelerator.wait_for_everyone()
            del server_policy_ddp
            server_policy_ddp = None
            del moe_accelerator
            torch.cuda.empty_cache()
            logger.info(
                f"[Rank {local_rank}] MoE distributed training complete: loss={moe_result['metrics']['loss']:.4f} loss_action={moe_result['metrics']['loss_action']:.4f}"
            )
            trained_action_head = extract_action_head_from_model(server_policy)
            if trained_action_head:
                logger.info(
                    f"[Rank {local_rank}] Extracted trained action head: {len(trained_action_head)} parameters"
                )
                if world_size > 1:
                    trained_action_head = broadcast_action_head(
                        trained_action_head, src_rank=0
                    )
                trained_action_head = detach_to_cpu_recursive(trained_action_head)
                for client_id in range(num_clients):
                    if client_id not in client_states:
                        client_states[client_id] = {}
                    for name, param in trained_action_head.items():
                        client_states[client_id][name] = detach_to_cpu_recursive(param)
                logger.info(
                    f"[Rank {local_rank}] Distributed trained action head to all {num_clients} clients"
                )
            else:
                logger.warning(
                    f"[Rank {local_rank}] No trained action head found in server_policy!"
                )
            moe_save_freq = fl_cfg.get("moe_save_freq", 5)
            if local_rank == 0 and (fl_round + 1) % moe_save_freq == 0:
                moe_checkpoint_dir = get_step_checkpoint_dir(
                    cfg.output_dir, fl_cfg["num_rounds"], fl_round + 1
                )
                logger.info(f"Saving MoE checkpoint to {moe_checkpoint_dir}")
                save_moe_checkpoint(
                    checkpoint_dir=moe_checkpoint_dir,
                    step=global_step,
                    fl_round=fl_round,
                    policy=server_policy,
                    cfg=cfg,
                    data_stats=data_stats,
                )
        if robofl_enabled:
            logger.info(f"[Rank {local_rank}] Phase 4: Global aggregation")
            expert_aggregation_weights = None
            if bool(getattr(cfg.policy, "enable_pcea", False)):
                pcea_expert_weights = (
                    moe_result.get("pcea_expert_weights")
                    if "moe_result" in locals()
                    else None
                )
                if pcea_expert_weights:
                    eligible_modules = get_pcea_eligible_module_names(server_policy)
                    raw_pcea_weights = dict(pcea_expert_weights)
                    pcea_expert_weights, missing_modules, global_pcea_weights = (
                        smooth_and_impute_pcea_weights(
                            pcea_expert_weights,
                            eligible_modules,
                            moe_result.get("pcea_mean_agreements"),
                        )
                    )
                    if missing_modules:
                        logger.warning(
                            f"[Phase4] Imputed {len(missing_modules)} eligible modules from the global PCEA consensus; sample={missing_modules[:8]}"
                        )
                    observed_modules = sorted(raw_pcea_weights)
                    smoothing_l1 = sum(
                        (
                            float(
                                (pcea_expert_weights[name] - raw_pcea_weights[name])
                                .abs()
                                .sum()
                            )
                            for name in observed_modules
                        )
                    ) / len(observed_modules)
                    final_entropies = []
                    final_uniform_l1 = []
                    for weights in pcea_expert_weights.values():
                        uniform = torch.full_like(weights, 1.0 / float(weights.numel()))
                        final_entropies.append(float(_normalized_entropy(weights)))
                        final_uniform_l1.append(float((weights - uniform).abs().sum()))
                    moe_result["metrics"].update(
                        {
                            "pcea_imputed_modules": len(missing_modules),
                            "pcea_smoothing_l1": smoothing_l1,
                            "pcea_weight_entropy": sum(final_entropies)
                            / len(final_entropies),
                            "pcea_uniform_l1": sum(final_uniform_l1)
                            / len(final_uniform_l1),
                        }
                    )
                    logger.info(
                        f"[Phase4] Hierarchical PCEA smoothing: mean_l1_shift={smoothing_l1:.4f} global_weights={[round(float(v), 4) for v in global_pcea_weights.tolist()]}"
                    )
                    expert_aggregation_weights = pcea_expert_weights
                    logger.info(
                        f"[Phase4] Using standalone PCEA aggregation for all {len(pcea_expert_weights)} eligible U/G/A modules; state_proj uses mean aggregation"
                    )
                else:
                    raise RuntimeError(
                        "PCEA is enabled but Phase 3 returned no expert aggregation weights"
                    )
            if expert_aggregation_weights is None:
                logger.info("[Phase4] Using uniform expert aggregation")
            aggregated_weights = detach_to_cpu_recursive(
                aggregate_experts_to_global(
                    server_policy, expert_weights=expert_aggregation_weights
                )
            )
            if local_rank == 0:
                total_keys = len(aggregated_weights)
                base_layers = set()
                for k in aggregated_weights:
                    base = k.split(".lora_")[0] if ".lora_" in k else k
                    base_layers.add(base)
                logger.info(
                    f"[Phase4] aggregated_weights has {total_keys} keys, {len(base_layers)} unique base layers"
                )
                if total_keys != len(base_layers):
                    logger.warning(f"[Phase4] DUPLICATE LAYERS FOUND!")
        if robofl_enabled:
            logger.info(f"[Rank {local_rank}] Phase 5: Weight mixing & distribution")
            target_model = (
                server_policy.model
                if hasattr(server_policy, "model")
                else server_policy
            )
            lora_module_map = {}
            for mod_name, module in target_model.named_modules():
                if (
                    hasattr(module, "lora_A")
                    and hasattr(module, "lora_B")
                    and hasattr(module, "_stack_lora_weights")
                ):
                    base = mod_name.replace(".base_layer", "")
                    lora_module_map[base] = module
            for client_id in my_client_ids:
                logger.info(f"[Phase5] Processing client {client_id}")
                client_layer_weights = {}
                exp_key = str(client_id)
                for base_name, module in lora_module_map.items():
                    if exp_key in module.lora_A and exp_key in module.lora_B:
                        client_layer_weights[base_name] = {
                            "lora_A": module.lora_A[exp_key].weight.data.clone(),
                            "lora_B": module.lora_B[exp_key].weight.data.clone(),
                            "scaling": get_lora_adapter_scaling(module, exp_key),
                        }
                if hasattr(target_model, "state_proj_lora_A_moe") and hasattr(
                    target_model, "state_proj_lora_B_moe"
                ):
                    num_experts = len(target_model.state_proj_lora_A_moe)
                    if client_id < num_experts:
                        client_layer_weights["model.state_proj"] = {
                            "lora_A": target_model.state_proj_lora_A_moe[
                                client_id
                            ].weight.data.clone(),
                            "lora_B": target_model.state_proj_lora_B_moe[
                                client_id
                            ].weight.data.clone(),
                            "scaling": float(
                                getattr(target_model, "state_proj_lora_scaling", 1.0)
                            ),
                        }
                if client_layer_weights and aggregated_weights:
                    if local_rank == 0 and client_id == my_client_ids[0]:
                        matches = sum(
                            (1 for k in aggregated_weights if k in client_layer_weights)
                        )
                        logger.info(f"[Phase5] Will mix {matches} layers")
                        logger.info(
                            f"[Phase5] client_layer_weights: {len(client_layer_weights)}, aggregated: {len(aggregated_weights)}"
                        )
                    modules_touched = set()
                    mixed_layers = 0
                    skipped_layers = 0
                    for layer_idx, (layer_name, global_weights) in enumerate(
                        aggregated_weights.items()
                    ):
                        if layer_name not in client_layer_weights:
                            skipped_layers += 1
                            continue
                        local_weights = client_layer_weights[layer_name]
                        local_scaling = float(local_weights["scaling"])
                        local_device = local_weights["lora_A"].device
                        if layer_name == "model.state_proj":
                            module = None
                        else:
                            module = lora_module_map.get(layer_name)
                            if module is None:
                                skipped_layers += 1
                                continue
                        global_adapter = {
                            "lora_A": global_weights["lora_A"].to(
                                device=local_device, dtype=torch.float32
                            ),
                            "lora_B": global_weights["lora_B"].to(
                                device=local_device, dtype=torch.float32
                            ),
                            "scaling": float(
                                global_weights.get("scaling", local_scaling)
                            ),
                        }
                        mixed_adapter = average_complete_lora_adapters(
                            [local_weights, global_adapter],
                            weights=torch.tensor([0.5, 0.5], device=local_device),
                        )
                        if (
                            local_rank == 0
                            and client_id == my_client_ids[0]
                            and (layer_idx < 3)
                        ):
                            logger.info(
                                f"[Phase5] Layer {layer_name}: local_A={tuple(local_weights['lora_A'].shape)}, local_B={tuple(local_weights['lora_B'].shape)}, global_A={tuple(global_adapter['lora_A'].shape)}, global_B={tuple(global_adapter['lora_B'].shape)}"
                            )
                        mixed_layers += 1
                        if layer_name == "model.state_proj":
                            if hasattr(
                                target_model, "state_proj_lora_A_moe"
                            ) and client_id < len(target_model.state_proj_lora_A_moe):
                                target_model.state_proj_lora_A_moe[
                                    client_id
                                ].weight.data.copy_(mixed_adapter["lora_A"])
                                target_model.state_proj_lora_B_moe[
                                    client_id
                                ].weight.data.copy_(mixed_adapter["lora_B"])
                            else:
                                skipped_layers += 1
                                continue
                        else:
                            module.lora_A[exp_key].weight.data.copy_(
                                mixed_adapter["lora_A"]
                            )
                            module.lora_B[exp_key].weight.data.copy_(
                                mixed_adapter["lora_B"]
                            )
                            modules_touched.add(module)
                        if client_id not in client_states:
                            client_states[client_id] = {}
                        if layer_name == "model.state_proj":
                            lora_A_key = "model.state_proj_lora_A.weight"
                            lora_B_key = "model.state_proj_lora_B.weight"
                        else:
                            save_key_base = layer_name
                            if save_key_base.endswith(".base_layer"):
                                save_key_base = save_key_base[: -len(".base_layer")]
                            if not save_key_base.startswith("model."):
                                save_key_base = f"model.{save_key_base}"
                            lora_A_key = f"{save_key_base}.lora_A.default.weight"
                            lora_B_key = f"{save_key_base}.lora_B.default.weight"
                        client_states[client_id][lora_A_key] = (
                            mixed_adapter["lora_A"].detach().cpu().clone()
                        )
                        client_states[client_id][lora_B_key] = (
                            mixed_adapter["lora_B"].detach().cpu().clone()
                        )
                    validate_complete_lora_state_dict(
                        client_states[client_id], context=f"Phase5 client {client_id}"
                    )
                    for module in modules_touched:
                        module._stack_lora_weights()
                    logger.info(
                        f"[Phase5] Called _stack_lora_weights() for {len(modules_touched)} modules"
                    )
                    logger.info(
                        f"[Phase5] Client {client_id}: mixed_layers={mixed_layers}, skipped={skipped_layers}"
                    )
            if local_rank == 0 and my_client_ids:
                first_client = my_client_ids[0]
                if first_client in client_states:
                    keys = list(client_states[first_client].keys())
                    logger.info(
                        f"[Phase5] client_states[{first_client}] has {len(keys)} keys"
                    )
                    state_proj_keys = [k for k in keys if "state_proj" in k]
                    if state_proj_keys:
                        logger.info(
                            f"[Phase5] state_proj keys found: {state_proj_keys}"
                        )
                    prefixes = {}
                    for k in keys:
                        prefix = (
                            k.split(".")[0] + "." + k.split(".")[1] if "." in k else k
                        )
                        prefixes[prefix] = prefixes.get(prefix, 0) + 1
                    logger.info(f"[Phase5] Key prefixes: {prefixes}")
                    logger.info(f"[Phase5] Sample keys: {keys[:10]}")
            logger.info(
                f"[Rank {local_rank}] Phase 5 complete: saved mixed weights to client_states"
            )
            if robofl_enabled and moe_optimizer is not None:
                moe_optimizer_states = move_to_cpu_recursive(moe_optimizer.state_dict())
                logger.info(
                    f"[Rank {local_rank}] Saved MoE optimizer state for round {fl_round}"
                )
            if robofl_enabled:
                client_policy.to(device)
                logger.info(
                    f"[Rank {local_rank}] Moved client_policy to GPU, server_policy stays on GPU"
                )
        if world_size > 1:
            if local_rank == 0:
                all_metrics = [None] * world_size
                dist.gather_object(all_client_metrics, all_metrics, dst=0)
            else:
                dist.gather_object(all_client_metrics, None, dst=0)
        else:
            all_metrics = [all_client_metrics]
        if local_rank == 0:
            flat_metrics = [
                client_m for gpu_list in all_metrics for client_m in gpu_list
            ]
            loss_strs = []
            for i, m in enumerate(flat_metrics):
                loss_parts = [f"Client{i}: loss={m.get('loss', 0):.4f}"]
                if "loss_action" in m:
                    loss_parts.append(f"loss_action={m.get('loss_action', 0):.4f}")
                if "loss_gen" in m:
                    loss_parts.append(f"loss_gen={m.get('loss_gen', 0):.4f}")
                loss_parts.append(f"grdn={m.get('grad_norm', 0):.3f}")
                loss_parts.append(f"lr={m.get('lr', 0):.1e}")
                loss_parts.append(f"updt_s={m.get('update_s', 0):.3f}")
                loss_parts.append(f"data_s={m.get('dataloading_s', 0):.3f}")
                loss_strs.append(" | ".join(loss_parts))
            logger.info("After Aggregation:\n  " + "\n  ".join(loss_strs))
            if (
                robofl_enabled
                and moe_optimizer is not None
                and ("metrics" in moe_result)
            ):
                moe_metrics = moe_result["metrics"]
                total_loss = moe_metrics.get("loss", 0)
                moe_parts = [f"MoE: loss={total_loss:.4f}"]
                if "loss_action" in moe_metrics:
                    moe_parts.append(
                        f"loss_action={moe_metrics.get('loss_action', 0):.4f}"
                    )
                if "loss_gen" in moe_metrics:
                    moe_parts.append(f"loss_gen={moe_metrics.get('loss_gen', 0):.4f}")
                if "grad_norm" in moe_metrics:
                    moe_parts.append(f"grdn={moe_metrics.get('grad_norm', 0):.3f}")
                if "lr" in moe_metrics:
                    moe_parts.append(f"lr={moe_metrics.get('lr', 0):.1e}")
                if "update_s" in moe_metrics:
                    moe_parts.append(f"updt_s={moe_metrics.get('update_s', 0):.3f}")
                if "dataloading_s" in moe_metrics:
                    moe_parts.append(
                        f"data_s={moe_metrics.get('dataloading_s', 0):.3f}"
                    )
                if "loss_aux" in moe_metrics:
                    moe_parts.append(f"loss_aux={moe_metrics.get('loss_aux', 0):.4f}")
                if "loss_aux_weighted" in moe_metrics:
                    moe_parts.append(
                        f"loss_aux_w={moe_metrics.get('loss_aux_weighted', 0):.6f}"
                    )
                if "loss_fard" in moe_metrics:
                    moe_parts.append(f"loss_fard={moe_metrics.get('loss_fard', 0):.4f}")
                if "loss_fard_weighted" in moe_metrics:
                    moe_parts.append(
                        f"loss_fard_w={moe_metrics.get('loss_fard_weighted', 0):.6f}"
                    )
                if "lambda_fard_effective" in moe_metrics:
                    moe_parts.append(
                        f"lambda_fard_eff={moe_metrics.get('lambda_fard_effective', 0):.6f}"
                    )
                if "fard_js_fg_a" in moe_metrics:
                    moe_parts.append(
                        f"fard_js={moe_metrics.get('fard_js_fg_a', 0):.4f}"
                    )
                if "fard_ug_agreement" in moe_metrics:
                    moe_parts.append(
                        f"fard_agree={moe_metrics.get('fard_ug_agreement', 0):.4f}"
                    )
                if "fard_reliability" in moe_metrics:
                    moe_parts.append(
                        f"fard_rel={moe_metrics.get('fard_reliability', 0):.4f}"
                    )
                if "pcea_mean_agreement" in moe_metrics:
                    moe_parts.append(
                        f"pcea_agree={moe_metrics.get('pcea_mean_agreement', 0):.4f}"
                    )
                if "pcea_weight_entropy" in moe_metrics:
                    moe_parts.append(
                        f"pcea_entropy={moe_metrics.get('pcea_weight_entropy', 0):.4f}"
                    )
                if "pcea_uniform_l1" in moe_metrics:
                    moe_parts.append(
                        f"pcea_uniform_l1={moe_metrics.get('pcea_uniform_l1', 0):.4f}"
                    )
                if "pcea_imputed_modules" in moe_metrics:
                    moe_parts.append(
                        f"pcea_imputed={int(moe_metrics.get('pcea_imputed_modules', 0))}"
                    )
                if "pcea_smoothing_l1" in moe_metrics:
                    moe_parts.append(
                        f"pcea_smooth_l1={moe_metrics.get('pcea_smoothing_l1', 0):.4f}"
                    )
                logger.info(" | ".join(moe_parts))
            if wandb_logger:
                avg_all_clients = {}
                if flat_metrics:
                    for key in flat_metrics[0].keys():
                        avg_all_clients[key] = sum(
                            (m.get(key, 0) for m in flat_metrics)
                        ) / len(flat_metrics)
                wandb_log_dict = {
                    "steps": global_step,
                    "loss": avg_all_clients.get("loss", 0),
                    "grad_norm": avg_all_clients.get("grad_norm", 0),
                    "lr": avg_all_clients.get("lr", 0),
                }
                if "loss_action" in avg_all_clients:
                    wandb_log_dict["loss_action"] = avg_all_clients["loss_action"]
                if "loss_gen" in avg_all_clients:
                    wandb_log_dict["loss_gen"] = avg_all_clients["loss_gen"]
                if (
                    robofl_enabled
                    and moe_optimizer is not None
                    and ("metrics" in moe_result)
                ):
                    moe_metrics = moe_result["metrics"]
                    moe_loss_action = moe_metrics.get("loss_action", 0)
                    moe_loss_gen = moe_metrics.get("loss_gen", 0)
                    moe_loss_aux = moe_metrics.get("loss_aux", 0)
                    moe_loss_aux_weighted = moe_metrics.get("loss_aux_weighted", 0)
                    moe_loss_fard = moe_metrics.get("loss_fard", 0)
                    moe_loss_fard_weighted = moe_metrics.get("loss_fard_weighted", 0)
                    moe_lambda_fard_effective = moe_metrics.get(
                        "lambda_fard_effective", 0
                    )
                    moe_fard_confidence = moe_metrics.get("fard_confidence", 0)
                    moe_fard_agreement = moe_metrics.get("fard_ug_agreement", 0)
                    moe_fard_reliability = moe_metrics.get("fard_reliability", 0)
                    moe_fard_js = moe_metrics.get("fard_js_fg_a", 0)
                    moe_pcea_agreement = moe_metrics.get("pcea_mean_agreement", 0)
                    moe_pcea_entropy = moe_metrics.get("pcea_weight_entropy", 0)
                    moe_pcea_uniform_l1 = moe_metrics.get("pcea_uniform_l1", 0)
                    moe_pcea_imputed_modules = moe_metrics.get(
                        "pcea_imputed_modules", 0
                    )
                    moe_pcea_smoothing_l1 = moe_metrics.get("pcea_smoothing_l1", 0)
                    moe_total_loss = moe_metrics.get("loss", 0)
                    wandb_log_dict["moe_loss"] = moe_total_loss
                    wandb_log_dict["moe_loss_action"] = moe_loss_action
                    wandb_log_dict["moe_loss_gen"] = moe_loss_gen
                    wandb_log_dict["moe_loss_aux"] = moe_loss_aux
                    wandb_log_dict["moe_loss_aux_weighted"] = moe_loss_aux_weighted
                    wandb_log_dict["moe_loss_fard"] = moe_loss_fard
                    wandb_log_dict["moe_loss_fard_weighted"] = moe_loss_fard_weighted
                    wandb_log_dict["moe_lambda_fard_effective"] = (
                        moe_lambda_fard_effective
                    )
                    wandb_log_dict["moe_fard_confidence"] = moe_fard_confidence
                    wandb_log_dict["moe_fard_ug_agreement"] = moe_fard_agreement
                    wandb_log_dict["moe_fard_reliability"] = moe_fard_reliability
                    wandb_log_dict["moe_fard_js_fg_a"] = moe_fard_js
                    wandb_log_dict["moe_pcea_mean_agreement"] = moe_pcea_agreement
                    wandb_log_dict["moe_pcea_weight_entropy"] = moe_pcea_entropy
                    wandb_log_dict["moe_pcea_uniform_l1"] = moe_pcea_uniform_l1
                    wandb_log_dict["moe_pcea_imputed_modules"] = (
                        moe_pcea_imputed_modules
                    )
                    wandb_log_dict["moe_pcea_smoothing_l1"] = moe_pcea_smoothing_l1
                wandb_logger.log_dict(wandb_log_dict, step=global_step, mode="train")
        if local_rank == 0:
            if (fl_round + 1) % fl_cfg["save_freq"] == 0:
                checkpoint_dir = get_step_checkpoint_dir(
                    cfg.output_dir, fl_cfg["num_rounds"], fl_round + 1
                )
                logger.info(f"Saving checkpoint to {checkpoint_dir}")
                save_trainable_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=global_step,
                    cfg=cfg,
                    policy=client_policy,
                    data_stats=data_stats,
                )
        global_step += fl_cfg["local_steps"]
    if local_rank == 0:
        elapsed = time.perf_counter() - training_start_time
        logger.info("FL+RoboFL training completed!")
        logger.info(f"Total training time: {format_time(elapsed)}")
    if world_size > 1:
        dist.destroy_process_group()


def main():
    register_third_party_plugins()
    fl_train()


if __name__ == "__main__":
    main()
