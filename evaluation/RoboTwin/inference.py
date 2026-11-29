#!/usr/bin/env python

import gc
import json
import logging
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Union
import imageio
import numpy as np
import torch
import tyro
from omegaconf import OmegaConf
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import load_json
from lerobot.policies.InternVLA_A1_3B.modeling_internvla_a1 import (
    QwenA1Config,
    QwenA1Policy,
)
from lerobot.policies.InternVLA_A1_3B.transform_internvla_a1 import (
    Qwen3_VLProcessorTransformFn,
)
from lerobot.transforms.core import (
    NormalizeTransformFn,
    ResizeImagesWithPadFn,
    UnNormalizeTransformFn,
    RemapImageKeyTransformFn,
    compose,
)
from lerobot.utils.constants import OBS_IMAGES

ROOT_PATH = Path(__file__).resolve().parents[2]
ROBOTWIN_ROOT = ROOT_PATH / "third_party" / "RoboTwin"
CONFIGS_PATH = ROBOTWIN_ROOT / "task_config"
sys.path.extend(
    [
        str(ROOT_PATH),
        str(ROBOTWIN_ROOT),
        str(ROBOTWIN_ROOT / "description" / "utils"),
    ]
)
from generate_episode_instructions import generate_episode_descriptions
import image_tools
from checkpoint import load_checkpoint_weights
from results import create_run_directory, write_results


class ActionMoEActivationCounter:
    """Count top-k expert selections for every RoboFL in the action expert."""

    def __init__(self, policy, output_dir: Path, num_experts: int):
        self.output_dir = output_dir
        self.metadata_path = output_dir / "metadata.json"
        self.num_experts = int(num_experts)
        self.completed_tasks: set[int] = set()
        action_expert = policy.model.qwen3_vl_with_expert.act_expert
        modules = [
            (name, module)
            for name, module in action_expert.named_modules()
            if bool(getattr(module, "_moe_mode", False))
            and callable(getattr(module, "lora_router_forward", None))
        ]
        if not modules:
            raise RuntimeError("No RoboFL routers found in the action expert")
        module_expert_counts = {
            int(getattr(module, "num_experts", 0)) for _, module in modules
        }
        if module_expert_counts != {self.num_experts}:
            raise RuntimeError(
                f"Action MoE expert counts do not match the requested matrix width: found={sorted(module_expert_counts)}, requested={self.num_experts}"
            )
        self.module_names = [name for name, _ in modules]
        device = next(policy.parameters()).device
        self.counts = torch.zeros(
            (len(modules), self.num_experts), dtype=torch.int64, device=device
        )
        for row_idx, (_, module) in enumerate(modules):
            original_router_forward = module.lora_router_forward

            def counted_router_forward(
                x, *args, _original=original_router_forward, _row_idx=row_idx, **kwargs
            ):
                result = _original(x, *args, **kwargs)
                top_k_indices = result[1]
                selected = torch.bincount(
                    top_k_indices.reshape(-1), minlength=self.num_experts
                )
                self.counts[_row_idx].add_(selected)
                return result

            module.lora_router_forward = counted_router_forward
        logging.info(
            "Installed action MoE activation counters: matrix_shape=%s, output=%s",
            tuple(self.counts.shape),
            self.output_dir,
        )
        print(
            f"[ActionMoEActivationCounter] matrix_shape={tuple(self.counts.shape)} output_dir={self.output_dir}",
            flush=True,
        )

    def start_task(self) -> None:
        self.counts.zero_()

    def save(
        self, *, task_idx: int, task_name: str, checkpoint: str, test_num: int
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        counts = self.counts.detach().cpu().numpy()
        matrix_path = self.output_dir / f"task_{task_idx:02d}_{task_name}.csv"
        matrix_tmp = matrix_path.with_suffix(f"{matrix_path.suffix}.tmp")
        np.savetxt(matrix_tmp, counts, fmt="%d", delimiter=",")
        matrix_tmp.replace(matrix_path)
        self.completed_tasks.add(task_idx)
        metadata = {
            "checkpoint": checkpoint,
            "matrix_shape": list(counts.shape),
            "num_experts": self.num_experts,
            "test_num_per_task": int(test_num),
            "completed_tasks": sorted(self.completed_tasks),
            "module_names": self.module_names,
            "count_definition": "Number of token-level top-k selections for each action-expert RoboFL expert",
        }
        metadata_tmp = self.metadata_path.with_suffix(
            f"{self.metadata_path.suffix}.tmp"
        )
        metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        metadata_tmp.replace(self.metadata_path)
        return matrix_path


def format_cuda_memory_gb(memory_bytes: int) -> str:
    """Format CUDA memory usage in GB."""
    return f"{memory_bytes / 1024**3:.2f} GB"


def resolve_ckpt_dir(ckpt_path: Union[str, Path]) -> Path:
    """
    Resolve a checkpoint path to a local directory.

    Supports:
    - Local directory path
    - HuggingFace repo id (e.g., "org/repo"), downloaded to HF cache via snapshot_download
    """
    ckpt_str = str(ckpt_path)
    local_dir = Path(ckpt_str).expanduser()
    if local_dir.exists():
        return local_dir.resolve()
    snapshot_dir = snapshot_download(repo_id=ckpt_str)
    return Path(snapshot_dir)


TASK_NAMES = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
]


def get_embodiment_config(robot_file: str):
    """Load robot embodiment configuration from YAML file."""
    robot_config_file = Path(robot_file) / "config.yml"
    if not robot_config_file.is_file():
        raise FileNotFoundError(f"Missing {robot_config_file}. Run the RoboTwin asset setup in the README.")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        return OmegaConf.load(f)


def class_decorator(task_name: str):
    """Dynamically import and instantiate task environment class."""
    import importlib

    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def build_task_args(task_config: str, task_name: str):
    """Build task arguments from configuration files."""
    task_cfg_file = CONFIGS_PATH / f"{task_config}.yml"
    with open(task_cfg_file, "r", encoding="utf-8") as f:
        task_args = OmegaConf.to_container(OmegaConf.load(f), resolve=True)
    with (CONFIGS_PATH / "_embodiment_config.yml").open(encoding="utf-8") as f:
        embodiment_types = OmegaConf.to_container(OmegaConf.load(f), resolve=True)
    with (CONFIGS_PATH / "_camera_config.yml").open(encoding="utf-8") as f:
        camera_cfg = OmegaConf.to_container(OmegaConf.load(f), resolve=True)

    def get_embodiment_file(embodiment_type):
        robot_file = embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise RuntimeError("No embodiment files found")
        return robot_file

    embodiment_type = task_args["embodiment"]
    head_camera_type = task_args["camera"]["head_camera_type"]
    task_args["head_camera_h"] = camera_cfg[head_camera_type]["h"]
    task_args["head_camera_w"] = camera_cfg[head_camera_type]["w"]
    if len(embodiment_type) == 1:
        robot_file = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["left_robot_file"] = robot_file
        task_args["right_robot_file"] = robot_file
        task_args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        task_args["left_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["right_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[1]))
        task_args["embodiment_dis"] = embodiment_type[2]
        task_args["dual_arm_embodied"] = False
    else:
        raise RuntimeError(
            f"Invalid embodiment type length: {len(embodiment_type)}, expected 1 or 3"
        )
    task_args["left_embodiment_config"] = get_embodiment_config(
        task_args["left_robot_file"]
    )
    task_args["right_embodiment_config"] = get_embodiment_config(
        task_args["right_robot_file"]
    )
    task_args["task_name"] = task_name
    task_args["task_config"] = task_config
    task_args["eval_mode"] = True
    return task_args


def build_policy_and_transforms(
    ckpt_path: Union[str, Path],
    stats_key: str,
    resize_size: int,
    dtype: torch.dtype,
    compile_inference: bool = True,
    base_model_path: Union[str, Path, None] = None,
    robofl_num_experts: int | None = None,
    robofl_router_top_k: int | None = None,
):
    """Load policy and build input/output transforms.

    Args:
        ckpt_path: Path to the checkpoint
        stats_key: Key for loading stats.json
        resize_size: Image resize size
        dtype: Data type for model
        compile_inference: Whether to enable torch.compile during inference
        base_model_path: Path to base pretrained model (required for LoRA/RoboFL checkpoint inference)
        robofl_num_experts: Optional check against the checkpoint's expert count
        robofl_router_top_k: Optional check against the checkpoint's top-k
    """
    from lerobot.policies.InternVLA_A1_3B.configuration_internvla_a1 import QwenA1Config

    ckpt_dir = resolve_ckpt_dir(ckpt_path)
    config = PreTrainedConfig.from_pretrained(ckpt_dir)
    if not isinstance(config, QwenA1Config):
        raise ValueError(f"Expected QwenA1Config, got {type(config)}")
    is_lora_checkpoint = getattr(config, "use_lora", False)
    is_robofl_checkpoint = getattr(config, "use_robofl", False)
    if is_lora_checkpoint or is_robofl_checkpoint:
        if base_model_path is None:
            raise ValueError(
                "RoboFL adapter checkpoint requires --args.base-model-path"
            )
        base_dir = resolve_ckpt_dir(base_model_path)
        logging.info(f"Step 1: Loading base model weights from {base_dir}")
        if is_robofl_checkpoint:
            if robofl_num_experts is not None and robofl_num_experts != config.robofl_num_experts:
                raise ValueError("Expert count override differs from checkpoint architecture")
            if robofl_router_top_k is not None and robofl_router_top_k != config.robofl_router_top_k:
                raise ValueError("Router top-k override differs from checkpoint configuration")
            logging.info("RoboFL checkpoint: %d experts, top-%d", config.robofl_num_experts, config.robofl_router_top_k)
        policy = QwenA1Policy.from_pretrained(
            pretrained_name_or_path=base_dir, config=config
        )
        mode_str = "LoRA"
        weights_filename = "model.safetensors"
        if is_robofl_checkpoint:
            mode_str = "RoboFL"
            if (
                not (ckpt_dir / weights_filename).exists()
                and (ckpt_dir / "moe_weights.safetensors").exists()
            ):
                weights_filename = "moe_weights.safetensors"
        logging.info(
            f"Step 2: Loading {mode_str} & Full Fine-tuned weights from {ckpt_dir}"
        )
        load_checkpoint_weights(policy, ckpt_dir / weights_filename)
    else:
        logging.info(f"Loading full model checkpoint from {ckpt_dir}")
        policy = QwenA1Policy.from_pretrained(
            pretrained_name_or_path=ckpt_dir, config=config
        )
    print(f"[INFO] compile_model before: {policy.config.compile_model}")
    if not compile_inference:
        print("[INFO] Skipping torch.compile because compile_inference=False.")
    elif not policy.config.compile_model:
        default_compile_mode = "max-autotune"
        compile_mode = os.environ.get("TORCH_COMPILE_MODE", default_compile_mode)
        print(f"[INFO] Enabling torch.compile(mode={compile_mode}, dynamic={False})...")
        policy.config.compile_model = True
        policy.config.compile_mode = compile_mode
        torch.set_float32_matmul_precision("high")
        compile_denoise_only = os.environ.get(
            "TORCH_COMPILE_DENOISE_ONLY", "false"
        ).lower() in {"1", "true", "yes", "on"}
        if compile_denoise_only:
            policy.model.denoise_step = torch.compile(
                policy.model.denoise_step, mode=compile_mode
            )
            print(
                "[INFO] Hot-path compile enabled: denoise_step compiled, outer sampler kept eager."
            )
        else:
            policy.model.sample_actions = torch.compile(
                policy.model.sample_actions, mode=compile_mode, dynamic=False
            )
            policy.model.forward = torch.compile(
                policy.model.forward, mode=compile_mode, dynamic=False
            )
        print("[INFO] torch.compile enabled!")
    policy.cuda().to(dtype).eval()
    router_attrs = (
        "lora_router",
        "lora_router_a",
        "lora_router_b",
        "state_proj_router",
        "state_proj_router_a",
        "state_proj_router_b",
    )
    router_tensors = []
    seen_router_ids = set()
    for module in policy.model.modules():
        for attr in router_attrs:
            router = getattr(module, attr, None)
            if router is None or id(router) in seen_router_ids:
                continue
            seen_router_ids.add(id(router))
            if isinstance(router, torch.nn.Module):
                router_tensors.extend(router.parameters())
            elif isinstance(router, torch.Tensor):
                router_tensors.append(router)
    for router_tensor in router_tensors:
        router_tensor.data = router_tensor.data.float()
    if getattr(policy.config, "use_robofl", False) and (not router_tensors):
        raise RuntimeError("RoboFL is enabled, but no router parameters were found")
    if any((router_tensor.dtype != torch.float32 for router_tensor in router_tensors)):
        raise RuntimeError(
            "RoboFL router parameters must remain float32 during inference"
        )
    if router_tensors:
        print(f"[INFO] Kept {len(router_tensors)} RoboFL router tensors in float32.")
    stats = load_json(ckpt_dir / "stats.json")[stats_key]
    stat_keys = ["min", "max", "mean", "std"]
    state_concat = {k: np.asarray(stats["observation.state"][k]) for k in stat_keys}
    state_stat = {"observation.state": state_concat}
    action_concat = {k: np.asarray(stats["action"][k]) for k in stat_keys}
    action_stat = {"action": action_concat}
    unnormalize_fn = UnNormalizeTransformFn(
        selected_keys=["action"], mode="mean_std", norm_stats=action_stat
    )
    image_keys = [f"{OBS_IMAGES}.image{i}" for i in range(3)]
    input_transforms = compose(
        [
            ResizeImagesWithPadFn(height=resize_size, width=resize_size),
            RemapImageKeyTransformFn(mapping={k: k for k in image_keys}),
            Qwen3_VLProcessorTransformFn(),
            NormalizeTransformFn(
                selected_keys=["observation.state"], norm_stats=state_stat
            ),
        ]
    )
    return (policy, input_transforms, unnormalize_fn)


@dataclass
class InferenceArgs:
    """Configuration arguments for inference."""

    task_idx: int = 0
    task_indices: str | None = None
    task_config: str = "demo_clean"
    instruction_type: str = "unseen"
    seed: int = 0
    ckpt_path: Union[str, Path] = "InternRobotics/InternVLA-A1-3B-RoboTwin"
    base_model_path: Union[str, Path, None] = None
    stats_key: str = "aloha"
    resize_size: int = 224
    image_history_interval: int = 15
    action_mode: str = "delta"
    dtype: str = "float32"
    output_dir: Path = ROOT_PATH / "outputs" / "evaluation"
    fps: int = 30
    save_videos: bool = True
    decode_image_flag: bool = False
    debug: bool = False
    log_level: str = "WARNING"
    infer_horizon: int = 30
    action_horizon_size: int = 50
    test_num: int = 100
    compile_inference: bool = True
    robot_type: tuple[int, ...] = (6, 1, 6, 1)
    robofl_num_experts: int | None = None
    robofl_router_top_k: int | None = None
    action_moe_activation_path: Union[str, Path, None] = None


def infer_once(
    args: InferenceArgs,
    *,
    run_dir: Path,
    policy=None,
    input_transforms=None,
    unnormalize_fn=None,
    inference_time_history: list[float] | None = None,
    inference_time_window: list[float] | None = None,
):
    """Run inference on a single task.

    Args:
        args: Inference arguments
        run_dir: Output directory for this evaluation run
        policy: Pre-loaded policy (if None, will load new one)
        input_transforms: Pre-loaded input transforms (if None, will create new ones)
        unnormalize_fn: Pre-loaded unnormalize function (if None, will create new one)
    """
    from envs.utils.create_actor import UnStableError

    if inference_time_history is None:
        inference_time_history = []
    if inference_time_window is None:
        inference_time_window = []
    task_name = TASK_NAMES[args.task_idx]
    task_args = build_task_args(args.task_config, task_name)
    TASK_ENV = class_decorator(task_args["task_name"])
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if policy is None:
        policy, input_transforms, unnormalize_fn = build_policy_and_transforms(
            args.ckpt_path,
            args.stats_key,
            args.resize_size,
            dtype,
            compile_inference=args.compile_inference,
            base_model_path=args.base_model_path,
            robofl_num_experts=args.robofl_num_experts,
            robofl_router_top_k=args.robofl_router_top_k,
        )
    logging.info("=" * 80)
    logging.info("Initializing environment...")
    logging.info(f"Task: {task_name}, seed: {args.seed}")
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    st_seed = 100000 * (1 + args.seed)
    test_num = args.test_num
    clear_cache_freq = task_args["clear_cache_freq"]
    video_dir = run_dir / "videos" / task_name
    for now_seed in range(st_seed, st_seed * 2):
        if TASK_ENV.test_num == test_num:
            break
        render_freq = task_args["render_freq"]
        task_args["render_freq"] = 0
        # RoboTwin admits only seeds for which the scripted expert can solve the task.
        try:
            TASK_ENV.setup_demo(
                now_ep_num=TASK_ENV.test_num, seed=now_seed, is_test=True, **task_args
            )
            episode_info = TASK_ENV.play_once()
        except UnStableError:
            continue
        finally:
            TASK_ENV.close_env()
            task_args["render_freq"] = render_freq
        if not (TASK_ENV.plan_success and TASK_ENV.check_success()):
            continue
        TASK_ENV.setup_demo(
            now_ep_num=TASK_ENV.test_num, seed=now_seed, is_test=True, **task_args
        )
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(task_name, episode_info_list, test_num)
        instruction = np.random.choice(results[0][args.instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)
        succ = False
        policy.reset()
        action_plan = deque([], maxlen=args.action_horizon_size)
        step_started_logged = False
        replay_images = []
        head_color_list = []
        left_wrist_color_list = []
        right_wrist_color_list = []
        image_history_interval = args.image_history_interval
        action_dim = sum(args.robot_type)
        left_gripper_idx = sum(args.robot_type[0:2]) - 1
        right_gripper_idx = sum(args.robot_type[0:4]) - 1
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            observation = TASK_ENV.get_obs()
            img = observation["observation"]["head_camera"]["rgb"]
            if args.save_videos:
                replay_images.append(img.copy())
            if len(action_plan) <= image_history_interval:
                left_wrist_img = observation["observation"]["left_camera"]["rgb"]
                right_wrist_img = observation["observation"]["right_camera"]["rgb"]
                head_color_list.append(
                    torch.as_tensor(img).contiguous().cuda().to(dtype) / 255.0
                )
                left_wrist_color_list.append(
                    torch.as_tensor(left_wrist_img).contiguous().cuda().to(dtype)
                    / 255.0
                )
                right_wrist_color_list.append(
                    torch.as_tensor(right_wrist_img).contiguous().cuda().to(dtype)
                    / 255.0
                )
                while len(head_color_list) > image_history_interval + 1:
                    head_color_list.pop(0)
                    left_wrist_color_list.pop(0)
                    right_wrist_color_list.pop(0)
                past_idx = max(len(head_color_list) - image_history_interval - 1, 0)
                image_head_with_history = torch.stack(
                    [head_color_list[past_idx], head_color_list[-1]], dim=0
                )
                image_hand_left_with_history = torch.stack(
                    [left_wrist_color_list[past_idx], left_wrist_color_list[-1]], dim=0
                )
                image_hand_right_with_history = torch.stack(
                    [right_wrist_color_list[past_idx], right_wrist_color_list[-1]],
                    dim=0,
                )
            if not action_plan:
                init_action = (
                    torch.as_tensor(observation["joint_action"]["vector"][None])
                    .contiguous()
                    .cuda()
                )
                state = (
                    torch.from_numpy(observation["joint_action"]["vector"])
                    .float()
                    .cuda()
                )
                task = TASK_ENV.get_instruction()
                sample = {
                    f"{OBS_IMAGES}.image0": image_head_with_history,
                    f"{OBS_IMAGES}.image1": image_hand_left_with_history,
                    f"{OBS_IMAGES}.image2": image_hand_right_with_history,
                    "observation.state": state,
                    "task": task,
                }
                for key in sample.keys():
                    if OBS_IMAGES in key and "mask" not in key:
                        image = sample[key].permute(0, 3, 1, 2)
                        sample[key] = image
                sample = input_transforms(sample)
                inputs = {}
                for key in sample.keys():
                    if key == "task":
                        inputs[key] = [sample[key]]
                    elif sample[key].dtype == torch.int64:
                        inputs[key] = sample[key][None].cuda()
                    else:
                        inputs[key] = sample[key][None].cuda().to(dtype=dtype)
                inputs.update(
                    {
                        f"{OBS_IMAGES}.image0_mask": torch.tensor([True]).cuda(),
                        f"{OBS_IMAGES}.image1_mask": torch.tensor([True]).cuda(),
                        f"{OBS_IMAGES}.image2_mask": torch.tensor([True]).cuda(),
                    }
                )
                with torch.no_grad():
                    torch.cuda.synchronize()
                    t0 = time.time()
                    if not step_started_logged:
                        print(
                            f"[STEP] Entered action inference for task {args.task_idx}, episode {now_id}",
                            flush=True,
                        )
                        step_started_logged = True
                    action_pred, _ = policy.predict_action_chunk(
                        inputs, decode_image=args.decode_image_flag
                    )
                    torch.cuda.synchronize()
                    t1 = time.time()
                    inference_time_history.append(t1 - t0)
                    inference_time_window.append(t1 - t0)
                    if len(inference_time_window) >= 10:
                        avg_time = sum(inference_time_window) / len(
                            inference_time_window
                        )
                        print(
                            f"[DEBUG] Inference time (last 10 avg): {avg_time * 1000:.2f} ms"
                        )
                        if torch.cuda.is_available():
                            current_allocated = torch.cuda.memory_allocated()
                            current_reserved = torch.cuda.memory_reserved()
                            peak_allocated = torch.cuda.max_memory_allocated()
                            peak_reserved = torch.cuda.max_memory_reserved()
                            print(
                                f"[DEBUG] GPU memory | current allocated: {format_cuda_memory_gb(current_allocated)} | current reserved: {format_cuda_memory_gb(current_reserved)} | peak allocated: {format_cuda_memory_gb(peak_allocated)} | peak reserved: {format_cuda_memory_gb(peak_reserved)}"
                            )
                        inference_time_window = []
                action_pred = action_pred[0, : args.infer_horizon, :action_dim]
                action_pred = unnormalize_fn({"action": action_pred})["action"]
                if args.action_mode == "delta":
                    init_action[:, left_gripper_idx] = 0.0
                    init_action[:, right_gripper_idx] = 0.0
                    action_pred += init_action
                action_plan.extend(action_pred.cpu().numpy())
            action = action_plan.popleft()
            action[left_gripper_idx] = 0 if action[left_gripper_idx] < 0.5 else 1
            action[right_gripper_idx] = 0 if action[right_gripper_idx] < 0.5 else 1
            TASK_ENV.take_action(action, action_type="qpos")
            if TASK_ENV.eval_success:
                succ = True
                break
        if succ:
            TASK_ENV.suc += 1
            print("\x1b[92mSuccess!\x1b[0m")
        else:
            print("\x1b[91mFail!\x1b[0m")
            if TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
                print(
                    f"Failure context: step limit reached ({TASK_ENV.take_action_cnt}/{TASK_ENV.step_lim})"
                )
            failure_reasons = TASK_ENV.get_failure_reasons()
            if failure_reasons:
                print("Failure reasons:")
                for reason in failure_reasons:
                    print(f"  - {reason}")
        TASK_ENV.test_num += 1
        if args.save_videos:
            video_dir.mkdir(parents=True, exist_ok=True)
            suffix = "success" if succ else "failure"
            imageio.mimwrite(
                video_dir / f"{suffix}_{TASK_ENV.test_num}.mp4",
                replay_images,
                fps=args.fps,
            )
        TASK_ENV.close_env(clear_cache=(TASK_ENV.test_num + 1) % clear_cache_freq == 0)
        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()
        print(
            f"\x1b[93m{task_name}\x1b[0m |  \x1b[92m{task_args['task_config']}\x1b[0m \x1b[0m\nSuccess rate: \x1b[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\x1b[0m => \x1b[95m{round(TASK_ENV.suc / TASK_ENV.test_num * 100, 1)}%\x1b[0m, current seed: \x1b[90m{now_seed}\x1b[0m\n"
        )
    if TASK_ENV.test_num != test_num:
        raise RuntimeError(f"{task_name}: found only {TASK_ENV.test_num} of {test_num} evaluable episodes")
    return {
        "task_idx": args.task_idx,
        "task_name": task_name,
        "success_rate": TASK_ENV.suc / TASK_ENV.test_num,
        "num_success": TASK_ENV.suc,
        "num_test": TASK_ENV.test_num,
    }


def main(args: InferenceArgs):
    """Main entry point for inference."""
    log_level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    log_level = log_level_map.get(args.log_level.upper(), logging.INFO)
    if args.debug:
        log_level = logging.DEBUG
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    logging.getLogger("curobo").setLevel(logging.WARNING)
    if args.task_indices is not None:
        task_str = args.task_indices
        if "-" in task_str:
            start, end = task_str.split("-")
            task_indices = list(range(int(start), int(end) + 1))
        else:
            task_indices = [int(x.strip()) for x in task_str.split(",")]
    else:
        task_indices = [args.task_idx]
    if not task_indices or any(idx < 0 or idx >= len(TASK_NAMES) for idx in task_indices):
        raise ValueError(f"Select task indices from 0 to {len(TASK_NAMES) - 1}")
    if len(set(task_indices)) != len(task_indices):
        raise ValueError("Task indices must not be repeated")
    if args.test_num <= 0 or args.seed < 0:
        raise ValueError("test_num must be positive and seed must be non-negative")
    if args.action_moe_activation_path is not None and args.compile_inference:
        raise ValueError("Action MoE activation counting requires --args.no-compile-inference")

    logging.info("Evaluating %s on task indices %s", args.ckpt_path, task_indices)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    policy, input_transforms, unnormalize_fn = build_policy_and_transforms(
        args.ckpt_path,
        args.stats_key,
        args.resize_size,
        dtype,
        compile_inference=args.compile_inference,
        base_model_path=args.base_model_path,
        robofl_num_experts=args.robofl_num_experts,
        robofl_router_top_k=args.robofl_router_top_k,
    )
    run_dir = create_run_directory(args.output_dir)
    print(f"Evaluation output: {run_dir}", flush=True)
    action_moe_counter = None
    if args.action_moe_activation_path is not None:
        activation_dir = create_run_directory(Path(args.action_moe_activation_path))
        action_moe_counter = ActionMoEActivationCounter(
            policy, activation_dir, policy.config.robofl_num_experts
        )
    all_results = []
    inference_time_history: list[float] = []
    inference_time_window: list[float] = []
    # RoboTwin resolves some assets against its working directory.
    caller_dir = Path.cwd()
    os.chdir(ROBOTWIN_ROOT)
    try:
        for task_idx in task_indices:
            logging.info("Running task %s: %s", task_idx, TASK_NAMES[task_idx])
            args.task_idx = task_idx
            if action_moe_counter is not None:
                action_moe_counter.start_task()
            result = infer_once(
                args,
                run_dir=run_dir,
                policy=policy,
                input_transforms=input_transforms,
                unnormalize_fn=unnormalize_fn,
                inference_time_history=inference_time_history,
                inference_time_window=inference_time_window,
            )
            all_results.append(result)
            report = write_results(
                run_dir,
                checkpoint=str(args.ckpt_path),
                task_config=args.task_config,
                seed=args.seed,
                instruction_type=args.instruction_type,
                requested_task_count=len(task_indices),
                episodes_per_task=args.test_num,
                tasks=all_results,
            )
            if action_moe_counter is not None:
                action_moe_counter.save(
                    task_idx=task_idx,
                    task_name=TASK_NAMES[task_idx],
                    checkpoint=str(args.ckpt_path),
                    test_num=args.test_num,
                )
            torch.cuda.empty_cache()
            gc.collect()
    finally:
        os.chdir(caller_dir)

    print(f"Successful episodes: {report['total_success']}/{report['total_test']} "
          f"({report['overall_success_rate']:.2%})")
    if torch.cuda.is_available():
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        logging.info(
            "Peak GPU memory | allocated: %s | reserved: %s",
            format_cuda_memory_gb(peak_allocated),
            format_cuda_memory_gb(peak_reserved),
        )
    return all_results


if __name__ == "__main__":
    tyro.cli(main)
