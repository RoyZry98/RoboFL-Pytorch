#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Sequence
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES
from lerobot.transforms.core import *
from lerobot.policies.InternVLA_A1_3B.transform_internvla_a1 import (
    Qwen3_VLProcessorTransformFn,
    UnifyQwenA1InputsTransformFn,
)


@DatasetConfig.register_subclass("qwena1")
@dataclass
class QwenA1DatasetConfig(DatasetConfig):
    height: int = 224
    width: int = 224
    max_state_dim: int = 32
    max_action_dim: int = 32
    data_transforms: TransformGroup = field(
        default_factory=lambda: TransformGroup(
            inputs=[
                DeltaActionTransformFn(),
                ResizeImagesWithPadFn(
                    height=QwenA1DatasetConfig.height, width=QwenA1DatasetConfig.width
                ),
                RemapImageKeyTransformFn(),
                Qwen3_VLProcessorTransformFn(),
                NormalizeTransformFn(),
                ComposeFieldsTransform(),
                PadStateAndActionTransformFn(
                    max_state_dim=QwenA1DatasetConfig.max_state_dim,
                    max_action_dim=QwenA1DatasetConfig.max_action_dim,
                ),
                UnifyQwenA1InputsTransformFn(),
            ],
            outputs=[],
        )
    )

    def __post_init__(self):
        super().__post_init__()
        inputs = list(self.data_transforms.inputs)
        has_delta = any((isinstance(t, DeltaActionTransformFn) for t in inputs))
        if self.action_mode == "delta":
            if not has_delta:
                inputs = [DeltaActionTransformFn(), *inputs]
                self.data_transforms = replace(self.data_transforms, inputs=inputs)
        elif has_delta:
            inputs = [t for t in inputs if not isinstance(t, DeltaActionTransformFn)]
            self.data_transforms = replace(self.data_transforms, inputs=inputs)


@PreTrainedConfig.register_subclass("qwena1")
@dataclass
class QwenA1Config(PreTrainedConfig):
    qwen3_vl_variant: str = "qwen3_vl_2b"
    action_expert_variant: str = "qwen3_600m"
    dtype: str = "bfloat16"
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 0.004
    max_period: float = 4.0
    image_resolution: tuple[int, int] = (224, 224)
    image_history_stride: int = 15
    empty_cameras: int = 0
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )
    gradient_checkpointing: bool = False
    compile_model: bool = False
    compile_mode: str = "max-autotune"
    device: str | None = None
    optimizer_lr: float = 2.5e-05
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-08
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 1000
    scheduler_decay_steps: int = 30000
    scheduler_decay_lr: float = 2.5e-06
    tokenizer_max_length: int = 48
    freeze_vision_encoder: bool = False
    train_expert_only: bool = False
    train_vlm_only: bool = False
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "state_proj",
    )
    use_robofl: bool = False
    robofl_num_experts: int = 4
    robofl_router_top_k: int = 2
    lambda_aux: float = 0.001
    enable_fard: bool = True
    lambda_fard: float = 0.01
    fard_eps: float = 1e-08
    fard_warmup_rounds: int = 10
    fard_current_round: int = 0
    enable_pcea: bool = True
    lora_visual_target_modules: tuple = ()
    scale_factor: int = 8
    lambda_gen: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )
        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")
        if self.use_lora and self.use_robofl:
            self.use_lora = False
        if self.robofl_num_experts < 1:
            raise ValueError("robofl_num_experts must be positive")
        if not 1 <= self.robofl_router_top_k <= self.robofl_num_experts:
            raise ValueError("Require 1 <= robofl_router_top_k <= robofl_num_experts")
        if self.lambda_fard < 0:
            raise ValueError(
                f"lambda_fard must be non-negative, got {self.lambda_fard}"
            )
        if self.fard_eps <= 0:
            raise ValueError(f"fard_eps must be positive, got {self.fard_eps}")
        if self.fard_warmup_rounds < 0:
            raise ValueError(
                f"fard_warmup_rounds must be non-negative, got {self.fard_warmup_rounds}"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, *self.image_resolution)
            )
            self.input_features[key] = empty_camera
        if "observation.state" not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE, shape=(self.max_state_dim,)
            )
            self.input_features["observation.state"] = state_feature
        if "action" not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION, shape=(self.max_action_dim,)
            )
            self.output_features["action"] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    @property
    def image_delta_indices(self) -> list | None:
        return [-self.image_history_stride, 0, self.image_history_stride]
