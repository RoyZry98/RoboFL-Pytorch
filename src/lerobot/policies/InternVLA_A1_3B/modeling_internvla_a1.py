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

import logging
import math
import weakref
from collections import deque
from pathlib import Path
from types import MethodType
from typing import Literal
from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F
from torch import Tensor, nn
import torch._dynamo as dynamo
from einops import rearrange
from transformers.models.auto import CONFIG_MAPPING

from . import modeling_qwen3_vl
from .modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLTextModel,
)

try:
    from peft import LoraConfig, get_peft_model, PeftModel

    PEFt_AVAILABLE = True
except ImportError:
    PEFt_AVAILABLE = False
    LoraConfig = None
    get_peft_model = None
    PeftModel = None
from lerobot.policies.InternVLA_A1_3B.cosmos_tokenizer.image_lib import ImageTokenizer
from lerobot.policies.InternVLA_A1_3B.configuration_internvla_a1 import QwenA1Config
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.utils import format_big_number
from lerobot.utils.robofl_utils import foresight_consensus, three_path_consensus
from lerobot.utils.constants import (
    HF_HOME,
    ACTION,
    OBS_STATE,
    OBS_PREFIX,
    OBS_IMAGES,
    OPENPI_ATTENTION_MASK_VALUE,
)

def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "mps" and target_dtype == torch.float64:
        return torch.float32
    if device_type == "cpu":
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    device="cpu",
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")
    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def pad_vector(vector, new_dim):
    """Pad the last dimension of a vector to new_dim with zeros.

    Can be (batch_size x sequence_length x features_dimension)
    or (batch_size x features_dimension)
    """
    if vector.shape[-1] >= new_dim:
        return vector
    return F.pad(vector, (0, new_dim - vector.shape[-1]))


def compute_layer_complete(
    layer_idx,
    inputs_embeds,
    attention_mask,
    position_ids,
    und_expert,
    gen_expert,
    act_expert,
):
    if hasattr(und_expert, "base_model"):
        temp = und_expert.base_model
        if hasattr(temp, "model"):
            temp = temp.model
        if hasattr(temp, "language_model"):
            und_expert_for_rope = temp.language_model
            if hasattr(und_expert_for_rope, "base_model"):
                und_expert_for_rope = und_expert_for_rope.base_model
                if hasattr(und_expert_for_rope, "model"):
                    und_expert_for_rope = und_expert_for_rope.model
        else:
            und_expert_for_rope = temp
    else:
        und_expert_for_rope = und_expert.model.language_model
    models = []
    for exp in [und_expert, gen_expert, act_expert]:
        if hasattr(exp, "base_model"):
            exp_base = exp.base_model
            if hasattr(exp_base, "model"):
                if hasattr(exp_base.model, "language_model"):
                    models.append(exp_base.model.language_model)
                else:
                    models.append(exp_base.model)
            else:
                models.append(exp_base)
        elif hasattr(exp, "language_model"):
            models.append(exp.language_model)
        else:
            models.append(exp)
    query_states = []
    key_states = []
    value_states = []
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        hidden_states = layer.input_layernorm(hidden_states)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        if layer.self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden_states = hidden_states.to(dtype=torch.bfloat16)
        query_state = layer.self_attn.q_norm(
            layer.self_attn.q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        key_state = layer.self_attn.k_norm(
            layer.self_attn.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_state = (
            layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )
        query_states.append(query_state)
        key_states.append(key_state)
        value_states.append(value_state)
    query_states = torch.cat(query_states, dim=2)
    key_states = torch.cat(key_states, dim=2)
    value_states = torch.cat(value_states, dim=2)
    dummy_tensor = torch.zeros(
        query_states.shape[0],
        query_states.shape[2],
        query_states.shape[-1],
        device=query_states.device,
        dtype=query_states.dtype,
    )
    cos, sin = und_expert_for_rope.rotary_emb(dummy_tensor, position_ids)
    query_states, key_states = modeling_qwen3_vl.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=1
    )
    batch_size = query_states.shape[0]
    und_lang_model = models[0]
    scaling = und_lang_model.layers[layer_idx].self_attn.scaling
    att_output, _ = modeling_qwen3_vl.eager_attention_forward(
        und_lang_model.layers[layer_idx].self_attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling,
    )
    head_dim = und_lang_model.layers[layer_idx].self_attn.head_dim
    num_attention_heads = und_lang_model.layers[
        layer_idx
    ].self_attn.config.num_attention_heads
    att_output = att_output.reshape(batch_size, -1, 1 * num_attention_heads * head_dim)
    outputs_embeds = []
    start_pos = 0
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        end_pos = start_pos + hidden_states.shape[1]
        if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
            att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
        out_emb = out_emb + hidden_states
        after_first_residual = out_emb.clone()
        out_emb = layer.post_attention_layernorm(out_emb)
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out_emb = out_emb.to(dtype=torch.bfloat16)
        out_emb = layer.mlp(out_emb)
        out_emb = out_emb + after_first_residual
        outputs_embeds.append(out_emb)
        start_pos = end_pos
    return outputs_embeds


class QwenConfig:
    """Configuration for Qwen model variants."""

    def __init__(
        self,
        head_dim,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_hidden_layers,
        num_key_value_heads,
    ):
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads


def get_qwen_config(variant: str) -> QwenConfig:
    """Returns config for specified gemma variant."""
    num_hidden_layers = int(variant.split("_")[-1][:-1])
    if variant.startswith("qwen3_vl"):
        return QwenConfig(
            head_dim=128,
            hidden_size=2048,
            intermediate_size=6144,
            num_attention_heads=16,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    elif variant.startswith("qwen3"):
        return QwenConfig(
            head_dim=128,
            hidden_size=1024,
            intermediate_size=3072,
            num_attention_heads=16,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


class Qwen3VLWithExpertModel(nn.Module):
    """Qwen3_VL model with action expert for QwenA1."""

    def __init__(
        self,
        vlm_config,
        action_expert_config,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        super().__init__()
        vlm_config_hf = CONFIG_MAPPING["qwen3_vl"]()
        vlm_config_hf.text_config.hidden_size = vlm_config.hidden_size
        vlm_config_hf.text_config.intermediate_size = vlm_config.intermediate_size
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_attention_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.num_hidden_layers
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_key_value_heads
        vlm_config_hf.text_config.max_position_embeddings = 262144
        vlm_config_hf.text_config.rope_scaling = {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
        }
        vlm_config_hf.text_config.tie_word_embeddings = True
        vlm_config_hf.tie_word_embeddings = True
        vlm_config_hf.vision_config.deepstack_visual_indexes = [5, 11, 17]
        vlm_config_hf.vision_config.depth = 24
        vlm_config_hf.vision_config.hidden_size = 1024
        vlm_config_hf.vision_config.intermediate_size = 4096
        vlm_config_hf.vision_config.out_hidden_size = 2048
        self.und_expert = Qwen3VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen3-VL-2B-Instruct",
            config=vlm_config_hf,
            ignore_mismatched_sizes=True,
        )
        gen_expert_config_hf = CONFIG_MAPPING["qwen3_vl_text"]()
        gen_expert_config_hf.head_dim = action_expert_config.head_dim
        gen_expert_config_hf.hidden_size = action_expert_config.hidden_size
        gen_expert_config_hf.intermediate_size = action_expert_config.intermediate_size
        gen_expert_config_hf.num_attention_heads = (
            action_expert_config.num_attention_heads
        )
        gen_expert_config_hf.num_hidden_layers = action_expert_config.num_hidden_layers
        gen_expert_config_hf.num_key_value_heads = (
            action_expert_config.num_key_value_heads
        )
        gen_expert_config_hf.max_position_embeddings = (
            self.und_expert.config.text_config.max_position_embeddings
        )
        gen_expert_config_hf.rope_scaling = (
            self.und_expert.config.text_config.rope_scaling
        )
        self.gen_expert = Qwen3VLTextModel(config=gen_expert_config_hf)
        self.gen_expert.embed_tokens = None
        self.gen_expert.lm_head = None
        action_expert_config_hf = CONFIG_MAPPING["qwen3_vl_text"]()
        action_expert_config_hf.head_dim = action_expert_config.head_dim
        action_expert_config_hf.hidden_size = action_expert_config.hidden_size
        action_expert_config_hf.intermediate_size = (
            action_expert_config.intermediate_size
        )
        action_expert_config_hf.num_attention_heads = (
            action_expert_config.num_attention_heads
        )
        action_expert_config_hf.num_hidden_layers = (
            action_expert_config.num_hidden_layers
        )
        action_expert_config_hf.num_key_value_heads = (
            action_expert_config.num_key_value_heads
        )
        action_expert_config_hf.max_position_embeddings = (
            self.und_expert.config.text_config.max_position_embeddings
        )
        action_expert_config_hf.rope_scaling = (
            self.und_expert.config.text_config.rope_scaling
        )
        self.act_expert = Qwen3VLTextModel(config=action_expert_config_hf)
        self.act_expert.embed_tokens = None
        self.act_expert.lm_head = None
        assert (
            self.und_expert.config.text_config.num_hidden_layers
            == self.act_expert.config.num_hidden_layers
        )
        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(
        self, precision: Literal["bfloat16", "float32"] = "bfloat16"
    ):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")
        params_to_keep_float32 = [
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]
        for name, param in self.named_parameters():
            if any((selector in name for selector in params_to_keep_float32)):
                param.data = param.data.to(dtype=torch.float32)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
    ):
        if inputs_embeds[1] is None and inputs_embeds[2] is None:
            prefix_output = self.und_expert.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            middle_output = None
            suffix_output = None
        elif inputs_embeds[0] is None and inputs_embeds[2] is None:
            middle_output = self.gen_expert.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            past_key_values = middle_output.past_key_values
            prefix_output = None
            middle_output = middle_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None and inputs_embeds[1] is None:
            suffix_output = self.act_expert.forward(
                inputs_embeds=inputs_embeds[2],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            past_key_values = None
            prefix_output = None
            middle_output = None
            suffix_output = suffix_output.last_hidden_state
        else:
            models = [self.und_expert.language_model, self.gen_expert, self.act_expert]
            num_layers = self.und_expert.config.text_config.num_hidden_layers
            use_gradient_checkpointing = (
                hasattr(self.act_expert, "gradient_checkpointing")
                and self.gen_expert.gradient_checkpointing
                and self.act_expert.gradient_checkpointing
                and self.training
                or (
                    hasattr(self, "gradient_checkpointing")
                    and self.gradient_checkpointing
                    and self.training
                )
            )
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        und_expert=self.und_expert,
                        gen_expert=self.gen_expert,
                        act_expert=self.act_expert,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        und_expert=self.und_expert,
                        gen_expert=self.gen_expert,
                        act_expert=self.act_expert,
                    )

            def compute_final_norms(inputs_embeds):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb = models[i].norm(hidden_states)
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms,
                    inputs_embeds,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds)
            past_key_values = None
            prefix_output = outputs_embeds[0]
            middle_output = outputs_embeds[1]
            suffix_output = outputs_embeds[2]
        return ([prefix_output, middle_output, suffix_output], past_key_values)


class QwenA1(nn.Module):
    def __init__(self, config: QwenA1Config):
        super().__init__()
        self.config = config
        vlm_config = get_qwen_config(config.qwen3_vl_variant)
        action_expert_config = get_qwen_config(config.action_expert_variant)
        self.qwen3_vl_with_expert = Qwen3VLWithExpertModel(
            vlm_config, action_expert_config, precision=config.dtype
        )
        tokenizer_files = ("encoder.jit", "decoder.jit")
        tokenizer_dir = Path(HF_HOME) / "hub" / "Cosmos-Tokenizer-CI8x8"
        if not all((tokenizer_dir / name).is_file() for name in tokenizer_files):
            tokenizer_dir = Path(snapshot_download(
                repo_id="nvidia/Cosmos-Tokenizer-CI8x8",
                allow_patterns=list(tokenizer_files),
            ))
        self.cosmos = ImageTokenizer(
            checkpoint_enc=str(tokenizer_dir / tokenizer_files[0]),
            checkpoint_dec=str(tokenizer_dir / tokenizer_files[1]),
        )
        vae_dim = 16
        gen_proj_dim = action_expert_config.hidden_size
        ds = self.config.scale_factor
        self.cosmos_in_proj = nn.Conv2d(
            in_channels=vae_dim,
            out_channels=gen_proj_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.downsample_conv = nn.Conv2d(
            in_channels=gen_proj_dim,
            out_channels=gen_proj_dim,
            kernel_size=ds,
            stride=ds,
            padding=0,
        )
        self.upsample_conv = nn.ConvTranspose2d(
            in_channels=gen_proj_dim,
            out_channels=gen_proj_dim,
            kernel_size=ds,
            stride=ds,
            padding=0,
            output_padding=0,
        )
        self.cosmos_out_proj = nn.Linear(gen_proj_dim, vae_dim)
        self.cosmos_out_layer_norm = nn.LayerNorm(gen_proj_dim)
        self.action_in_proj = nn.Linear(
            config.max_action_dim, action_expert_config.hidden_size
        )
        self.action_out_proj = nn.Linear(
            action_expert_config.hidden_size, config.max_action_dim
        )
        self.state_proj = nn.Linear(
            config.max_state_dim, action_expert_config.hidden_size
        )
        self.action_time_mlp_in = nn.Linear(
            2 * action_expert_config.hidden_size, action_expert_config.hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            action_expert_config.hidden_size, action_expert_config.hidden_size
        )
        self._last_current_cosmos_features = None
        self.gradient_checkpointing_enabled = False
        self.lora_model = None
        self._lora_applied = False
        if config.compile_model:
            torch.set_float32_matmul_precision("high")
            self.sample_actions = torch.compile(
                self.sample_actions, mode=config.compile_mode
            )
            self.forward = torch.compile(self.forward, mode=config.compile_mode)
        self.set_requires_grad()

    def _is_any_lora_mode_enabled(self) -> bool:
        return bool(self.config.use_lora or self.config.use_robofl)

    def _apply_lora(self):
        """Apply LoRA to all experts except the action head."""
        config = self.config
        lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type="FEATURE_EXTRACTION",
            inference_mode=False,
        )
        logging.info("=" * 60)
        logging.info("Applying LoRA to model experts:")
        logging.info(f"  - LoRA rank: {config.lora_rank}")
        logging.info(f"  - LoRA alpha: {config.lora_alpha}")
        logging.info(f"  - LoRA dropout: {config.lora_dropout}")
        logging.info(f"  - Target modules: {config.lora_target_modules}")
        logging.info("-" * 60)
        logging.info("  [1/3] Applying LoRA to und_expert (Qwen3-VL)...")
        self.qwen3_vl_with_expert.und_expert = get_peft_model(
            self.qwen3_vl_with_expert.und_expert, lora_config
        )
        logging.info("  [2/3] Applying LoRA to gen_expert (Generation)...")
        self.qwen3_vl_with_expert.gen_expert = get_peft_model(
            self.qwen3_vl_with_expert.gen_expert, lora_config
        )
        logging.info("  [3/3] Applying LoRA to act_expert (Action)...")
        self.qwen3_vl_with_expert.act_expert = get_peft_model(
            self.qwen3_vl_with_expert.act_expert, lora_config
        )
        logging.info("  [4/4] Applying LoRA to state_proj...")
        self.state_proj_lora_A = nn.Linear(
            config.max_state_dim, config.lora_rank, bias=False
        )
        self.state_proj_lora_B = nn.Linear(
            config.lora_rank, self.state_proj.out_features, bias=False
        )
        self.state_proj_lora_scaling = config.lora_alpha / config.lora_rank
        logging.info(
            f"    - Added LoRA to state_proj: rank={config.lora_rank}, alpha={config.lora_alpha}"
        )
        self.lora_model = self.qwen3_vl_with_expert.und_expert
        logging.info("=" * 60)
        logging.info("LoRA Layers Details:")
        logging.info("=" * 60)
        lora_layers = {}
        for name, param in self.named_parameters():
            if "lora_" in name or ".lora_" in name:
                parts = name.split(".")
                layer_idx = None
                for i, part in enumerate(parts):
                    if part.isdigit():
                        layer_idx = part
                        break
                module_type = None
                for part in parts:
                    if (
                        "proj" in part
                        or "gate" in part
                        or "up" in part
                        or ("down" in part)
                    ):
                        module_type = part
                        break
                if layer_idx and module_type:
                    key = f"layer_{layer_idx}.{module_type}"
                    if key not in lora_layers:
                        lora_layers[key] = 0
                    lora_layers[key] += param.numel()

        def print_lora_layers_for_expert(expert_name, expert_model):
            expert_layers = {}
            for name, param in expert_model.named_parameters():
                if "lora_" in name or ".lora_" in name:
                    parts = name.split(".")
                    layer_idx = None
                    for part in parts:
                        if part.isdigit():
                            layer_idx = part
                            break
                    module_type = None
                    for part in parts:
                        if (
                            "proj" in part
                            or "gate" in part
                            or "up" in part
                            or ("down" in part)
                        ):
                            module_type = part
                            break
                    if layer_idx and module_type:
                        key = f"layer_{layer_idx}.{module_type}"
                        if key not in expert_layers:
                            expert_layers[key] = 0
                        expert_layers[key] += param.numel()
            if expert_layers:
                logging.info(f"  [{expert_name}]")
                sorted_keys = sorted(
                    expert_layers.keys(),
                    key=lambda x: (
                        int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0
                    ),
                )
                for key in sorted_keys:
                    params = expert_layers[key]
                    logging.info(f"    - {key}: {params:,} params")

        print_lora_layers_for_expert("und_expert", self.qwen3_vl_with_expert.und_expert)
        print_lora_layers_for_expert("gen_expert", self.qwen3_vl_with_expert.gen_expert)
        print_lora_layers_for_expert("act_expert", self.qwen3_vl_with_expert.act_expert)
        lora_type_counts = {}
        for name, param in self.named_parameters():
            if "lora_A" in name or ".lora_A" in name:
                for part in name.split("."):
                    if (
                        "proj" in part
                        or "gate" in part
                        or "up" in part
                        or ("down" in part)
                    ):
                        lora_type_counts[part] = lora_type_counts.get(part, 0) + 1
                        break
        logging.info("-" * 60)
        logging.info("  LoRA layer count by type:")
        for module_type, count in sorted(lora_type_counts.items()):
            logging.info(f"    - {module_type}: {count} layers")
        logging.info(f"  Total LoRA layers: {sum(lora_type_counts.values())}")
        logging.info("=" * 60)
        logging.info("-" * 60)
        logging.info("  [SKIP] action_in_proj (Action Head - FULL TRAINABLE)")
        logging.info("  [SKIP] action_out_proj (Action Head - FULL TRAINABLE)")
        logging.info("  [SKIP] cosmos (Video Tokenizer - FROZEN)")
        logging.info("=" * 60)
        logging.info(
            f"Applied LoRA with rank={config.lora_rank}, alpha={config.lora_alpha}, dropout={config.lora_dropout}, target_modules={config.lora_target_modules}"
        )

    def _apply_robofl(self):
        """Apply RoboFL to all experts except the action head.

        This method creates multiple LoRA experts per layer with a router to dynamically
        select experts for each input token.

        Each module uses one router and complete expert-specific A/B adapters.
        """
        config = self.config
        lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type="FEATURE_EXTRACTION",
            inference_mode=False,
            enable_robofl=True,
            num_experts=config.robofl_num_experts,
            router_top_k=config.robofl_router_top_k,
        )
        num_experts = config.robofl_num_experts
        logging.info("=" * 60)
        logging.info("Applying RoboFL to model experts:")
        logging.info(f"  - LoRA rank: {config.lora_rank}")
        logging.info(f"  - LoRA alpha: {config.lora_alpha}")
        logging.info(f"  - Number of experts: {num_experts}")
        logging.info(f"  - Router top-k: {config.robofl_router_top_k}")
        logging.info(f"  - Target modules: {config.lora_target_modules}")
        logging.info("-" * 60)
        from peft import inject_adapter_in_model

        for expert_name, expert in [
            ("und_expert", self.qwen3_vl_with_expert.und_expert),
            ("gen_expert", self.qwen3_vl_with_expert.gen_expert),
            ("act_expert", self.qwen3_vl_with_expert.act_expert),
        ]:
            logging.info(f"  Applying RoboFL to {expert_name}...")
            expert = get_peft_model(expert, lora_config, adapter_name="0")
            adapter_names = list(expert.peft_config.keys())
            logging.info(f"    [DEBUG] Adapters after get_peft_model: {adapter_names}")
            for exp_id in range(1, num_experts):
                inject_adapter_in_model(lora_config, expert, str(exp_id))
            adapter_names_after = list(expert.peft_config.keys())
            logging.info(f"    [DEBUG] Adapters after inject: {adapter_names_after}")
            for name, module in expert.named_modules():
                if hasattr(module, "init_lora_router"):
                    module.init_lora_router(
                        num_experts=num_experts, top_k=config.robofl_router_top_k
                    )
                    module.set_robofl_mode(True)
            lora_param_count = 0
            for name, param in expert.named_parameters():
                if "lora_A" in name or "lora_B" in name or "lora_router" in name:
                    param.data = param.data.to(torch.float32)
                    lora_param_count += 1
            logging.info(f"    - Converted {lora_param_count} LoRA params to float32")
            if expert_name == "und_expert":
                self.qwen3_vl_with_expert.und_expert = expert
            elif expert_name == "gen_expert":
                self.qwen3_vl_with_expert.gen_expert = expert
            else:
                self.qwen3_vl_with_expert.act_expert = expert
        logging.info("  Applying RoboFL to state_proj...")
        self._apply_state_proj_robofl(config)
        self.lora_model = self.qwen3_vl_with_expert.und_expert
        self._moe_mode = True
        logging.info("=" * 60)
        logging.info(
            f"Applied RoboFL with rank={config.lora_rank}, num_experts={num_experts}, router_top_k={config.robofl_router_top_k}"
        )

    def _apply_state_proj_robofl(
        self, config, num_experts_override: int | None = None
    ):
        """Manually implement RoboFL for state_proj layer.

        This is needed because state_proj is not part of the PEFT-wrapped model.
        """
        num_experts = (
            config.robofl_num_experts
            if num_experts_override is None
            else num_experts_override
        )
        self.state_proj_lora_A_moe = nn.ModuleList(
            [
                nn.Linear(config.max_state_dim, config.lora_rank, bias=False)
                for _ in range(num_experts)
            ]
        )
        self.state_proj_lora_B_moe = nn.ModuleList(
            [
                nn.Linear(config.lora_rank, self.state_proj.out_features, bias=False)
                for _ in range(num_experts)
            ]
        )
        self.state_proj_router = nn.Parameter(
            torch.zeros(num_experts, config.max_state_dim, dtype=torch.float32)
        )
        nn.init.normal_(self.state_proj_router, std=0.02)
        self.state_proj_lora_scaling = config.lora_alpha / config.lora_rank
        self.state_proj_top_k = config.robofl_router_top_k
        self._stack_lora_weights_state_proj()
        logging.info(
            f"    - Added RoboFL to state_proj: rank={config.lora_rank}, num_experts={num_experts}, top_k={config.robofl_router_top_k}"
        )

    def _stack_lora_weights_state_proj(self):
        """Stack all LoRA expert weights into a single tensor for vectorized computation.

        Registers stacked weights as buffers so they automatically move with .to(device).
        Creates:
            _state_proj_lora_A_stack: [E, Rank, In]   <- Linear(In, Rank).weight = [Rank, In]
            _state_proj_lora_B_stack: [E, Out, Rank]  <- Linear(Rank, Out).weight = [Out, Rank]
        """
        lora_A_list = [m.weight.data for m in self.state_proj_lora_A_moe]
        lora_B_list = [m.weight.data for m in self.state_proj_lora_B_moe]
        self.register_buffer(
            "_state_proj_lora_A_stack",
            torch.stack(lora_A_list, dim=0),
            persistent=False,
        )
        self.register_buffer(
            "_state_proj_lora_B_stack",
            torch.stack(lora_B_list, dim=0),
            persistent=False,
        )

    def state_proj_robofl_forward(self, x):
        """Vectorized forward pass for state_proj RoboFL.

        Computes all E expert outputs in a single batched operation using torch.einsum,
        then applies top-k routing probability weighting and sums.
        Eliminates the Python loop over experts.

        Args:
            x: Input tensor of shape (batch, max_state_dim)

        Returns:
            Output tensor with RoboFL applied.
        """
        base_out = self.state_proj(x)
        base_flat = base_out.reshape(-1, base_out.shape[-1])
        x_flat = x.reshape(-1, x.shape[-1])
        route_x = x
        route_x_flat = route_x.reshape(-1, route_x.shape[-1])
        logits = torch.matmul(route_x_flat.float(), self.state_proj_router.t())
        logits = torch.clamp(logits, min=-50, max=50)
        probs = torch.softmax(logits, dim=-1)
        self._last_state_proj_router_probs = probs.detach()
        top_k = min(self.state_proj_top_k, logits.shape[-1])
        top_k_probs, top_k_indices = torch.topk(probs, top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        if self.training:
            T, E = probs.shape
            expert_mask = torch.zeros(T, E, device=probs.device, dtype=probs.dtype)
            expert_mask.scatter_(1, top_k_indices, 1.0)
            f_i = expert_mask.mean(dim=0)
            P_i = probs.mean(dim=0)
            self.state_proj_aux_loss = E * torch.sum(f_i * P_i)
        else:
            self.state_proj_aux_loss = None
        lora_A_weights = [m.weight for m in self.state_proj_lora_A_moe]
        lora_B_weights = [m.weight for m in self.state_proj_lora_B_moe]
        target_device = x_flat.device
        target_dtype = x_flat.dtype
        lora_A_stack = torch.stack(lora_A_weights, dim=0).to(target_dtype)
        lora_B_stack = torch.stack(lora_B_weights, dim=0).to(target_dtype)
        x_f32 = x_flat.to(lora_A_stack.dtype)
        lora_A_out = torch.einsum("ti, eri -> ter", x_f32, lora_A_stack)
        lora_B_out = torch.einsum("ter, eor -> teo", lora_A_out, lora_B_stack)
        lora_B_out = lora_B_out * self.state_proj_lora_scaling
        T, E, _ = lora_B_out.shape
        gate_weights = torch.zeros(
            T, E, device=lora_B_out.device, dtype=lora_B_out.dtype
        )
        gate_weights.scatter_(1, top_k_indices, top_k_probs.to(lora_B_out.dtype))
        moe_diff = (lora_B_out * gate_weights.unsqueeze(-1)).sum(dim=1)
        result_flat = base_flat + moe_diff
        return result_flat.reshape(*base_out.shape)

    def set_lora_mode(self, mode: str = "lora"):
        """Dynamically switch between LoRA and RoboFL modes.

        Args:
            mode: "lora" for standard LoRA, "robofl" for RoboFL
        """
        if mode == "lora":
            for module in self.qwen3_vl_with_expert.modules():
                if hasattr(module, "set_robofl_mode"):
                    module.set_robofl_mode(False)
            self._moe_mode = False
            logging.info("Switched to standard LoRA mode")
        elif mode == "robofl":
            for module in self.qwen3_vl_with_expert.modules():
                if hasattr(module, "set_robofl_mode"):
                    module.set_robofl_mode(True)
            self._moe_mode = True
            logging.info("Switched to RoboFL mode")

    def set_requires_grad(self):
        if self._is_any_lora_mode_enabled():
            lora_params = 0
            router_params = 0
            action_head_params = 0
            frozen_params = 0
            is_moe = getattr(self, "_moe_mode", False)
            for name, param in self.named_parameters():
                if (
                    "action_in_proj" in name
                    or "action_out_proj" in name
                    or "action_time_mlp" in name
                ):
                    if "bias" in name:
                        param.requires_grad = False
                        frozen_params += param.numel()
                    else:
                        param.requires_grad = True
                        action_head_params += param.numel()
                elif (
                    "state_proj" in name
                    and "lora_" not in name
                    and ("router" not in name)
                ):
                    param.requires_grad = False
                    frozen_params += param.numel()
                elif (
                    "router" in name and "lora_A" not in name and ("lora_B" not in name)
                ):
                    param.requires_grad = True
                    router_params += param.numel()
                elif is_moe and ("lora_A_moe" in name or "lora_B_moe" in name):
                    param.requires_grad = True
                    lora_params += param.numel()
                elif "lora_" in name or ".lora_" in name:
                    param.requires_grad = True
                    lora_params += param.numel()
                else:
                    param.requires_grad = False
                    frozen_params += param.numel()
            mode_str = "RoboFL" if is_moe else "LoRA"
            logging.info("=" * 60)
            logging.info(f"{mode_str} Mode Enabled - Parameter Summary:")
            logging.info("=" * 60)
            logging.info(
                f"  [{mode_str}] Trainable parameters: {lora_params:,} ({lora_params / 1000000.0:.2f}M)"
            )
            if is_moe:
                logging.info(
                    f"  [Router] Trainable parameters: {router_params:,} ({router_params / 1000000.0:.2f}M)"
                )
            logging.info(
                f"  [Action Head] Trainable parameters: {action_head_params:,} ({action_head_params / 1000000.0:.2f}M)"
            )
            logging.info(
                f"  [Frozen] Base model parameters: {frozen_params:,} ({frozen_params / 1000000.0:.2f}M)"
            )
            total_trainable = lora_params + action_head_params + router_params
            logging.info(
                f"  [Total] Trainable: {total_trainable:,} ({total_trainable / 1000000.0:.2f}M)"
            )
            logging.info("=" * 60)
            return
        if self.config.freeze_vision_encoder:
            self.qwen3_vl_with_expert.und_expert.visual.eval()
            for params in self.qwen3_vl_with_expert.und_expert.visual.parameters():
                params.requires_grad = False
        if self.config.train_expert_only:
            self.qwen3_vl_with_expert.und_expert.eval()
            for params in self.qwen3_vl_with_expert.und_expert.parameters():
                params.requires_grad = False
        if self.config.train_vlm_only:
            self.qwen3_vl_with_expert.gen_expert.eval()
            for params in self.qwen3_vl_with_expert.gen_expert.parameters():
                params.requires_grad = False
            self.qwen3_vl_with_expert.act_expert.eval()
            for params in self.qwen3_vl_with_expert.act_expert.parameters():
                params.requires_grad = False
        self.cosmos.eval()
        for params in self.cosmos.parameters():
            params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self._is_any_lora_mode_enabled():
            return self
        if self.config.freeze_vision_encoder:
            self.qwen3_vl_with_expert.und_expert.visual.eval()
        if self.config.train_expert_only:
            self.qwen3_vl_with_expert.und_expert.eval()
        self.cosmos.eval()
        return self

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        try:
            self.qwen3_vl_with_expert.und_expert.language_model.gradient_checkpointing = True
        except:
            pass
        try:
            self.qwen3_vl_with_expert.und_expert.visual.gradient_checkpointing = True
        except:
            pass
        try:
            self.qwen3_vl_with_expert.gen_expert.gradient_checkpointing = True
        except:
            pass
        try:
            self.qwen3_vl_with_expert.act_expert.gradient_checkpointing = True
        except:
            pass

        def try_enable_checkpointing(model):
            if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
                base = model.base_model.model
                if hasattr(base, "gradient_checkpointing"):
                    base.gradient_checkpointing = True
                    logging.info(f"Enabled gradient checkpointing on PEFT base model")
            elif hasattr(model, "gradient_checkpointing"):
                model.gradient_checkpointing = True

        try:
            try_enable_checkpointing(self.qwen3_vl_with_expert.und_expert)
        except Exception as e:
            logging.warning(
                f"Could not enable gradient checkpointing on und_expert: {e}"
            )
        try:
            try_enable_checkpointing(self.qwen3_vl_with_expert.gen_expert)
        except Exception as e:
            logging.warning(
                f"Could not enable gradient checkpointing on gen_expert: {e}"
            )
        try:
            try_enable_checkpointing(self.qwen3_vl_with_expert.act_expert)
        except Exception as e:
            logging.warning(
                f"Could not enable gradient checkpointing on act_expert: {e}"
            )
        logging.info("Enabled gradient checkpointing for QwenA1 model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.qwen3_vl_with_expert.und_expert.language_model.gradient_checkpointing = (
            False
        )
        self.qwen3_vl_with_expert.und_expert.visual.gradient_checkpointing = False
        self.qwen3_vl_with_expert.gen_expert.gradient_checkpointing = False
        self.qwen3_vl_with_expert.act_expert.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing for QwenA1 model")

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(
            self.config.time_sampling_beta_alpha,
            self.config.time_sampling_beta_beta,
            bsize,
            device,
        )
        time = (
            time_beta * self.config.time_sampling_scale
            + self.config.time_sampling_offset
        )
        return time.to(dtype=torch.float32, device=device)

    @dynamo.disable
    def embed_prefix(
        self, pixel_values, image_grid_thw, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_token_id = self.qwen3_vl_with_expert.und_expert.config.image_token_id
        D1 = pixel_values.shape[-1]
        pixel_values = pixel_values.view(-1, D1)
        image_grid_thw = image_grid_thw.view(-1, 3)
        image_embs, _ = self.qwen3_vl_with_expert.und_expert.visual(
            pixel_values, image_grid_thw
        )
        embs = self.qwen3_vl_with_expert.und_expert.get_input_embeddings()(lang_tokens)
        B, L, D2 = embs.shape
        embs = embs.view(-1, D2)
        lang_tokens = lang_tokens.view(-1)
        embs[lang_tokens == image_token_id] = image_embs
        embs = embs.view(B, L, D2)
        pad_masks = lang_masks.to(torch.bool)
        att_masks = torch.zeros_like(
            pad_masks, dtype=torch.bool, device=pad_masks.device
        )
        return (embs, pad_masks, att_masks)

    def get_cosmos_features(self, images):
        shape = images.shape[:-3]
        c, h, w = images.shape[-3:]
        images = images.reshape(-1, c, h, w)
        images = F.interpolate(
            images, size=(256, 256), mode="bilinear", align_corners=False
        )
        images = images * 2 - 1
        features = self.cosmos.encode(images)
        c, h, w = features.shape[-3:]
        features = features.view(*shape, c, h, w)
        return features

    def embed_middle(self, images, img_masks):
        device = images[0].device
        B, N_view, T = images.shape[:3]
        features = self.get_cosmos_features(images)
        self._last_current_cosmos_features = None
        B, N_view, T = features.shape[:3]
        features = rearrange(features, "b n t c h w -> (b n t) c h w")
        features = self.cosmos_in_proj(features)
        features = self.downsample_conv(features)
        features = rearrange(
            features, "(b n t) c h w -> b n t c h w", b=B, n=N_view, t=T
        )
        self.cosmos_feat_shape = features.shape
        B, N_view, T, _, H, W = features.shape
        embs = rearrange(features, "b n t c h w -> b (n t h w) c", b=B, n=N_view, t=T)
        pad_masks = torch.zeros((B, N_view, T, H, W), dtype=torch.bool, device=device)
        pad_masks[img_masks] = True
        pad_masks = rearrange(pad_masks, "b n t h w -> b (n t h w)", b=B, n=N_view, t=T)
        att_masks = [1] + [0] * (embs.shape[1] - 1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(B, len(att_masks))
        return (embs, pad_masks, att_masks)

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []
        if self.state_proj.weight.dtype == torch.float32:
            state = state.to(torch.float32)

        def state_proj_func(state):
            output = self.state_proj(state)
            if self.config.use_lora and (not getattr(self, "_moe_mode", False)):
                if hasattr(self, "state_proj_lora_A"):
                    lora_a_out = self.state_proj_lora_A(state)
                    lora_b_out = self.state_proj_lora_B(lora_a_out)
                    output = output + lora_b_out * self.state_proj_lora_scaling
            return output

        if getattr(self, "_moe_mode", False) and hasattr(
            self, "state_proj_robofl_forward"
        ):
            state_emb = self.state_proj_robofl_forward(state)
        else:
            state_emb = self._apply_checkpoint(state_proj_func, state)
        embs.append(state_emb[:, None, :])
        bsize = state_emb.shape[0]
        device = state_emb.device
        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        def mlp_func(action_time_emb):
            x = self.action_time_mlp_in(action_time_emb)
            x = F.silu(x)
            return self.action_time_mlp_out(x)

        action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
        embs.append(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(
            bsize, action_time_dim, dtype=torch.bool, device=timestep.device
        )
        pad_masks.append(action_time_mask)
        att_masks += [1] + [0] * (self.config.chunk_size - 1)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return (embs, pad_masks, att_masks)

    def get_position_ids(self, lang_tokens, image_grid_thw, pad_masks):
        L = lang_tokens.shape[1]
        pseudo_avail_token_id = 777
        padded_lang_tokens = (
            torch.ones_like(pad_masks).to(lang_tokens) * pseudo_avail_token_id
        )
        padded_lang_tokens[:, :L] = lang_tokens
        attention_mask = pad_masks.to(lang_tokens)
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.view(-1, 3)
        und_expert = self.qwen3_vl_with_expert.und_expert
        if self._is_any_lora_mode_enabled() and hasattr(und_expert, "base_model"):
            und_expert_model = und_expert.base_model.model.model
        else:
            und_expert_model = und_expert.model
        position_ids, rope_deltas = und_expert_model.get_rope_index(
            padded_lang_tokens, image_grid_thw, attention_mask=attention_mask
        )
        return (position_ids, rope_deltas)

    def _get_masked_view_cached_positions(
        self,
        lang_tokens,
        image_grid_thw,
        prefix_pad_masks,
        middle_pad_masks,
        suffix_length,
    ):
        """Compute middle/suffix RoPE positions with the training-time mask."""
        prefix_length = prefix_pad_masks.shape[1]
        middle_length = middle_pad_masks.shape[1]
        suffix_pad_masks = torch.ones(
            prefix_pad_masks.shape[0],
            suffix_length,
            dtype=torch.bool,
            device=prefix_pad_masks.device,
        )
        full_pad_masks = torch.cat(
            [prefix_pad_masks, middle_pad_masks, suffix_pad_masks], dim=1
        )
        full_position_ids, _ = self.get_position_ids(
            lang_tokens, image_grid_thw, full_pad_masks
        )
        return (
            full_position_ids[:, :, prefix_length : prefix_length + middle_length],
            full_position_ids[:, :, prefix_length + middle_length :],
        )

    def decode_cosmos(self, features):
        b, n, t, c, h, w = self.cosmos_feat_shape
        features = rearrange(
            features, "b (n t h w) c -> b n t c h w", b=b, n=n, t=t, h=h, w=w
        )
        features = features.mean(2)
        features = rearrange(features, "b n c h w -> (b n) c h w")
        features = self.upsample_conv(features)
        h_upsampled, w_upsampled = features.shape[-2:]
        features = features.permute(0, 2, 3, 1)
        features = features.reshape(b * n, -1, c)
        features = self.cosmos_out_proj(self.cosmos_out_layer_norm(features))
        features = features.view(b, n, h_upsampled, w_upsampled, features.shape[-1])
        features = features.permute(0, 1, 4, 2, 3)
        return features

    def forward(
        self,
        images,
        img_masks,
        pixel_values,
        image_grid_thw,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss."""
        import time as _time

        _t0 = _time.perf_counter()
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        _t1 = _time.perf_counter()
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            pixel_values, image_grid_thw, lang_tokens, lang_masks
        )
        middle_embs, middle_pad_masks, middle_att_masks = self.embed_middle(
            images[:, :, :2], img_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state, x_t, time
        )
        _t2 = _time.perf_counter()
        if (
            self.qwen3_vl_with_expert.und_expert.language_model.layers[
                0
            ].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            middle_embs = middle_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
        pad_masks = torch.cat(
            [prefix_pad_masks, middle_pad_masks, suffix_pad_masks], dim=1
        )
        att_masks = torch.cat(
            [prefix_att_masks, middle_att_masks, suffix_att_masks], dim=1
        )
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids, rope_deltas = self.get_position_ids(
            lang_tokens, image_grid_thw, pad_masks
        )
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(
            prefix_embs, middle_embs, suffix_embs, att_2d_masks_4d, position_ids
        ):
            (_, middle_out, suffix_out), _ = self.qwen3_vl_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, middle_embs, suffix_embs],
                use_cache=False,
            )
            return (middle_out, suffix_out)

        _t3 = _time.perf_counter()
        middle_out, suffix_out = self._apply_checkpoint(
            forward_func,
            prefix_embs,
            middle_embs,
            suffix_embs,
            att_2d_masks_4d,
            position_ids,
        )
        _t4 = _time.perf_counter()

        def cosmos_out_func(middle_out):
            return self.decode_cosmos(middle_out)

        pred_cosmos_features = self._apply_checkpoint(
            cosmos_out_func, middle_out.to(dtype=torch.float32)
        )
        _t5 = _time.perf_counter()
        future_embs = self.get_cosmos_features(images[:, :, 2])
        loss_gen = F.mse_loss(
            pred_cosmos_features[img_masks],
            future_embs.to(dtype=torch.float32)[img_masks],
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
        _t6 = _time.perf_counter()
        loss_action = F.mse_loss(u_t, v_t, reduction="none")
        _t_total = _time.perf_counter()
        self._fw_timing = {
            "noise_sample": (_t1 - _t0) * 1000,
            "embedding": (_t2 - _t1) * 1000,
            "transformer": (_t4 - _t3) * 1000,
            "cosmos": (_t5 - _t4) * 1000,
            "action_proj": (_t6 - _t5) * 1000,
            "total": (_t_total - _t0) * 1000,
        }
        return (loss_action, loss_gen)

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        pixel_values,
        image_grid_thw,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        num_steps=None,
        decode_image=False,
    ) -> Tensor:
        """Do a full inference forward and compute the action."""
        if num_steps is None:
            num_steps = self.config.num_inference_steps
        bsize = state.shape[0]
        device = state.device
        dtype = state.dtype
        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            pixel_values, image_grid_thw, lang_tokens, lang_masks
        )
        prefix_position_ids, rope_deltas = self.get_position_ids(
            lang_tokens, image_grid_thw, prefix_pad_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.qwen3_vl_with_expert.und_expert.language_model.config._attn_implementation = "eager"

        def prefix_forward():
            return self.qwen3_vl_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None, None],
                use_cache=True,
            )

        _, past_key_values = prefix_forward()
        max_prefix_position_ids = prefix_position_ids.max(dim=-1, keepdim=True).values
        middle_embs, middle_pad_masks, middle_att_masks = self.embed_middle(
            images[:, :, :2], img_masks
        )
        middle_len = middle_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, middle_len, prefix_len
        )
        middle_att_2d_masks = make_att_2d_masks(middle_pad_masks, middle_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, middle_att_2d_masks], dim=2)
        middle_position_ids = (
            torch.arange(1, middle_len + 1).repeat(3, 1, 1).to(max_prefix_position_ids)
            + max_prefix_position_ids
        )
        suffix_position_ids = None
        view_valid = img_masks.reshape(img_masks.shape[0], img_masks.shape[1], -1).any(
            dim=2
        )
        masked_view = view_valid.any(dim=1) & ~view_valid.all(dim=1)
        if masked_view.any():
            suffix_len = 1 + self.config.chunk_size
            fixed_middle_position_ids, fixed_suffix_position_ids = (
                self._get_masked_view_cached_positions(
                    lang_tokens,
                    image_grid_thw,
                    prefix_pad_masks,
                    middle_pad_masks,
                    suffix_len,
                )
            )
            suffix_position_ids = (
                torch.arange(1, suffix_len + 1)
                .repeat(3, 1, 1)
                .to(max_prefix_position_ids)
                + middle_position_ids.max(dim=-1, keepdim=True).values
            )
            suffix_position_ids = torch.where(
                masked_view[None, :, None],
                fixed_suffix_position_ids,
                suffix_position_ids,
            )
            middle_position_ids = torch.where(
                masked_view[None, :, None],
                fixed_middle_position_ids,
                middle_position_ids,
            )
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.qwen3_vl_with_expert.gen_expert.config._attn_implementation = "eager"
        (_, middle_out, _), past_key_values = self.qwen3_vl_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=middle_position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, middle_embs, None],
            use_cache=True,
        )
        max_position_ids = middle_position_ids.max(dim=-1, keepdim=True).values
        curr_pad_masks = torch.cat([prefix_pad_masks, middle_pad_masks], dim=1)
        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                curr_pad_masks,
                past_key_values,
                max_position_ids,
                x_t.to(dtype),
                expanded_time.to(dtype),
                position_ids=suffix_position_ids,
            )
            x_t = x_t + dt * v_t
            time += dt
        if decode_image:

            def cosmos_out_func(middle_out):
                return self.decode_cosmos(middle_out)

            pred_cosmos_features = self._apply_checkpoint(
                cosmos_out_func, middle_out.to(dtype=torch.bfloat16)
            )
            pred_cosmos_features = pred_cosmos_features.squeeze(0)
            recon_images = self.cosmos.decode(pred_cosmos_features.squeeze(0))
        else:
            recon_images = None
        return (x_t, recon_images)

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        max_prefix_position_ids,
        x_t,
        timestep,
        position_ids=None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state, x_t, timestep
        )
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        if position_ids is None:
            position_ids = (
                torch.arange(1, suffix_len + 1)
                .repeat(3, 1, 1)
                .to(max_prefix_position_ids)
                + max_prefix_position_ids
            )
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.qwen3_vl_with_expert.act_expert.config._attn_implementation = "eager"
        outputs_embeds, _ = self.qwen3_vl_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, None, suffix_embs],
            use_cache=False,
        )
        suffix_out = outputs_embeds[2]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


class QwenA1Policy(PreTrainedPolicy):
    """InternVLA-A1-3B (Qwen-A1) Policy for LeRobot."""

    config_class = QwenA1Config
    name = "qwena1"

    def get_aux_loss(self):
        """Collect and sum auxiliary (load-balancing) losses from all RoboFL layers.

        Traverses all modules in the QwenA1 model (PEFT-injected LoRA layers and
        manually implemented state_proj MoE) and returns the mean aux_loss.

        Returns:
            Scalar tensor with mean aux_loss across all MoE layers.
        """
        total_aux_loss = 0.0
        count = 0
        for module in self.model.qwen3_vl_with_expert.modules():
            if hasattr(module, "aux_loss") and isinstance(
                module.aux_loss, torch.Tensor
            ):
                total_aux_loss = total_aux_loss + module.aux_loss
                count += 1
        if hasattr(self.model, "state_proj_aux_loss") and isinstance(
            self.model.state_proj_aux_loss, torch.Tensor
        ):
            total_aux_loss = total_aux_loss + self.model.state_proj_aux_loss
            count += 1
        if count == 0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return total_aux_loss / count

    def __init__(self, config: QwenA1Config):
        """
        Args:
            config: Policy configuration class instance.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = QwenA1(config)
        self._last_pcea_scores: dict[str, Tensor] = {}
        self._last_pcea_counts: dict[str, int] = {}
        self._warned_robofl_unsupported = False
        self.model.to(config.device)
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: QwenA1Config | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,
        **kwargs,
    ):
        """
        Override from_pretrained to apply LoRA AFTER weights are loaded.
        This ensures pretrained weights load correctly before LoRA modifies the model structure.
        """
        policy = super().from_pretrained(
            pretrained_name_or_path,
            config=config,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )
        logging.info(
            f"[from_pretrained] Checking LoRA config: hasattr(config)={hasattr(policy, 'config')}"
        )
        if hasattr(policy, "config"):
            logging.info(f"[from_pretrained] policy.config type: {type(policy.config)}")
        else:
            logging.info("[from_pretrained] policy has no config attribute")
        if hasattr(policy, "config") and policy.model._is_any_lora_mode_enabled():
            if not PEFt_AVAILABLE:
                raise ImportError(
                    "peft is required for LoRA/RoboFL training. Please install it with: pip install peft"
                )
            policy.model.train()
            if policy.config.use_robofl:
                logging.info(
                    f"[from_pretrained] Calling _apply_robofl with num_experts={policy.config.robofl_num_experts}"
                )
                policy.model._apply_robofl()
                policy.model._lora_applied = True
                logging.info(
                    f"Applied RoboFL after loading pretrained weights from {pretrained_name_or_path}"
                )
            elif policy.config.use_lora:
                logging.info(f"[from_pretrained] Calling _apply_lora (standard LoRA)")
                policy.model._apply_lora()
                policy.model._lora_applied = True
                logging.info(
                    f"Applied LoRA after loading pretrained weights from {pretrained_name_or_path}"
                )
            policy.model.set_requires_grad()
        if hasattr(policy, "config") and policy.config.gradient_checkpointing:
            policy.model.gradient_checkpointing_enable()
            logging.info("Enabled gradient checkpointing after LoRA application")
        return policy

    def __str__(self) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append(f"Policy: {self.__class__.__name__}")
        lines.append("")
        num_total_params = sum(
            (p.numel() for p in self.parameters() if p.requires_grad)
        )
        num_trainable_params = sum((p.numel() for p in self.parameters()))
        num_und = sum(
            (p.numel() for p in self.model.qwen3_vl_with_expert.und_expert.parameters())
        )
        num_gen = sum(
            (p.numel() for p in self.model.qwen3_vl_with_expert.gen_expert.parameters())
        )
        num_act = sum(
            (p.numel() for p in self.model.qwen3_vl_with_expert.act_expert.parameters())
        )
        lines.append("Parameter statistics:")
        lines.append(
            f"  - Total params        : {num_total_params} ({format_big_number(num_total_params)})"
        )
        lines.append(
            f"  - Trainable params    : {num_trainable_params} ({format_big_number(num_trainable_params)})"
        )
        lines.append(
            f"  - Und params          : {num_und} ({format_big_number(num_und)})"
        )
        lines.append(
            f"  - Gen params          : {num_gen} ({format_big_number(num_gen)})"
        )
        lines.append(
            f"  - Act params          : {num_act} ({format_big_number(num_act)})"
        )
        lines.append("=" * 60)
        return "\n".join(lines)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.model.cosmos.to(torch.bfloat16)
        self.model.action_out_proj.to(torch.float32)
        return self

    def get_optim_params(self):
        """Return only trainable parameters (requires_grad=True) for optimizer."""
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        total_params = sum((p.numel() for p in self.parameters()))
        trainable_count = sum((p.numel() for p in trainable_params))
        logging.info(
            f"[get_optim_params] Total params: {total_params:,}, Trainable: {trainable_count:,} ({trainable_count / total_params * 100:.2f}%)"
        )
        return trainable_params

    def reset(self):
        """Reset internal state - called when environment resets."""
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def _preprocess_images(
        self, batch: dict[str, Tensor]
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Preprocess images for the model."""
        images = []
        img_masks = []
        for img_idx in range(3):
            img = batch[f"{OBS_IMAGES}.image{img_idx}"]
            mask = batch[f"{OBS_IMAGES}.image{img_idx}_mask"]
            images.append(img)
            img_masks.append(mask)
        images = torch.stack(images, dim=1)
        img_masks = torch.stack(img_masks, dim=1)
        return (images, img_masks)

    def prepare_state(self, batch):
        """Pad state"""
        state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    def prepare_gen_features(self, batch):
        images = torch.stack([batch[f"{OBS_IMAGES}.image{i}"] for i in range(3)], dim=1)
        B, N_view, T = images.shape[:3]
        images = rearrange(images, "b n t c h w -> (b n t) c h w")
        images = F.interpolate(
            images, size=(256, 256), mode="bilinear", align_corners=False
        )
        images = images * 2 - 1
        features = self.model.cosmos.encode(images)
        features = rearrange(
            features, "(b n t) c h w -> b n t c h w", b=B, n=N_view, t=T
        )
        return features

    def _robofl_module_key(self, name: str) -> tuple[str | None, str | None]:
        if name.startswith("und_expert.") or ".und_expert." in name:
            branch = "und"
        elif name.startswith("gen_expert.") or ".gen_expert." in name:
            branch = "gen"
        elif name.startswith("act_expert.") or ".act_expert." in name:
            branch = "act"
        else:
            return (None, None)
        marker = ".layers."
        idx = name.find(marker)
        if idx < 0:
            idx = name.find("layers.")
            if idx < 0:
                return (None, None)
            key = name[idx:]
        else:
            key = name[idx + 1 :]
        if key.endswith(".base_layer"):
            key = key[: -len(".base_layer")]
        return (branch, key)

    def _robofl_valid_mask(
        self, branch: str, num_rows: int, batch: dict[str, Tensor], device: torch.device
    ) -> Tensor | None:
        if branch == "und":
            mask = batch.get(f"{OBS_PREFIX}attention_mask")
            if mask is None:
                return None
            mask = mask.to(device=device, dtype=torch.bool).reshape(-1)
        elif branch == "gen":
            feature_shape = getattr(self.model, "cosmos_feat_shape", None)
            image_masks = [batch.get(f"{OBS_IMAGES}.image{i}_mask") for i in range(3)]
            if feature_shape is None or any((mask is None for mask in image_masks)):
                return None
            batch_size, num_views, num_frames, _, height, width = feature_shape
            view_time_masks = []
            for mask in image_masks:
                mask = mask.to(device=device, dtype=torch.bool).reshape(batch_size, -1)
                if mask.shape[1] == 1 and num_frames > 1:
                    mask = mask.expand(batch_size, num_frames)
                elif mask.shape[1] < num_frames:
                    return None
                else:
                    mask = mask[:, :num_frames]
                view_time_masks.append(mask)
            view_time_mask = torch.stack(view_time_masks, dim=1)
            if tuple(view_time_mask.shape) != (batch_size, num_views, num_frames):
                return None
            mask = (
                view_time_mask[:, :, :, None, None]
                .expand(batch_size, num_views, num_frames, height, width)
                .reshape(-1)
            )
        elif branch == "act":
            batch_size = int(batch[ACTION].shape[0])
            if batch_size <= 0 or num_rows % batch_size != 0:
                return None
            rows_per_sample = num_rows // batch_size
            if rows_per_sample <= 1:
                return None
            token_pos = torch.arange(num_rows, device=device) % rows_per_sample
            mask = token_pos > 0
        else:
            return None
        if mask.numel() != num_rows:
            return None
        return mask

    def _robofl_pool_router_probs(
        self, probs: Tensor, sample_idx: Tensor, branch: str, batch: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor] | None:
        if (
            probs.ndim != 2
            or sample_idx.ndim != 1
            or probs.shape[0] != sample_idx.shape[0]
        ):
            return None
        device = probs.device
        batch_size = int(batch[ACTION].shape[0])
        if batch_size <= 0:
            return None
        sample_idx = sample_idx.to(device=device, dtype=torch.long)
        if (
            sample_idx.numel() == 0
            or int(sample_idx.min().item()) < 0
            or int(sample_idx.max().item()) >= batch_size
        ):
            return None
        valid_mask = self._robofl_valid_mask(branch, probs.shape[0], batch, device)
        if valid_mask is None:
            return None
        valid_probs = probs.float()[valid_mask]
        valid_sample_idx = sample_idx[valid_mask]
        if valid_probs.numel() == 0 and branch != "act":
            return None
        sums = torch.zeros(
            batch_size, probs.shape[-1], device=device, dtype=torch.float32
        )
        counts = torch.zeros(batch_size, device=device, dtype=torch.float32)
        sums.index_add_(0, valid_sample_idx, valid_probs)
        counts.index_add_(
            0, valid_sample_idx, torch.ones_like(valid_sample_idx, dtype=torch.float32)
        )
        valid_samples = counts > 0
        pooled = sums / counts.clamp_min(1.0)[:, None]
        pooled = pooled / pooled.sum(dim=-1, keepdim=True).clamp_min(
            float(getattr(self.config, "fard_eps", 1e-08))
        )
        return (pooled, valid_samples)

    @staticmethod
    def _robofl_js_divergence(p: Tensor, q: Tensor, eps: float) -> Tensor:
        p = p.clamp_min(eps)
        q = q.clamp_min(eps)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(eps)
        m = 0.5 * (p + q)
        return 0.5 * (p * (p.log() - m.log())).sum(dim=-1) + 0.5 * (
            q * (q.log() - m.log())
        ).sum(dim=-1)

    def _compute_robofl_losses(
        self, batch: dict[str, Tensor], reference_loss: Tensor
    ) -> tuple[Tensor, dict]:
        self._last_pcea_scores = {}
        self._last_pcea_counts = {}
        enabled = bool(
            getattr(self.config, "enable_fard", False)
            or getattr(self.config, "enable_pcea", False)
        )
        if not enabled:
            return (
                reference_loss.new_zeros(()),
                {
                    "loss_fard": 0.0,
                    "loss_fard_weighted": 0.0,
                    "fard_triplets": 0,
                    "fard_confidence": 0.0,
                    "fard_ug_agreement": 0.0,
                    "fard_reliability": 0.0,
                    "fard_js_fg_a": 0.0,
                },
            )
        unsupported = False
        if unsupported:
            raise RuntimeError(
                "FARD/PCEA require standard single-router RoboFL with complete A/B experts"
            )
        grouped: dict[str, dict[str, tuple[str, dict]]] = {}
        for module_name, module in self.model.named_modules():
            observables = getattr(module, "_last_router_observables", None)
            if not observables or "router" not in observables:
                continue
            router_obs = observables["router"]
            probs = router_obs.get("p")
            sample_idx = router_obs.get("sample_idx")
            if probs is None or sample_idx is None:
                continue
            branch, key = self._robofl_module_key(module_name)
            if branch is None or key is None:
                continue
            grouped.setdefault(key, {})[branch] = (module_name, router_obs)
        eps = float(getattr(self.config, "fard_eps", 1e-08))
        loss_terms = []
        confidence_terms = []
        agreement_terms = []
        reliability_terms = []
        js_terms = []
        pcea_scores: dict[str, Tensor] = {}
        pcea_counts: dict[str, int] = {}
        for branch_map in grouped.values():
            if not all((branch in branch_map for branch in ("und", "gen", "act"))):
                continue
            pooled = {}
            module_names = {}
            sample_valid = {}
            for branch in ("und", "gen", "act"):
                module_name, router_obs = branch_map[branch]
                pooled_result = self._robofl_pool_router_probs(
                    router_obs["p"], router_obs["sample_idx"], branch, batch
                )
                if pooled_result is None:
                    pooled = {}
                    break
                pooled[branch], sample_valid[branch] = pooled_result
                module_names[branch] = module_name
            if not pooled:
                continue
            valid_samples = (
                sample_valid["und"] & sample_valid["gen"] & sample_valid["act"]
            )
            if not bool(valid_samples.any()):
                continue
            q_und = pooled["und"][valid_samples]
            q_gen = pooled["gen"][valid_samples]
            q_act = pooled["act"][valid_samples]
            q_und_detached = q_und.detach()
            q_gen_detached = q_gen.detach()
            teacher_detached, agreement, confidence, reliability = foresight_consensus(
                q_und_detached, q_gen_detached, eps
            )
            teacher_detached = teacher_detached.detach()
            agreement = agreement.detach()
            confidence = confidence.detach()
            reliability = reliability.detach()
            q_act_safe = q_act.clamp_min(eps)
            q_act_safe = q_act_safe / q_act_safe.sum(dim=-1, keepdim=True).clamp_min(
                eps
            )
            teacher_action_js = self._robofl_js_divergence(
                teacher_detached, q_act_safe, eps
            )
            loss_terms.append((reliability * teacher_action_js).mean())
            confidence_terms.append(confidence.mean().detach())
            agreement_terms.append(agreement.mean().detach())
            reliability_terms.append(reliability.mean().detach())
            js_terms.append(teacher_action_js.mean().detach())
            consensus = three_path_consensus(
                q_und_detached, q_gen_detached, q_act_safe.detach(), eps
            ).sum(dim=0)
            if (
                bool(torch.isfinite(consensus).all())
                and float(consensus.sum().item()) > 0.0
            ):
                for branch in ("und", "gen", "act"):
                    pcea_scores[module_names[branch]] = consensus.detach().cpu()
                    pcea_counts[module_names[branch]] = int(valid_samples.sum().item())
        if not loss_terms:
            return (
                reference_loss.new_zeros(()),
                {
                    "loss_fard": 0.0,
                    "loss_fard_weighted": 0.0,
                    "fard_triplets": 0,
                    "fard_confidence": 0.0,
                    "fard_ug_agreement": 0.0,
                    "fard_reliability": 0.0,
                    "fard_js_fg_a": 0.0,
                },
            )
        loss_fard = torch.stack(loss_terms).mean()
        lambda_fard = float(getattr(self.config, "lambda_fard", 0.01))
        warmup_rounds = int(getattr(self.config, "fard_warmup_rounds", 0))
        current_round = int(getattr(self.config, "fard_current_round", warmup_rounds))
        if warmup_rounds > 0:
            warmup_scale = min(
                1.0, max(0.0, float(current_round + 1) / float(warmup_rounds))
            )
        else:
            warmup_scale = 1.0
        effective_lambda_fard = lambda_fard * warmup_scale
        weighted_fard = (
            effective_lambda_fard * loss_fard
            if bool(getattr(self.config, "enable_fard", False))
            else loss_fard.new_zeros(())
        )
        self._last_pcea_scores = (
            pcea_scores if bool(getattr(self.config, "enable_pcea", False)) else {}
        )
        self._last_pcea_counts = (
            pcea_counts if bool(getattr(self.config, "enable_pcea", False)) else {}
        )
        metrics = {
            "loss_fard": float(loss_fard.detach().item()),
            "loss_fard_weighted": float(weighted_fard.detach().item()),
            "lambda_fard_effective": effective_lambda_fard
            if bool(getattr(self.config, "enable_fard", False))
            else 0.0,
            "fard_triplets": len(loss_terms),
            "fard_confidence": float(torch.stack(confidence_terms).mean().item())
            if confidence_terms
            else 0.0,
            "fard_ug_agreement": float(torch.stack(agreement_terms).mean().item())
            if agreement_terms
            else 0.0,
            "fard_reliability": float(torch.stack(reliability_terms).mean().item())
            if reliability_terms
            else 0.0,
            "fard_js_fg_a": float(torch.stack(js_terms).mean().item())
            if js_terms
            else 0.0,
        }
        return (weighted_fard, metrics)

    def get_last_pcea_scores(self) -> dict[str, Tensor]:
        return {name: scores.clone() for name, scores in self._last_pcea_scores.items()}

    def get_last_pcea_counts(self) -> dict[str, int]:
        return dict(self._last_pcea_counts)

    def clear_robofl_router_caches(self) -> None:
        self._last_pcea_scores = {}
        self._last_pcea_counts = {}
        for module in self.model.qwen3_vl_with_expert.modules():
            if hasattr(module, "_last_router_observables"):
                module._last_router_observables = None

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single action given environment observations."""
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], decode_image=False
    ) -> Tensor:
        """Predict a chunk of actions given environment observations."""
        self.eval()
        pixel_values = batch[f"{OBS_PREFIX}pixel_values"]
        image_grid_thw = batch[f"{OBS_PREFIX}image_grid_thw"]
        lang_tokens = batch[f"{OBS_PREFIX}input_ids"]
        lang_masks = batch[f"{OBS_PREFIX}attention_mask"]
        state = self.prepare_state(batch)
        images, img_masks = self._preprocess_images(batch)
        actions, recon_images = self.model.sample_actions(
            images,
            img_masks,
            pixel_values,
            image_grid_thw,
            lang_tokens,
            lang_masks,
            state,
            decode_image=decode_image,
        )
        original_action_dim = self.config.output_features[ACTION].shape[0]
        actions = actions[:, :, :original_action_dim]
        return (actions, recon_images)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Run the batch through the model and compute the loss for training."""
        pixel_values = batch[f"{OBS_PREFIX}pixel_values"]
        image_grid_thw = batch[f"{OBS_PREFIX}image_grid_thw"]
        lang_tokens = batch[f"{OBS_PREFIX}input_ids"]
        lang_masks = batch[f"{OBS_PREFIX}attention_mask"]
        images, img_masks = self._preprocess_images(batch)
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)
        losses_action, loss_gen = self.model.forward(
            images,
            img_masks,
            pixel_values,
            image_grid_thw,
            lang_tokens,
            lang_masks,
            state,
            actions,
        )
        original_action_dim = self.config.output_features[ACTION].shape[0]
        losses_action = losses_action[:, :, :original_action_dim]
        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(
                device=losses_action.device, dtype=torch.bool
            )
            if action_is_pad.ndim == 1:
                action_is_pad = action_is_pad.unsqueeze(0)
            if action_is_pad.shape[:2] != losses_action.shape[:2]:
                raise ValueError(
                    f"action_is_pad shape does not match action loss: {tuple(action_is_pad.shape)} != {tuple(losses_action.shape[:2])}"
                )
            valid = (~action_is_pad).unsqueeze(-1)
            losses_action = losses_action * valid
            loss_action = losses_action.sum() / valid.expand_as(
                losses_action
            ).sum().clamp_min(1)
        else:
            loss_action = losses_action.mean()
        aux_loss = self.get_aux_loss()
        lambda_aux = getattr(self.config, "lambda_aux", 0.001)
        weighted_aux_loss = lambda_aux * aux_loss
        router_regularization = weighted_aux_loss
        weighted_fard_loss, robofl_metrics = self._compute_robofl_losses(
            batch, loss_action
        )
        loss = (
            loss_action
            + self.config.lambda_gen * loss_gen
            + router_regularization
            + weighted_fard_loss
        )
        loss_dict = {
            "loss": loss.item(),
            "loss_action": loss_action.item(),
            "loss_gen": loss_gen.item(),
            "loss_aux": aux_loss.item()
            if torch.is_tensor(aux_loss)
            else float(aux_loss),
            "loss_aux_weighted": weighted_aux_loss.item()
            if torch.is_tensor(weighted_aux_loss)
            else float(weighted_aux_loss),
            "loss_router_regularization": router_regularization.item()
            if torch.is_tensor(router_regularization)
            else float(router_regularization),
            "lambda_aux": lambda_aux,
        }
        loss_dict.update(robofl_metrics)
        losses_action = losses_action.mean(dim=[0, 1]).detach().cpu().numpy().tolist()
        loss_dict.update(
            {
                f"loss_action_dim{i}": losses_action[i]
                for i in range(original_action_dim)
            }
        )
        return (loss, loss_dict)
