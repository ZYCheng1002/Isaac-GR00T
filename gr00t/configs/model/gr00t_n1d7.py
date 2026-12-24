# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import MISSING, asdict, dataclass, field, is_dataclass
from enum import Enum
import json
from pathlib import Path

import torch
from transformers import PretrainedConfig

from . import register_model_config


@dataclass
class Gr00tN1d7Config(PretrainedConfig):
    """Unified configuration for Gr00tN1d7 model with backbone and action head.

    Gr00tN1d7 uses the Cosmos-Reason2-2B (Qwen3-VL architecture) VLM backbone,
    replacing the Eagle backbone used in Gr00tN1d6.
    """

    # Model identification
    model_type: str = "Gr00tN1d7"                       # 模型类型, 目前仅支持 Gr00tN1d7
    model_dtype: str = "bfloat16"                       # 使用 bfloat16 以兼容 Flash Attention

    #  Backbone configuration
    model_name: str = "nvidia/Cosmos-Reason2-2B"        # backbone 模型名称
    backbone_model_type: str = "qwen"                   # 模型类型
    model_revision: str | None = None                   # HF 模型仓库版本，可指定分支、标签或提交 ID，默认 main
    tune_top_llm_layers: int = 0                        # LLM 顶层微调层数, 0 表示冻结所有层
    backbone_embedding_dim: int = 2048                  # Backbone 输出特征维度，供 Action Head 的交叉注意力使用
    tune_llm: bool = False                              # 是否微调 LLM 部分, False 表示冻结 LLM
    tune_visual: bool = False                           # 是否微调视觉部分, False 表示冻结视觉部分
    select_layer: int = 12                              # 选择使用的 backbone 层数, 12 表示使用最后一层输出
    reproject_vision: bool = False                      # 是否对视觉特征进行额外投影
    use_flash_attention: bool = True                    # 
    load_bf16: bool = False                             # Backbone 权重加载精度
    backbone_trainable_params_fp32: bool = True         # Backbone 可训练参数的存储精度

    ### Processing parameters
    image_crop_size: tuple[int, int] | None = (230, 230)
    image_target_size: tuple[int, int] | None = (256, 256)

    shortest_image_edge: int | None = None
    crop_fraction: float | None = None

    random_rotation_angle: int | None = None                    # 图像随机旋转角度, None 表示不进行旋转
    color_jitter_params: dict[str, float] | None = None         # 图像颜色抖动参数, None 表示不进行颜色抖动
    use_albumentations_transforms: bool = True                  # 使用 Albumentations 进行图像预处理和增强
    letter_box_transform: bool = False                          # 缩放前是否填充黑边，将图像补为正方形
    # Extra augmentation config (mask-based and others).
    extra_augmentation_config: dict | None = None
    formalize_language: bool = True
    apply_sincos_state_encoding: bool = (
        False  # Global flag to enable per-embodiment sin/cos encoding
    )
    use_percentiles: bool = True
    use_relative_action: bool = False

    # Action head configuration parameters
    max_state_dim: int = 132  # Default from state_shape
    max_action_dim: int = 132  # Default from action_shape
    action_horizon: int = 40
    # Keep released checkpoints backward-compatible. Enable this for newly trained
    # models to exclude padded action dimensions and horizon tokens end to end.
    # None means inherit from the checkpoint being fine-tuned (absent in older ones);
    # the action head resolves it to False, so a saved config states how the run behaved.
    strict_action_padding_mask: bool | None = None  # 是否在动作编码和 DiT 自注意力中严格屏蔽 Padding，None 继承 checkpoint
    hidden_size: int = 1024                         # 状态编码器和动作解码器的 MLP 隐藏维度，与 DiT 输出维度一致
    input_embedding_dim: int = 1536                 # State/Action 编码后的特征维度，等于 DiT 注意力头数 × 每头维度

    # State history: number of consecutive state timesteps fed to the state encoder
    state_history_length: int = 1                   # 输入的状态帧数（含当前帧），多帧沿特征维度拼接后送入 State Encoder

    # Global parameters
    add_pos_embed: bool = True                      # 为动作序列添加可学习的位置编码，区分不同预测时间步
    attn_dropout: float = 0.2                       # 注意力 Dropout 概率，当前版本未直接使用该参数
    use_vlln: bool = True                           # 对 Backbone 输出的视觉语言特征进行 LayerNorm 归一化
    # Keep left-padded VL tokens out of the action head. Checkpoints without the field
    # keep their legacy behavior, where vl_self_attention and the plain DiT attend to
    # the padding. None means inherit from the checkpoint being fine-tuned; the action
    # head resolves it to False, so a saved config always states how the run behaved.
    strict_vl_padding_mask: bool | None = None      # 是否在动作头中严格屏蔽视觉语言 Padding Token，None 继承 checkpoint
    max_seq_len: int = 1024                         # 动作序列最大长度，超过该长度的动作将被截断
    use_alternate_vl_dit: bool = True               # 交替关注视觉和语言特征的 DiT 架构
    attend_text_every_n_blocks: int = 2             # 每 N 个交叉注意力层中有 1 个关注非图像 Token

    diffusion_model_cfg: dict = field(
        default_factory=lambda: {
            "positional_embeddings": None,
            "num_layers": 16,
            "num_attention_heads": 32,
            "attention_head_dim": 48,
            "norm_type": "ada_norm",
            "dropout": 0.2,
            "final_dropout": True,
            "output_dim": 1024,
            "interleave_self_attention": True,
        }
    )

    # Flow matching parameters
    num_inference_timesteps: int = 4                    # 推理时从随机噪声生成动作轨迹的迭代次数
    noise_beta_alpha: float = 1.5                       # 训练时间采样 Beta 分布的 α 参数
    noise_beta_beta: float = 1.0                        # 训练时间采样 Beta 分布的 β 参数
    noise_s: float = 0.999                              # 缩放采样时间，使其小于 1
    num_timestep_buckets: int = 1000                    # 将连续时间离散化为 1000 个时间区间

    # Training parameters
    tune_projector: bool = True                         # 微调状态编码器、动作编码器、动作解码器及位置编码
    tune_diffusion_model: bool = True                   # 微调动作生成模型 DiT
    tune_vlln: bool = True                              # 微调视觉语言 LayerNorm 和 VL Self-Attention

    # State augmentation parameters
    state_dropout_prob: float = 0.8                     # 训练时随机丢弃状态信息的概率，降低对自身状态的依赖
    exclude_state: bool = False                         # 是否在训练时完全屏蔽状态信息，强制模型仅依赖视觉和语言信息
    use_mean_std: bool = False                          # 均值标准差归一化开关，当前实现未直接使用

    # Multi-embodiment parameters
    max_num_embodiments: int = 32                       # 最大支持的机器人数量，超过该数量的机器人将被忽略

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)

        # Ensures that all dataclass defaults (including those using default_factory)
        # are explicitly assigned to the instance, even if dataclasses initialization or subclassing
        # (PretrainedConfig) interferes with normal default injection.
        for f in self.__dataclass_fields__.values():
            if not hasattr(self, f.name):
                if f.default is not MISSING:
                    setattr(self, f.name, f.default)
                elif getattr(f, "default_factory", MISSING) is not MISSING:
                    setattr(self, f.name, f.default_factory())

    def to_filtered_dict(self, exclude_augment: bool = True) -> dict:
        """Return a dictionary representation of this config, optionally excluding augmentation keys."""
        if is_dataclass(self):
            cfg = asdict(self)
        else:
            cfg = dict(self.__dict__)

        if exclude_augment:
            exclude_keys = {
                "random_rotation_angle",
                "color_jitter_params",
                "use_albumentations_transforms",
                "formalize_language",
                "image_crop_size",
                "image_target_size",
                "shortest_image_edge",
                "crop_fraction",
            }
            cfg = {k: v for k, v in cfg.items() if k not in exclude_keys}

        return cfg

    def to_filtered_json(self, exclude_augment: bool = True, **kwargs) -> str:
        """Return a JSON string of this config, optionally excluding augmentation keys."""

        def default(o):
            if isinstance(o, (Path, torch.dtype, torch.device)):
                return str(o)
            if isinstance(o, Enum):
                return o.value
            return str(o)

        return json.dumps(
            self.to_filtered_dict(exclude_augment),
            indent=2,
            default=default,
            **kwargs,
        )


register_model_config("Gr00tN1d7", Gr00tN1d7Config)
