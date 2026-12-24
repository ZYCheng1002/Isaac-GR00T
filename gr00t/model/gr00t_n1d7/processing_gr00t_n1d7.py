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

"""
GR00T N1.7 的多模态预处理与动作解码。

数据集和 Gr00tPolicy 都用 Gr00tN1d7Processor.__call__ 处理单条 VLAStepData，
再由 Gr00tN1d7DataCollator 把多条样本组装成模型输入。
推理时，Gr00tPolicy 还会把模型预测和原始状态交给 decode_action，恢复各组动作。
"""

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any, Dict
import warnings

import albumentations as A
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms
from transformers import AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import cached_file

from gr00t.configs.data.embodiment_configs import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.utils import parse_modality_configs, to_json_serializable

from .image_augmentations import (
    apply_with_replay,
    build_image_transformations,
    build_image_transformations_albumentations,
)


try:
    from transformers import Qwen3VLProcessor
except ImportError:
    Qwen3VLProcessor = None

# 忽略 protobuf 的弃用警告。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.protobuf")

logger = logging.getLogger(__name__)

# 具身标签（embodiment_tag）用于查模态配置和统计量，整数 embodiment_id 则让
# 动作头选择对应的状态编码器、动作编码器和解码器参数。同组标签共享这套投影参数。
# 新机器人应使用空闲索引，同一机器人的数据源或子任务变体可加入已有分组。
# 下方据此生成反向索引 EMBODIMENT_TAG_TO_PROJECTOR_INDEX。
_PROJECTOR_INDEX_GROUPS: dict[int, set[str]] = {
    0: {"simpler_env_google"},
    1: {"simpler_env_widowx"},
    2: {"libero_sim"},
    # 微调预留的投影层，RoboCasa 仿真评测也复用这一组。
    10: {"new_embodiment", "robocasa_panda_omron", "robocasa_gr1_tabletop"},
    11: {"unitree_g1_sonic"},
    24: {"oxe_droid_relative_eef_relative_joint"},
    # 同一台 G1 在预训练和后训练阶段使用不同的标签。
    25: {
        "real_g1_relative_eef_relative_joints",
        "unitree_g1_full_body_with_waist_height_nav_cmd",
    },
    # 同一款 R1 Pro Sharpa 的四种数据来源。
    26: {
        "real_r1_pro_sharpa_relative_eef",
        "real_r1_pro_sharpa_relative_eef_human",
        "real_r1_pro_sharpa_relative_eef_maxinsights",
        "real_r1_pro_sharpa_relative_eef_mecka",
    },
    # XDOF 的基础任务和细分子任务。
    27: {
        "xdof_relative_eef_relative_joint",
        "xdof_relative_eef_relative_joint_subtask",
    },
}


def _build_tag_to_projector_index(groups: dict[int, set[str]]) -> dict[str, int]:
    """将 {索引: 标签集合} 展开为 {标签: 索引}，检查跨组重名以防索引被静默覆盖。"""
    mapping: dict[str, int] = {}
    for index, tags in groups.items():
        for tag in tags:
            if tag in mapping:
                raise ValueError(
                    f"Embodiment tag {tag!r} is assigned to multiple projector "
                    f"indices ({mapping[tag]} and {index}) in "
                    "_PROJECTOR_INDEX_GROUPS; each tag must map to exactly one index."
                )
            mapping[tag] = index
    return mapping


EMBODIMENT_TAG_TO_PROJECTOR_INDEX: dict[str, int] = _build_tag_to_projector_index(
    _PROJECTOR_INDEX_GROUPS
)


def build_processor(model_name: str, transformers_loading_kwargs: dict) -> Qwen3VLProcessor:
    """加载视觉语言模型（VLM）的图文处理器，负责对话模板、分词和图像编码前的处理。"""
    if Qwen3VLProcessor is None:
        raise ImportError(
            "Qwen3VLProcessor is not available. "
            "Please upgrade transformers: pip install transformers>=4.52.0"
        )
    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)


def validate_action_horizons(modality_configs, max_action_horizon: int) -> None:
    """在初始化时检查各具身的动作步数，避免到第一次前向计算才发现超出模型容量。

    max_action_horizon 来自模型的 action_horizon。动作步数取采样索引的个数，
    例如 delta_indices=[0, 2, 4] 只采样 3 步。
    """
    offenders: dict[str, int] = {}
    for tag, config in modality_configs.items():
        action = config.get("action") if isinstance(config, dict) else None
        delta_indices = getattr(action, "delta_indices", None)
        if delta_indices is None:
            continue
        horizon = len(delta_indices)
        if horizon > max_action_horizon:
            offenders[tag] = horizon
    if offenders:
        required = max(offenders.values())
        details = ", ".join(f"{tag}={horizon}" for tag, horizon in sorted(offenders.items()))
        raise ValueError(
            f"Embodiment action horizon exceeds max_action_horizon ({max_action_horizon}): "
            f"{details}. Increase model config action_horizon to >= {required} (or reduce the "
            "embodiment action delta_indices)."
        )


# 数据组装器，将多个经过预处理的样本组装成一个 Batch，供模型训练和推理使用。
class Gr00tN1d7DataCollator:
    def __init__(
        self,
        model_name: str,
        model_type: str = "qwen",
        transformers_loading_kwargs: dict = {},
    ):
        # 与单样本阶段使用相同的 VLM 配置，确保图像占位符和分词器匹配。
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # 文本序列左侧补齐，兼容 Flash Attention。
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type
        self.model_name = model_name

    def __call__(self, features: list[Dict[str, Any]]) -> BatchFeature:
        """
        将 B 条样本组装为 {"inputs": batch}，供模型的 forward 或 get_action 使用。
        """
        batch = {}
        keys = list(set().union(*(elem.keys() for elem in features)))

        for key in keys:
            values = [elem[key] for elem in features if key in elem]
            if key == "vlm_content":
                # 每条样本有一段文本和多张图。按样本顺序展开所有图片，使它们与
                # 文本中的图像占位符逐一对应，再由 Qwen 按批分词并补齐序列。
                text_list = []
                image_inputs = []
                for v in values:
                    curr_text_list = [v["text"]]

                    text_list += curr_text_list
                    curr_image_inputs = v["images"]
                    image_inputs += curr_image_inputs

                vlm_inputs = self.processor(
                    text=text_list,
                    images=image_inputs,
                    return_tensors="pt",
                    padding=True,
                )
                for k, v in vlm_inputs.items():
                    batch[k] = v
            elif key in (
                "pixel_values",
                "image_grid_thw",
                "attention_mask",
                "input_ids",
            ):
                # 这些字段由上面的图文处理器统一生成，单条样本应传 vlm_content。
                raise Exception("Not implemented")
            else:
                # 给数值字段增加批次维，例如 state 从 (T_state, D) 变为 (B, T_state, D)。
                batch[key] = torch.from_numpy(np.stack(values))
        return BatchFeature(data={"inputs": batch})

    def __str__(self):
        return f"Gr00tN1d7DataCollator(model_name={self.model_name}, model_type={self.model_type})"


class Gr00tN1d7Processor(BaseProcessor):
    """按具身配置处理图像、指令、状态和动作，并将预测动作还原到原始单位。"""

    data_collator_class = Gr00tN1d7DataCollator

    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: (dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None) = None,
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        image_crop_size: list[int] = None,
        image_target_size: list[int] = None,
        shortest_image_edge: int = 256,
        crop_fraction: float = 0.95,
        random_rotation_angle: int | None = None,
        color_jitter_params: dict[str, float] | None = None,
        formalize_language: bool = True,
        model_name: str = "nvidia/Cosmos-Reason2-2B",
        model_type: str = "qwen",
        max_state_dim: int = 29,
        max_action_dim: int = 29,
        max_action_horizon: int = 50,
        strict_action_padding_mask: bool | None = False,
        apply_sincos_state_encoding: bool = False,
        use_albumentations: bool = False,
        extra_augmentation_config: dict | None = None,
        use_relative_action: bool = False,
        embodiment_id_mapping: dict[str, int] | None = None,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
        # 状态增强
        exclude_state: bool = False,
        state_dropout_prob: float = 0.0,
        # 归一化和图像缩放
        use_mean_std: bool = False,
        letter_box_transform: bool = False,
    ):
        self.modality_configs = parse_modality_configs(modality_configs)

        # StateActionProcessor 负责各字段的数值变换，本类负责按配置顺序拼接、补齐和拆分。
        self.state_action_processor = StateActionProcessor(
            modality_configs=modality_configs,
            statistics=statistics,
            use_percentiles=use_percentiles,
            clip_outliers=clip_outliers,
            apply_sincos_state_encoding=apply_sincos_state_encoding,
            use_relative_action=use_relative_action,
        )

        # 保存预处理配置。具体哪些字段用均值和标准差归一化由 mean_std_embedding_keys 指定。
        self.use_percentiles = use_percentiles
        self.use_mean_std = use_mean_std
        self.clip_outliers = clip_outliers
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action
        self.extra_augmentation_config = extra_augmentation_config

        # 状态增强
        self.exclude_state = exclude_state
        self.state_dropout_prob = state_dropout_prob

        self.letter_box_transform = letter_box_transform

        # 图文处理配置
        self.formalize_language = formalize_language
        self.model_name = model_name
        self.model_type = model_type

        # 不同机器人共用同一模型。前两项限制每步的特征宽度，第三项限制动作序列的步数。
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.max_action_horizon = max_action_horizon
        self.strict_action_padding_mask = bool(strict_action_padding_mask)
        validate_action_horizons(self.modality_configs, self.max_action_horizon)

        # 图像预处理与图文模板
        self.image_crop_size = image_crop_size
        self.image_target_size = image_target_size
        self.random_rotation_angle = random_rotation_angle
        self.color_jitter_params = color_jitter_params
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # 与 collator 保持相同的文本补齐方向。
        self.processor.tokenizer.padding_side = "left"
        self.embodiment_id_mapping = embodiment_id_mapping or EMBODIMENT_TAG_TO_PROJECTOR_INDEX
        # 优先保留自定义映射，再补上缺失的预训练标签。
        for k, v in EMBODIMENT_TAG_TO_PROJECTOR_INDEX.items():
            if k not in self.embodiment_id_mapping:
                self.embodiment_id_mapping[k] = v
        self.shortest_image_edge = shortest_image_edge
        self.crop_fraction = crop_fraction

        # 这里缓存 set_statistics 收到的统计量。实际归一化和存盘使用子处理器中的统计量。
        self.statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}

        # 两种图像处理后端都分别构建训练和评估变换。
        self.use_albumentations = use_albumentations
        if use_albumentations:
            self.train_image_transform, self.eval_image_transform = (
                build_image_transformations_albumentations(
                    image_target_size,
                    image_crop_size,
                    random_rotation_angle,
                    color_jitter_params,
                    shortest_image_edge,
                    crop_fraction,
                    extra_augmentation_config=self.extra_augmentation_config,
                    letter_box_transform=self.letter_box_transform,
                )
            )
        else:
            self.train_image_transform, self.eval_image_transform = build_image_transformations(
                image_target_size,
                image_crop_size,
                random_rotation_angle,
                color_jitter_params,
                letter_box_transform=self.letter_box_transform,
            )
        self._collator = self.data_collator_class(
            model_name=model_name,
            model_type=model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )
        self.train()

    @property
    def collator(self):
        return self._collator

    def train(self):
        super().train()
        self.state_action_processor.train()

    def eval(self):
        super().eval()
        self.state_action_processor.eval()

    def set_statistics(
        self,
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]],
        override: bool = False,
    ) -> None:
        """
        按具身更新归一化统计量。已有标签默认保留原统计量，override=True 时替换。"""
        for key in statistics:
            if key not in self.statistics or override:
                if override:
                    logger.info("Overriding statistics for embodiment %r", key)
                self.statistics[key] = deepcopy(statistics[key])
            else:
                # 混合数据集若沿用预训练统计量，会丢弃新合并的统计量，需提示分布不匹配的风险。
                logger.warning(
                    "Statistics for embodiment %r already present; new stats "
                    "DISCARDED (override=False). If the new data differs from "
                    "the existing distribution this will cause silent "
                    "normalization mismatch — pass override=True (or "
                    "override_pretraining_statistics=True at the dataset level) "
                    "to use the merged stats instead.",
                    key,
                )

        self.state_action_processor.set_statistics(statistics, override=override)

        # 每个具身的实际动作宽度等于各动作组的维数之和，一个组可以占多列。
        self.action_dim = {}
        for embodiment_tag in self.state_action_processor.statistics:
            self.action_dim[embodiment_tag] = self.state_action_processor.get_action_dim(
                embodiment_tag
            )

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ):
        """
        将模型预测 (..., max_action_horizon, max_action_dim) 还原为分组动作。

        Gr00tPolicy 传入的 state 和返回的动作字典都直接使用组名，如 "gripper"。
        解码相对动作时，state 需要保留归一化前的观测值。
        """
        # 与 __call__ 的拼接顺序一致。按配置截取有效时间步，再按各组宽度切列，
        # 因而会跳过末尾的填充行和填充列。省略号保留可能存在的批次维。
        out_dict = {}
        start_idx = 0
        joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)
        for key in joint_groups:
            joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                key
            ]["dim"].item()
            out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
            start_idx += joint_dim

        # 先反归一化，再用对应的原始状态将相对动作还原为绝对动作。
        return self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=state
        )

    def unapply(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
        prev_action: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        为使用带前缀字段名的接口解码动作，数值处理与 decode_action 一致。

        state 接收 "state.<组名>" 对应的原始观测，返回值使用 "action.<组名>"。
        prev_action 仅用于兼容已有接口。
        """
        out_dict = {}
        start_idx = 0
        joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)
        for key in joint_groups:
            joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                key
            ]["dim"].item()
            out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
            start_idx += joint_dim

        # StateActionProcessor 按组名查找参考状态，先去掉前缀。
        stripped_state = None
        if state is not None:
            stripped_state = {k.replace("state.", ""): v for k, v in state.items()}

        result = self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=stripped_state
        )
        return {f"action.{key}": value for key, value in result.items()}

    def validate_strict_action_padding_mask(self, model_config) -> None:
        """
        检查模型与处理器是否同时启用严格的动作填充掩码。

        若只有处理器启用，模型会忽略推理时传入的掩码，填充位置也会参与去噪。
        """
        if model_config.strict_action_padding_mask != self.strict_action_padding_mask:
            raise RuntimeError(
                "Model and processor disagree on strict_action_padding_mask: "
                f"model={model_config.strict_action_padding_mask}, "
                f"processor={self.strict_action_padding_mask}"
            )

    def _build_action_mask(self, embodiment_tag: EmbodimentTag) -> torch.Tensor:
        """
        推理时没有动作标签，按配置构造 (max_action_horizon, max_action_dim) 掩码。

        有效步数取 len(delta_indices)，有效宽度取各动作组的总维数。
        有动作标签时，__call__ 按样本实际形状构造掩码，以免短序列的填充行被当作监督目标。
        """
        action_config = self.modality_configs[embodiment_tag.value]["action"]
        action_horizon = len(action_config.delta_indices)
        action_dim = self.state_action_processor.get_action_dim(embodiment_tag.value)
        assert action_horizon <= self.max_action_horizon, (
            f"Action horizon {action_horizon} (from delta_indices) exceeds"
            f" max_action_horizon {self.max_action_horizon}. Increase model config"
            f" action_horizon to >= {action_horizon}."
        )
        assert action_dim <= self.max_action_dim, (
            f"Action dimension {action_dim} exceeds max_action_dim {self.max_action_dim}."
        )
        action_mask = torch.zeros(
            (self.max_action_horizon, self.max_action_dim), dtype=torch.float32
        )
        action_mask[:action_horizon, :action_dim] = 1.0
        return action_mask

    def process_observation(self, observation: dict[str, Any], embodiment_tag: EmbodimentTag):
        """直接处理同一具身的一批观测，适用于使用扁平键名的推理接口。

        输入包含 "video.<视角>"、"state.<组名>" 和配置中的语言字段。每个视角的
        图像形状为 (B, T, H, W, C)。这里直接完成图文编码，返回的 BatchFeature
        包含图文张量、state、embodiment_id 及严格模式下的 action_mask，无外层 "inputs"。
        """
        modality_config = self.modality_configs[embodiment_tag.value]
        transformed_observation = {}

        # 取出各组状态，在最后一维拼接并补齐，保留前面的批次维和可能的时间维。
        state_keys = modality_config["state"].modality_keys
        state_data = {key: observation[f"state.{key}"] for key in state_keys}
        exclude_state = self.exclude_state or getattr(
            modality_config["state"], "exclude_state", False
        )
        if exclude_state:
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            norm_state_dict = self.state_action_processor.apply_state(
                state=state_data, embodiment_tag=embodiment_tag.value
            )
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )

        assert normalized_states.shape[1] <= self.max_state_dim, (
            f"State dimension {normalized_states.shape[1]} exceeds max_state_dim {self.max_state_dim}"
        )
        padding_shape = (
            *normalized_states.shape[:-1],
            self.max_state_dim - normalized_states.shape[-1],
        )
        normalized_states = torch.cat([normalized_states, torch.zeros(padding_shape)], dim=-1)
        transformed_observation["state"] = normalized_states

        # 在时间维之后插入视角维 V，展开后图片顺序与 _get_vlm_inputs 一致。
        image_keys = modality_config["video"].modality_keys
        images_dict = {view: torch.from_numpy(observation[f"video.{view}"]) for view in image_keys}
        images = torch.stack(
            [images_dict[view] for view in image_keys], dim=2
        )  # (B, T, V, H, W, C)
        assert images.ndim == 6
        B, T, V, img_H, img_W, img_C = images.shape

        if self.use_albumentations:
            images_flat = images.reshape(B * T * V, img_H, img_W, img_C)
            pil_images = [Image.fromarray(img.numpy()) for img in images_flat]
            transformed_pil, _ = apply_with_replay(self.eval_image_transform, pil_images)
            transformed_stacked = torch.stack(transformed_pil)  # (B*T*V, C, H_new, W_new)
            _, img_C_new, img_H_new, img_W_new = transformed_stacked.shape
            transformed_images = transformed_stacked.reshape(
                B, T * V, img_C_new, img_H_new, img_W_new
            ).numpy()
        else:
            # torchvision 要求通道在高宽之前，(B, T, V, H, W, C) → (B, T*V, C, H, W)。
            images_perm = images.permute(0, 1, 2, 5, 3, 4).reshape(B, T * V, img_C, img_H, img_W)
            transformed_images = self.eval_image_transform(images_perm).numpy()

        language_key = modality_config["language"].modality_keys[0]
        language = [
            re.sub(r"[^\w\s]", "", lang.lower()) if self.formalize_language else lang
            for lang in observation[language_key]
        ]

        texts, all_images = [], []
        for i in range(B):
            vlm_inputs = self._apply_vlm_processing(transformed_images[i], language[i])
            vc = vlm_inputs["vlm_content"]
            texts.append(vc["text"])
            all_images.extend(vc["images"])
        tokenized = self.processor(text=texts, images=all_images, return_tensors="pt", padding=True)
        for k, v in tokenized.items():
            transformed_observation[k] = v

        embodiment_id = (
            torch.ones(B, dtype=torch.int32) * self.embodiment_id_mapping[embodiment_tag.value]
        )
        transformed_observation["embodiment_id"] = embodiment_id

        if self.strict_action_padding_mask:
            transformed_observation["action_mask"] = self._build_action_mask(embodiment_tag).repeat(
                B, 1, 1
            )

        return BatchFeature(transformed_observation)

    def _apply_vlm_processing(self, images: np.ndarray, language: str) -> BatchFeature:
        """把一条样本的多帧多视角图像 (T*V, C, H, W) 和任务指令组织为一条用户消息。

        vlm_content 同时保留含图像占位符的模板文本和按相同顺序排列的图像。
        """
        frames = [torch.as_tensor(v) for v in images]

        # 每张图占一个位置，任务指令放在所有图片之后。
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in frames],
                    {"type": "text", "text": language},
                ],
            }
        ]

        # 这里只套用对话模板，等整批文本长度已知后再统一分词、补齐。
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )

        return {
            "vlm_content": {
                "text": text,
                "images": frames,
                "conversation": conversation,
            }
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
    ):
        """
        处理一条样本，返回尚未添加批次维的模型输入。

        messages[0]["content"] 是 VLAStepData。一个采样时刻可以包含多帧观测和
        一段未来动作，状态、图像、动作各自的采样时刻由对应模态的 delta_indices 决定。

        输出包含 state、vlm_content、embodiment_id。训练时还包含 action 和
        action_mask。推理时可传入空的 actions，此时只有严格模式会生成 action_mask。
        """
        assert len(messages) == 1
        content = messages[0]["content"]
        embodiment_tag = content.embodiment
        action_data = content.actions
        state_data = content.states

        # 1. 按组处理状态和动作。开启 use_relative_action 后，标为 RELATIVE 的动作组
        #    以对应原始状态的最后一帧为整段动作的共同参考，转成相对动作后再归一化。
        norm_state_dict, normalized_actions = self.state_action_processor.apply(
            state=state_data,
            action=action_data,
            embodiment_tag=embodiment_tag.value,
        )

        # 2. 把各组动作拼成二维矩阵。行表示时间步，列表示该步的动作分量。
        if normalized_actions:
            # modality_keys 决定列顺序，decode_action 依赖同一顺序拆回各组。
            action_keys = self.modality_configs[embodiment_tag.value]["action"].modality_keys
            normalized_actions = torch.cat(
                [torch.from_numpy(normalized_actions[key]) for key in action_keys],
                dim=-1,
            )  # (t, d)
            action_dim = normalized_actions.shape[1]
            # 先在右侧补列，让不同机器人的每步动作宽度一致。
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        normalized_actions.shape[0],
                        self.max_action_dim - normalized_actions.shape[1],
                    ),
                ],
                dim=-1,
            )  # (t, max_action_dim)
            # 再在末尾补行，让不同长度的动作序列可以堆叠成批。
            action_horizon = normalized_actions.shape[0]
            assert action_horizon <= self.max_action_horizon, (
                f"Action sequence length {action_horizon} exceeds max_action_horizon"
                f" {self.max_action_horizon}. Increase model config action_horizon to"
                f" >= {action_horizon}."
            )
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        self.max_action_horizon - normalized_actions.shape[0],
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )  # (max_action_horizon, max_action_dim)
            # 只有 [:action_horizon, :action_dim] 为 1。真实动作也可能为 0，不能按数值判断。
            # 训练损失始终使用此掩码，严格模式还会在加噪和去噪时屏蔽填充位置。
            action_mask = torch.ones_like(normalized_actions)
            action_mask[action_horizon:] = 0
            action_mask[:, action_dim:] = 0
        else:
            assert not self.training, "Action is required in training mode"
            normalized_actions = None
            # 推理没有目标动作可供测量，严格模式根据该具身的配置推算有效区域。
            action_mask = (
                self._build_action_mask(embodiment_tag) if self.strict_action_padding_mask else None
            )

        # 3. 拼接状态。启用 exclude_state 时将状态置零，随机丢弃只在训练时按样本生效。
        #    此时相对动作已经算好，置零不会改变动作的参考帧。
        state_keys = self.modality_configs[embodiment_tag.value]["state"].modality_keys
        exclude_state = self.exclude_state or getattr(
            self.modality_configs[embodiment_tag.value]["state"], "exclude_state", False
        )
        if exclude_state or (
            self.state_dropout_prob > 0
            and random.random() < self.state_dropout_prob
            and self.training
        ):
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )
        # 状态只补特征维，保留观测历史长度，得到 (T_state, max_state_dim)。
        normalized_states = torch.cat(
            [
                normalized_states,
                torch.zeros(
                    normalized_states.shape[0],
                    self.max_state_dim - normalized_states.shape[1],
                ),
            ],
            dim=-1,
        )

        # 4. 选择训练或评估图像变换，整理任务指令，生成供 collator 使用的图文内容。
        if self.training:
            image_transform = self.train_image_transform
        else:
            image_transform = self.eval_image_transform
        image_keys = self.modality_configs[embodiment_tag.value]["video"].modality_keys

        if self.formalize_language:
            language = content.text.lower()
            language = re.sub(r"[^\w\s]", "", language)
        else:
            language = content.text

        vlm_inputs = self._get_vlm_inputs(
            image_keys=image_keys,
            images=content.images,
            masks=content.masks,
            image_transform=image_transform,
            language=language,
        )

        # 5. 汇合数值和图文两部分。embodiment_id 用于选择动作头中的投影参数。
        transformed_inputs = {
            "state": normalized_states.to(torch.get_default_dtype()),
        }
        if normalized_actions is not None:
            transformed_inputs["action"] = normalized_actions.to(torch.get_default_dtype())
        transformed_inputs.update(vlm_inputs)
        if action_mask is not None:
            transformed_inputs["action_mask"] = action_mask
        transformed_inputs["embodiment_id"] = self.embodiment_id_mapping[embodiment_tag.value]
        return transformed_inputs

    def _get_vlm_inputs(
        self,
        image_keys: list[str],
        images: list[Image.Image],
        masks: dict[str, list[np.ndarray]] | None,
        image_transform: transforms.Compose | A.Compose,
        language: str,
    ):
        """按配置的视角顺序处理 images[视角] 中的帧序列，再将各视角按时间交错排列。"""
        temporal_stacked_images = {}

        if self.use_albumentations:
            # ReplayCompose 可让不同时间和视角的图像复用同一组随机变换参数。
            # 依赖图像掩码的增强仍逐帧执行，这里的 masks 与动作填充掩码无关。
            replay = None
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                if masks is not None:
                    assert view in masks, f"{view} not in masks"
                view_masks = masks.get(view) if masks else None
                view_images = images[view]

                transformed_images, replay = apply_with_replay(
                    image_transform, view_images, view_masks, replay
                )
                temporal_stacked_images[view] = torch.stack(transformed_images)  # (T, C, H, W)
        else:
            if masks is not None:
                raise ValueError(
                    "Mask transforms require albumentations. Set use_albumentations_transforms=True."
                )
            # torchvision 分支对各帧单独应用变换。
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                temporal_stacked_images[view] = torch.stack(
                    [image_transform(img) for img in images[view]]
                )  # (T, C, H, W)

        for k, v in temporal_stacked_images.items():
            assert isinstance(k, str), f"{k} is not a string"
            assert isinstance(v, torch.Tensor), f"{v} is not a torch tensor"
            assert v.ndim == 4, f"{v} is not a 4D tensor"
            assert v.dtype == torch.uint8, f"{v} is not a uint8 tensor"
            assert v.shape[1] == 3, f"{v} is not a 3 channel tensor"

        # V 个 (T, C, H, W) 沿 dim=1 堆成 (T, V, C, H, W)，再合并时间和视角。
        # 例如两个视角、两帧时，顺序为 t0/前视、t0/腕部、t1/前视、t1/腕部。
        stacked_images = torch.stack(
            [temporal_stacked_images[view] for view in image_keys], dim=1
        ).flatten(0, 1)  # (T*V, C, H, W)

        vlm_inputs = self._apply_vlm_processing(stacked_images, language)
        return vlm_inputs

    def save_pretrained(self, save_directory: str | Path) -> list[Path]:
        """分别保存预处理配置、归一化统计量和投影层索引映射，供加载模型时恢复。"""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        main_config_file = save_directory / "processor_config.json"
        statistics_file = save_directory / "statistics.json"
        embodiment_id_file = save_directory / "embodiment_id.json"

        config = {
            "processor_class": self.__class__.__name__,
            "processor_kwargs": {
                "modality_configs": to_json_serializable(self.modality_configs),
                # 图像处理
                "image_crop_size": self.image_crop_size,
                "image_target_size": self.image_target_size,
                "use_albumentations": self.use_albumentations,
                "random_rotation_angle": self.random_rotation_angle,
                "color_jitter_params": self.color_jitter_params,
                "shortest_image_edge": self.shortest_image_edge,
                "crop_fraction": self.crop_fraction,
                "letter_box_transform": self.letter_box_transform,
                # 视觉语言模型
                "model_name": self.model_name,
                "model_type": self.model_type,
                "formalize_language": self.formalize_language,
                # 状态与动作的补齐尺寸和掩码策略
                "max_state_dim": self.max_state_dim,
                "max_action_dim": self.max_action_dim,
                "max_action_horizon": self.max_action_horizon,
                "strict_action_padding_mask": self.strict_action_padding_mask,
                # 状态编码、动作表示与归一化
                "use_percentiles": self.use_percentiles,
                "use_mean_std": self.use_mean_std,
                "clip_outliers": self.clip_outliers,
                "apply_sincos_state_encoding": self.apply_sincos_state_encoding,
                "use_relative_action": self.use_relative_action,
                # 状态增强
                "exclude_state": self.exclude_state,
                "state_dropout_prob": self.state_dropout_prob,
            },
        }
        with open(main_config_file, "w") as f:
            json.dump(config, f, indent=2)
        # 保存实际参与归一化的统计量，推理解码时需要用它们还原动作。
        with open(statistics_file, "w") as f:
            json.dump(
                to_json_serializable(self.state_action_processor.statistics),
                f,
                indent=2,
            )
        # 保留训练时使用的具身标签到投影层索引的映射。
        with open(embodiment_id_file, "w") as f:
            json.dump(self.embodiment_id_mapping, f, indent=2)
        return [main_config_file, statistics_file, embodiment_id_file]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs):
        """从本地目录或 Hugging Face Hub 恢复处理器，并按需覆盖指定配置。"""
        transformers_loading_kwargs = kwargs.pop(
            "transformers_loading_kwargs", {"trust_remote_code": True}
        )
        hub_keys = (
            "_commit_hash",
            "cache_dir",
            "force_download",
            "local_files_only",
            "proxies",
            "revision",
            "subfolder",
            "token",
        )
        hub_kwargs = {key: kwargs.pop(key) for key in hub_keys if key in kwargs}
        use_auth_token = kwargs.pop("use_auth_token", None)
        if "token" not in hub_kwargs and use_auth_token is not None:
            hub_kwargs["token"] = use_auth_token
        pretrained_model_name_or_path = Path(pretrained_model_name_or_path)
        config_file = pretrained_model_name_or_path / "processor_config.json"
        statistics_file = pretrained_model_name_or_path / "statistics.json"
        embodiment_id_file = pretrained_model_name_or_path / "embodiment_id.json"
        is_local = os.path.isdir(pretrained_model_name_or_path)
        if not is_local:
            config_file = Path(
                cached_file(pretrained_model_name_or_path, "processor_config.json", **hub_kwargs)
            )
            statistics_file = Path(
                cached_file(pretrained_model_name_or_path, "statistics.json", **hub_kwargs)
            )
            embodiment_id_file = Path(
                cached_file(pretrained_model_name_or_path, "embodiment_id.json", **hub_kwargs)
            )

        with open(config_file, "r") as f:
            config = json.load(f)
        with open(statistics_file, "r") as f:
            statistics = json.load(f)
        if embodiment_id_file.exists():
            with open(embodiment_id_file, "r") as f:
                embodiment_id_mapping = json.load(f)
        else:
            embodiment_id_mapping = None
        processor_kwargs = config["processor_kwargs"]
        processor_kwargs["statistics"] = statistics
        processor_kwargs["embodiment_id_mapping"] = embodiment_id_mapping

        # 为旧检查点补上当时的默认值，避免将来修改构造函数默认值影响旧模型。
        processor_kwargs.setdefault("model_name", "nvidia/Cosmos-Reason2-2B")
        processor_kwargs.setdefault("model_type", "qwen")
        processor_kwargs.setdefault("clip_outliers", True)
        processor_kwargs.setdefault("strict_action_padding_mask", False)

        # 模态配置按具身合并，其余参数只接受 override_keys 中的非 None 值。
        if kwargs:
            modality_configs = kwargs.pop("modality_configs", {})
            for embodiment_tag, modality_config in modality_configs.items():
                processor_kwargs["modality_configs"][embodiment_tag] = modality_config
            override_keys = [
                "random_rotation_angle",
                "color_jitter_params",
                "use_relative_action",
                "exclude_state",
                "state_dropout_prob",
                "use_mean_std",
                "model_name",
                "model_type",
                "max_action_horizon",
                "max_state_dim",
                "max_action_dim",
                "strict_action_padding_mask",
            ]
            for key in override_keys:
                if key in kwargs:
                    override = kwargs.pop(key)
                    if override is not None:
                        processor_kwargs[key] = override
        return cls(**processor_kwargs, transformers_loading_kwargs=transformers_loading_kwargs)


AutoProcessor.register("Gr00tN1d7", Gr00tN1d7Processor)
