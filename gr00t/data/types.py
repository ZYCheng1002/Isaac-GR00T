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
VLA 数据类型与数据结构定义。

1. 定义消息类型、动作表示方式、动作类型及数据格式。
2. 定义单个训练样本的数据结构 VLAStepData。
3. 定义动作配置 ActionConfig 和模态采样配置 ModalityConfig。
4. 为数据加载、数据预处理及模型推理提供统一的数据结构。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from gr00t.data.embodiment_tags import EmbodimentTag


class MessageType(Enum):
    # 消息类型枚举，定义了数据流中的不同消息类型
    START_OF_EPISODE = "start_of_episode"  # 轨迹开始
    END_OF_EPISODE = "end_of_episode"      # 轨迹结束
    EPISODE_STEP = "episode_step"          # 一个时间步的样本
    IMAGE = "image"                        # 图像消息
    TEXT = "text"                          # 文本消息


class ActionRepresentation(Enum):
    # 动作表示方式枚举，定义了动作的不同表示形式
    RELATIVE = "relative"       # 相对表示，动作是相对于当前状态的变化
    DELTA = "delta"             # 增量表示，动作是状态的增量变化
    ABSOLUTE = "absolute"       # 绝对表示，动作是状态的绝对值


class ActionType(Enum):
    # 动作类型枚举，定义了动作的不同类型
    EEF = "eef"          # 末端执行器位姿
    NON_EEF = "non_eef"  # 关节角度、夹爪等


class ActionFormat(Enum):
    # 动作格式枚举，定义了动作的不同格式
    DEFAULT = "default"         # 默认动作格式
    XYZ_ROT6D = "xyz+rot6d"     # 6D旋转表示，动作包含位置和6D旋转向量
    XYZ_ROTVEC = "xyz+rotvec"   # 旋转向量表示，动作包含位置和旋转向量


@dataclass
class VLAStepData:
    """
    单个训练样本的数据结构

    This is the core data structure returned by datasets, containing raw observation
    and action data that will be processed by the SequenceVLAProcessor.
    """

    # Core data
    images: dict[str, list[np.ndarray]]                 # 多视角图像 view_name -> list[np.ndarray]
    states: dict[
        str, np.ndarray
    ]                                                   # 机器人状态 state_name -> np.ndarray (dim,) 
    actions: dict[str, np.ndarray]                      # 未来动作序列 action_name -> np.ndarray (horizon, dim) 
    masks: dict[str, list[np.ndarray]] | None = None    # 图像掩码 view_name -> list[np.ndarray] (H, W)
    text: str | None = None                             # 任务指令 Optional task description or instruction
    embodiment: EmbodimentTag = (
        EmbodimentTag.NEW_EMBODIMENT
    )                                                   # 具身类型标识
    is_demonstration: bool = False                      # 示范样本标记 If True, no loss should be computed for this step.

    # 额外元数据
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionConfig:
    rep: ActionRepresentation       # 动作表示方式
    type: ActionType                # 动作物理类型
    format: ActionFormat            # 动作数据格式
    state_key: str | None = None    # 相对动作对应的参考状态


@dataclass
class ModalityConfig:
    """
    模态配置
    """

    delta_indices: list[int]                            # 相对于当前时刻的采样索引
    modality_keys: list[str]                            # 需要读取的数据字段
    sin_cos_embedding_keys: list[str] | None = None     # 使用正余弦编码的状态字段
    mean_std_embedding_keys: list[str] | None = None    # 使用均值和标准差进行归一化的字段
    # 默认使用 Min-Max 归一化，映射至 [-1, 1]
    # use_percentiles=True  时使用 q01/q99 作为上下界
    # use_percentiles=False 时使用 min/max 作为上下界
    action_configs: list[ActionConfig] | None = None    # 每个动作字段对应的动作配置

    def __post_init__(self):
        """Validate fields and set default values."""
        if self.delta_indices is None or not isinstance(self.delta_indices, list):
            raise ValueError(f"delta_indices must be a non-None list, got {self.delta_indices!r}")
        if (
            self.modality_keys is None
            or not isinstance(self.modality_keys, list)
            or len(self.modality_keys) == 0
        ):
            raise ValueError(f"modality_keys must be a non-empty list, got {self.modality_keys!r}")
        if self.action_configs is not None:
            assert len(self.action_configs) == len(self.modality_keys), (
                f"Number of action configs ({len(self.action_configs)}) must match number of modality keys ({len(self.modality_keys)})"
            )
            parsed_action_configs = []
            for action_config in self.action_configs:
                if isinstance(action_config, dict):
                    action_config = ActionConfig(
                        rep=ActionRepresentation[action_config["rep"]],
                        type=ActionType[action_config["type"]],
                        format=ActionFormat[action_config["format"]],
                        state_key=action_config.get("state_key", None),
                    )
                parsed_action_configs.append(action_config)
            self.action_configs = parsed_action_configs
