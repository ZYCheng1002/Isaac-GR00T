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

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from transformers import ProcessorMixin

from gr00t.data.types import EmbodimentTag, ModalityConfig


class BaseProcessor(ProcessorMixin):
    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """
        数据预处理器基类
        Args:
            messages (list[dict[str, Any]]): 输入消息列表，每条消息包含类型和内容
        Returns:
            dict[str, Any]: 处理后的模型输入字典，包含各模态数据和掩码

        Example:
        >>> processor = BaseProcessor()
        >>> messages = [
        >>>    {"type": MessageType.START_OF_EPISODE.value, "content": ""},
        >>>    {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
        >>>    {"type": MessageType.TEXT.value, "role" : "user", "content": "Please give me the apple"},
        >>>    {"type": MessageType.TEXT.value, "role" : "assistant", "content": "I need to move my left hand to get the apple"},
        >>>    {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
        >>>    {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
        >>>    {"type": MessageType.END_OF_EPISODE.value, "content": ""},
        >>> ]
        >>> model_input = processor(messages)
        >>> print(model_input)
        """
        raise NotImplementedError("Subclasses must implement __call__")

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """将模型预测结果还原为实际动作"""
        raise NotImplementedError("Subclasses must implement decode_action")

    @property
    def collator(self):
        """获取数据组装器"""
        raise NotImplementedError("Subclasses must implement collator")

    @abstractmethod
    def set_statistics(self, statistics: dict[str, Any], override: bool = False) -> None:
        """设置状态和动作的归一化统计量"""
        pass

    def train(self):
        """切换到训练模式"""
        self.training = True

    def eval(self):
        """切换到推理模式"""
        self.training = False

    def get_modality_configs(self) -> dict[str, dict[str, ModalityConfig]]:
        """
        获取各个工位的模态配置
        Returns:
            dict[str, dict[str, ModalityConfig]]: 工位标识到模态配置的映射字典
        """
        return getattr(self, "modality_configs")


class ShardedDataset(ABC):
    """分片数据集的抽象基类。"""
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path

    @abstractmethod
    def __len__(self) -> int:
        """返回分片数量"""
        pass

    @abstractmethod
    def get_shard_length(self, idx: int) -> int:
        """获取指定分片中的样本数量"""
        pass

    @abstractmethod
    def get_shard(self, idx: int) -> list:
        """加载指定分片的全部训练样本"""
        pass

    def get_shard_splits(self, idx: int) -> list:
        """获取分片中可独立加载的子集

        Applying ``process_split_item`` to every item of ``load_split(split)`` over these
        splits, in order, must give the samples of ``get_shard(idx)``. Streaming loaders
        use finer splits to start serving a shard before all of it is loaded. Defaults to
        the whole shard as one split.
        """
        return [idx]

    def load_split(self, split) -> list:
        """加载一个子集的数据"""
        return self.get_shard(split)

    def process_split_item(self, item):
        """将子集中的单条数据处理为训练样本"""
        return item

    def set_processor(self, processor: BaseProcessor):
        """绑定数据预处理器"""
        self.processor = processor

    def get_dataset_statistics(self) -> dict[str, Any]:
        """获取数据集统计量"""
        raise NotImplementedError()


# # Example chat formats (processor input)
# # Single step
# messages = [
#     {"type": "episode_step", "content": VLAStepData},
# ]
# # Single episode
# messages = [
#     {"type": MessageType.START_OF_EPISODE.value, "content": ""},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.END_OF_EPISODE.value, "content": ""},
# ]
# # Multiple episodes
# messages = [
#     {"type": MessageType.START_OF_EPISODE.value, "content": ""},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.END_OF_EPISODE.value, "content": ""},
#     {"type": MessageType.START_OF_EPISODE.value, "content": ""},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.EPISODE_STEP.value, "content": VLAStepData},
#     {"type": MessageType.END_OF_EPISODE.value, "content": ""},
# ]

# # Example usage
# messages = dataset[idx]
# model_input = processor(messages)
# model_output = model(**model_input) # or model.generate(**model_input)
# decoded_action = processor.decode_action(model_output)
