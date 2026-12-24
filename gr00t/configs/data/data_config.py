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

from dataclasses import dataclass, field
from typing import Annotated, Any, List, Optional

import tyro

from gr00t.data.types import ModalityConfig

from .embodiment_configs import MODALITY_CONFIGS


@dataclass
class SingleDatasetConfig:
    """Configuration for a single dataset in a mixed-training setup.

    A list of these objects can be supplied in ``DataConfig.datasets`` to mix
    multiple datasets at arbitrary ratios.  For convenience the *legacy*
    single-dataset fields still exist; if ``datasets`` is non-empty they take
    precedence.
    """

    # Path to the dataset root directory (can be strings or dicts for complex configs)
    dataset_paths: List[Any]                    # 数据集根目录列表，支持多个数据集路径

    # Robot embodiment identifier (e.g. "gr1", "franka")
    embodiment_tag: Optional[str] = None        # 机器人或工位标识，决定使用哪套模态配置

    # Relative sampling probability (will be normalised across the list)
    mix_ratio: float = 1.0                      # 多数据集混合训练时的相对采样权重

    dataset_type: str = "physical_embodiment"   # 数据集类型，当前主要用于配置校验

    # Optional validation dataset path for open-loop evaluation
    # If not provided, falls back to dataset_paths for evaluation
    val_dataset_path: Optional[str] = None      # 开环评估的验证集路径，当前训练流程未使用


@dataclass
class DataConfig:
    """Dataset configuration (supports single or multiple datasets)."""

    # 数据集及模态配置
    datasets: List[SingleDatasetConfig] = field(default_factory=list)

    # 各工位的模态配置，包括相机、状态、动作、语言及时间索引
    modality_configs: Annotated[dict[str, dict[str, ModalityConfig]], tyro.conf.Suppress] = field(
        default_factory=lambda: MODALITY_CONFIGS
    )

    # 数据分片配置
    download_cache: bool = False                    # 下载缓存开关，当前训练流程未使用
    shard_size: int = 2**10                         # 每个数据分片的目标样本数量，默认 1024
    episode_sampling_rate: float = 0.1              # 每条轨迹拆分时，每个子集约占轨迹的比例
    num_shards_per_epoch: int = int(1e5)            # 每个 epoch 调度的分片数量，默认 100000
    # When set, replaces per-dataset mix_ratio weights with len(dataset)^alpha weights.
    ds_weights_alpha: float | None = None           # 根据数据集规模计算混合采样权重的指数

    # Override statistics from the pretrained checkpoint
    override_pretraining_statistics: bool = True    # 使用当前数据集的归一化统计量覆盖预训练统计量

    # General task / mode config (shared across datasets)
    mode: str = "single_turn"
    random_chop: float = 0.0
    mock_dataset_mode: bool = False  # if True, cache the first datapoint of each dataset and always return one of them to simulate best-case dataloading

    # Data loading
    shuffle: bool = True
    seed: int = 42
    multiprocessing_context: str = "fork"  # Options: "fork", "spawn", and "forkserver"
    allow_padding: bool = False

    # Subsample ratio for the dataset
    subsample_ratio: float = 1.0

    # Training data loader: "fast" (gr00t/data/dataset/fast_sharded_dataset.py) or "stock"
    # (ShardedMixtureDataset).
    loader: str = "fast"
    # "fast" loader settings; see FAST_LOADER_DEFAULTS in fast_sharded_dataset.py.
    fast_loader: Annotated[dict[str, Any], tyro.conf.Suppress] = field(default_factory=dict)

    # DP 图像配置（当前 GR00T N1.7 未使用）
    image_crop_size: List[int] = field(default_factory=lambda: [244, 244])      # 图像裁剪尺寸
    image_target_size: List[int] = field(default_factory=lambda: [224, 224])    # 图像目标尺寸
