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

# Finetune config used for single node post-training.
from dataclasses import dataclass
import warnings


@dataclass
class FinetuneConfig:
    """
    Configuration for fine-tuning a Vision-Language-Action (VLA) model.

    This dataclass defines all parameters needed to launch a fine-tuning job
    on a pretrained base model using a custom dataset and embodiment-specific
    modality configuration. It controls model tuning options, data augmentation,
    and training hyperparameters.
    """

    # --- Data and Model Paths ---
    # 预训练模型路径，支持 Hugging Face 模型 ID 或本地 checkpoint 目录
    base_model_path: str
    # 数据集根目录，支持多个数据集路径，Linux 下使用冒号分隔
    dataset_path: str
    # 机器人或工位标识，用于匹配模态配置和对应的投影层，不区分大小写
    embodiment_tag: str
    # 自定义模态配置 Python 文件路径，None 表示使用内置注册的模态配置
    modality_config_path: str | None = None

    # --- Model Tuning Flags ---
    # 是否微调 Cosmos 的语言模型，默认冻结
    tune_llm: bool = False
    # 是否微调 Cosmos 的视觉编码器，默认冻结
    tune_visual: bool = False
    # 是否微调状态编码器、动作编码器、动作解码器及位置编码器，默认微调
    tune_projector: bool = True
    # 是否微调动作生成网络 DiT，默认微调
    tune_diffusion_model: bool = True
    # 训练时随机丢弃状态信息的概率，降低模型对自身状态的依赖
    state_dropout_prob: float = 0.2
    # 严格屏蔽视觉语言序列的 Padding Token
    strict_vl_padding_mask: bool | None = None
    # 严格屏蔽动作序列的 Padding Token
    strict_action_padding_mask: bool | None = None

    # --- Data Augmentation ---
    # 随机旋转角度范围 ±angle（度），None 继承预训练配置
    random_rotation_angle: int | None = None
    # 随机调整亮度、对比度、饱和度和色调，None 继承预训练配置
    color_jitter_params: dict[str, float] | None = None
    # 使用 1% 和 99% 分位数作为归一化上下界，False 使用实际最小值和最大值
    use_percentiles: bool = True
    # 保持宽高比缩放后的目标短边长度，单位为像素
    shortest_image_edge: int | None = None
    # 裁剪时宽高各自保留的比例，训练随机裁剪，推理居中裁剪
    crop_fraction: float | None = None
    # JSON 格式的额外增强配置，支持基于掩码的背景噪声和区域颜色扰动
    extra_augmentation_config: str | None = None
    """
    JSON string for extra image augmentations (mask-based and others).

    Expected keys include:
      - "background_noise_transforms": list of dicts for noise on mask regions
          - "target_mask_values": list of int (e.g., [0])
          - "p": float (probability of applying)
      - "masked_region_transforms": list of dicts for color tint on mask regions
          - "target_mask_values": list of int (e.g., [4] or [5])
          - "p": float (probability of applying)
          - "alpha_range": [min, max] for random_tint intensity

    Example: {"background_noise_transforms": [{"target_mask_values": [0], "p": 0.9}],
              "masked_region_transforms": [{"target_mask_values": [4], "p": 1.0, "alpha_range": [0, 1]}]}

    If None, no extra augmentations are applied.
    """

    # --- Training Configuration ---
    global_batch_size: int = 64
    """Total batch summed across all GPUs in one forward/backward, BEFORE
    gradient accumulation."""

    dataloader_num_workers: int = 2
    """Number of parallel worker processes used for data loading."""

    learning_rate: float = 1e-4
    """Initial learning rate for optimizer."""

    gradient_accumulation_steps: int = 1
    """Forward passes per optimizer step. Multiplies ``global_batch_size`` to
    produce the post-accumulation per-optimizer-step batch."""

    output_dir: str = "./outputs"
    """Directory where model checkpoints, logs, and outputs are saved."""

    experiment_name: str | None = None
    """Optional experiment name used as the W&B run name. Defaults to the output directory basename."""

    wandb_project: str = "finetune-gr00t-n1d7"
    """W&B project name to log runs to."""

    save_steps: int = 1000
    """Frequency (in training steps) at which to save checkpoints."""

    save_total_limit: int = 5
    """Maximum number of checkpoints to keep before older ones are deleted."""

    num_gpus: int = 1
    """Number of GPUs available for distributed or single-node training."""

    use_wandb: bool = False
    """
    If True, log metrics and artifacts to Weights & Biases (wandb).
    The project is `finetune-gr00t-n1d7`.
    You need to login to wandb to view the logs.
    """

    max_steps: int = 10000
    """Total number of training steps to run before stopping."""

    weight_decay: float = 1e-5
    """Weight decay coefficient for optimizer (L2 regularization)."""

    warmup_ratio: float = 0.05
    """Proportion of total training steps used for learning rate warm-up."""

    ds_weights_alpha: float | None = None
    """Power-law exponent for dataset soup weighting. When set, each dataset's
    sampling weight is len(dataset)^alpha and per-dataset mix_ratio values are ignored."""

    shard_size: int = 2**10
    """Size of the shard to use for the dataset during preloading."""

    episode_sampling_rate: float = 0.1
    """Sampling rate for the episodes."""

    num_shards_per_epoch: int = int(1e5)
    """Number of shards to use for the dataset. reduce this number if vram is limited."""

    save_only_model: bool = False
    """If True, save only model weights (skip optimizer/scheduler/RNG states). Cannot resume training from these checkpoints."""

    resume_from_checkpoint: bool = False
    """If True, resume from the latest ``checkpoint-*`` in ``output_dir``. Default
    False so a rerun against an existing ``output_dir`` starts fresh instead of
    silently merging with a previous experiment. Incompatible with
    ``save_only_model=True`` (enforced by ``experiment.run``)."""

    skip_weight_loading: bool = False
    """If True, skip loading model weights from base_model_path (architecture only).
    The processor (tokenizer/config) is still loaded from base_model_path.
    Useful for CI/testing to skip the slow checkpoint shard loading."""

    # --- Data Loader ---
    data_loader: str = "fast"
    """Training data loader: "fast" (default; decodes only the video frames each sample
    reads and streams samples through a shuffle buffer) or "stock" (the previous loader).
    "fast" serves the same samples as "stock", reordered within about
    ``fast_shuffle_buffer`` samples instead of within each shard, so batches mix datasets
    more and up to that many samples cross each epoch boundary. The order is reproducible
    for a given seed."""

    fast_decode_threads: int = 2
    """"fast" loader: episode decode threads per dataloader worker."""

    fast_ffmpeg_threads: int = 1
    """"fast" loader: FFmpeg threads per video decoder (stock uses 0 = one per core)."""

    fast_shuffle_buffer: int = 0
    """"fast" loader: shuffle buffer size in samples. 0 means ``shard_size``."""

    fast_min_fill: int = 0
    """"fast" loader: samples buffered before the first yield; the buffer then grows by one
    sample per served sample up to the shuffle buffer size. 0 means a quarter of the
    shuffle buffer."""

    def __post_init__(self) -> None:
        if self.data_loader not in ("stock", "fast"):
            raise ValueError(f"data_loader must be 'stock' or 'fast', got {self.data_loader!r}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.gradient_accumulation_steps > 1:
            accumulated_batch_size = self.global_batch_size * self.gradient_accumulation_steps
            warnings.warn(
                f"global_batch_size={self.global_batch_size} is pre-accumulation; "
                f"accumulated_batch_size={accumulated_batch_size} "
                f"(× gradient_accumulation_steps={self.gradient_accumulation_steps}).",
                stacklevel=2,
            )
