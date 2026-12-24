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
GR00T N1.7 根据图像、语言指令和机器人状态，一次生成一段动作。

Gr00tN1d7用同一份 Gr00tN1d7Config 构建图文骨干网络和动作头。
骨干网络提取图文特征，动作头结合这些特征和状态生成动作。

Gr00tN1d7ActionHead 的训练和推理共用同一个速度预测网络。
训练时，forward 在噪声与示范动作之间采样一个中间点，学习该点的速度。
推理时，get_action 编码一次观测，get_action_with_features 反复预测速度并更新整段动作。

下文用 B 表示批大小，L 表示图文序列长度，T 表示状态历史帧数（state_history_length），
H、D 分别表示补齐后的动作步数（action_horizon）和每步的动作维度（max_action_dim）。
"""

import logging
from typing import Any, Tuple

import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT, SelfAttentionTransformer
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)


logger = logging.getLogger(__name__)


def _expand_action_mask(
    action_mask: torch.Tensor | None, actions: torch.Tensor
) -> torch.Tensor | None:
    """将逐步掩码 [B, H, 1] 或逐元素掩码 [B, H, D] 统一为动作的形状，1 表示有效。"""
    if action_mask is None:
        return None
    if action_mask.ndim != 3 or action_mask.shape[:2] != actions.shape[:2]:
        raise ValueError(
            "action_mask must have shape "
            f"(batch, horizon, action_dim), got {tuple(action_mask.shape)}"
        )
    if action_mask.shape[-1] not in (1, actions.shape[-1]):
        raise ValueError(
            f"action_mask dimension must be 1 or {actions.shape[-1]}, got {action_mask.shape[-1]}"
        )
    return action_mask.to(device=actions.device, dtype=actions.dtype).expand_as(actions)


class Gr00tN1d7ActionHead(nn.Module):
    """用流匹配（Flow Matching）学习从高斯噪声到归一化动作的速度场。

    以 Gr00tN1d7Config 的默认值为例，状态编码成 1 个 token，40 步动作各占 1 个。
    扩散 Transformer（DiT）接收 [B, 41, 1536]，通过交叉注意力读取 [B, L, 2048]的图文特征，输出 [B, 41, 1024]。
    解码后取末尾 40 个位置，得到 [B, 40, 132] 的速度。
    """

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d7Config):
        super().__init__()
        # 兼容缺少这两个字段的旧检查点。加载后仍为 None 时沿用旧的填充处理方式。
        if config.strict_vl_padding_mask is None:
            config.strict_vl_padding_mask = False
        if config.strict_action_padding_mask is None:
            config.strict_action_padding_mask = False
        self.config = config
        # 编码器输出宽度 input_embedding_dim 需匹配 DiT 的注意力头数 × 每头维度。
        # 解码器输入宽度 hidden_size 需匹配 diffusion_model_cfg 中的 output_dim。
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        # 默认的 AlternateVLDiT 让不同交叉注意力层分别读取图像与非图像 token。
        # 普通 DiT 的交叉注意力层读取整段图文特征。
        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
            )
            logger.info("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
            )
            logger.info("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        # 不同机器人共享 DiT。下面三个模块按每条样本的 embodiment_id 选择投影权重，
        # 将各自的状态和动作映射到共享特征空间，再把 DiT 的输出映射回动作空间。
        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim * config.state_history_length,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        # 图文特征在送入 DiT 前可先做 LayerNorm 和自注意力，序列长度 L 保持不变。
        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if vl_self_attention_cfg and vl_self_attention_cfg.get("num_layers", 0) > 0:
            self.vl_self_attention = SelfAttentionTransformer(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()
        # 这个标志仅控制图文自注意力。若使用绝对位置编码，左填充还会改变真实
        # token 的位置，仅屏蔽填充无法消除这种影响。DiT 的交叉注意力单独处理掩码。
        self.mask_vl_padding = config.strict_vl_padding_mask and not isinstance(
            self.vl_self_attention, nn.Identity
        )
        if self.mask_vl_padding and self.vl_self_attention.config.positional_embeddings:
            logger.warning(
                "strict_vl_padding_mask is not applied to vl_self_attention because its "
                "positional_embeddings are set: left padding shifts the absolute positions of "
                "the real VL tokens, so masking the padding cannot make them "
                "padding-independent. The DiT cross-attention still masks VL padding."
            )
            self.mask_vl_padding = False

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.state_dropout_prob = config.state_dropout_prob

        # from_pretrained 可能在 meta 设备或默认 bf16 的上下文中构建动作头。
        # meta 张量没有实际数据，Beta 无法校验参数或正常采样。显式用 CPU/float32
        # 保存分布参数，避免加载方式影响时间采样，采样后再转到动作所在设备和精度。
        self.beta_dist = Beta(
            torch.tensor(float(config.noise_beta_alpha), dtype=torch.float32, device="cpu"),
            torch.tensor(float(config.noise_beta_beta), dtype=torch.float32, device="cpu"),
        )
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        """分别控制投影层（含动作位置编码）、DiT 和图文特征处理层是否参与微调。"""
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)
        logger.debug(f"Tune action head projector: {self.tune_projector}")
        logger.debug(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        logger.debug(f"Tune action head vlln: {self.tune_vlln}")
        if not tune_projector and not tune_diffusion_model and not tune_vlln:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logger.debug(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            logger.warning("No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """训练器调用 model.train() 后，将冻结的子模块切回评估模式。

        requires_grad=False 只关闭参数梯度，Dropout 等层的行为仍由训练模式决定。
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()

    def sample_time(self, batch_size, device, dtype):
        """每条样本独立采样一个流匹配时间 t，整段 H 步动作共享这个 t。"""
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        """更新 backbone_output 中的图文特征，保留原来的有效位置掩码和图像掩码。"""
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        if self.mask_vl_padding:
            backbone_features = self.vl_self_attention(
                backbone_features, attention_mask=backbone_output["backbone_attention_mask"]
            )
        else:
            backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """训练时，给定图文和状态，在随机时间 t 预测整段动作的流匹配速度。

        backbone_output 提供 [B, L, backbone_embedding_dim] 的图文特征和 [B, L] 的掩码。
        action_input 包含状态 [B, T, max_state_dim]、示范动作 [B, H, D]、
        action_mask 和选择投影权重的 embodiment_id [B]。

        返回标量 loss、逐元素损失 action_loss、动作掩码以及图文和状态特征。
        """
        self.set_frozen_modules_to_eval_mode()

        # 1. 编码条件。图文保留 L 个 token，T 帧状态沿特征维展平，共用一个 token。
        backbone_output = self.process_backbone_output(backbone_output)
        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device
        embodiment_id = action_input.embodiment_id

        assert action_input.state.shape[1] == self.config.state_history_length
        action_input.state = action_input.state.view(action_input.state.shape[0], 1, -1)
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # 按样本随机清零整个状态 token，保留它在序列中的位置。
        if self.training and self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout)

        # 2. 训练始终用 action_mask 排除填充位置的损失。严格模式还会在编码前
        # 清零无效维度的动作和噪声，避免它们影响同一步内其他维度的预测。
        actions = action_input.action
        action_mask = _expand_action_mask(action_input.action_mask, actions)
        if action_mask is None:
            raise ValueError("action_mask is required during training")
        strict_action_mask = action_mask if self.config.strict_action_padding_mask else None
        if strict_action_mask is not None:
            actions = actions * strict_action_mask
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        if strict_action_mask is not None:
            noise = noise * strict_action_mask
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # [B, 1, 1]，沿动作步和动作维度广播。

        # 3. 沿直线从噪声 ε（t=0）走向示范动作 a（t=1）。
        # x_t = (1-t)ε + t·a，对 t 求导得监督目标 v = a - ε。
        # 这里的速度描述整段动作随 t 的变化，与机器人的关节速度含义不同。
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise
        action_token_mask = None
        if strict_action_mask is not None:
            noisy_trajectory = noisy_trajectory * strict_action_mask
            velocity = velocity * strict_action_mask
            # [B, H, D] → [B, H]，某一步只要有一个有效维度就保留该 token。
            action_token_mask = strict_action_mask.any(dim=-1)

        # 4. 插值用连续时间 t，动作编码器和 DiT 接收离散时间桶编号 [B]。
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # 同一条轨迹的所有动作共享 t，位置编码用 0 到 H-1 区分各步的先后顺序。
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        if action_token_mask is not None:
            action_features = action_features * action_token_mask.unsqueeze(-1).to(
                dtype=action_features.dtype
            )

        # 5. DiT 的输入序列为 [状态, 动作 0, ..., 动作 H-1]，形状 [B, 1+H, input_embedding_dim]。
        # 图文特征通过 encoder_hidden_states 单独传入，作为交叉注意力的键和值。
        sa_embs = torch.cat((state_features, action_features), dim=1)
        hidden_attention_mask = None
        if action_token_mask is not None:
            # 自注意力保留首位状态 token，屏蔽整步都为填充的动作 token。
            hidden_attention_mask = torch.cat(
                (
                    torch.ones(state_features.shape[:2], device=device, dtype=torch.bool),
                    action_token_mask,
                ),
                dim=1,
            )
        vl_attn_mask = backbone_output.backbone_attention_mask

        # 交替版始终用有效位置掩码筛选图像和非图像 token。
        # 普通版只在 strict_vl_padding_mask 开启时屏蔽图文填充。
        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
                hidden_attention_mask=hidden_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask if self.config.strict_vl_padding_mask else None,
                timestep=t_discretized,
                return_all_hidden_states=True,
                hidden_attention_mask=hidden_attention_mask,
            )

        # 6. 解码器对所有位置做投影。跳过首位状态，pred_actions 是 H 步的预测速度。
        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]
        if strict_action_mask is not None:
            pred_actions = pred_actions * strict_action_mask

        # 在整个批次的有效动作元素上求均方误差，分母按有效标量个数计算。
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss = action_loss.sum() / (action_mask.sum() + 1e-6)

        return {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """推理时只编码一次观测，后续每次更新动作都复用这两组特征。

        返回图文特征 [B, L, backbone_embedding_dim] 和状态特征 [B, 1, input_embedding_dim]。
        """
        backbone_output = self.process_backbone_output(backbone_output)
        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # 调用方须提供完整的 T 帧状态，与训练时一样展平为 [B, 1, T * max_state_dim]。
        state = action_input.state
        current_T = state.shape[1]
        assert current_T == self.config.state_history_length, "current_T != state_history_length"
        state = state.view(state.shape[0], 1, -1)
        state_features = self.state_encoder(state, embodiment_id)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """从初始轨迹出发，沿预测速度场做 N 次欧拉更新，得到整段动作。

        backbone_features 和 state_features 来自 _encode_features，backbone_output
        还提供图文掩码。若 action_input 带有上一段动作，则按 options 设置重叠区。
        """
        vl_embeds = backbone_features

        # 1. 为每条样本生成 [H, D] 的初始高斯噪声，对应训练插值的 t=0。
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

        # H 是动作步数，N 是生成这 H 步动作所需的迭代次数。vel_strength 控制各元素的更新幅度。
        dt = 1.0 / self.num_inference_timesteps
        vel_strength = torch.ones_like(actions)
        action_mask = None
        # 严格模式下，即使没有示范动作，也需要处理器按机器人的有效步数和维度提供掩码。
        if self.config.strict_action_padding_mask:
            action_mask = _expand_action_mask(action_input.get("action_mask"), actions)
            if action_mask is None:
                raise ValueError(
                    "action_mask is required when strict_action_padding_mask is enabled"
                )
        action_token_mask = None
        hidden_attention_mask = None
        if action_mask is not None:
            actions = actions * action_mask
            vel_strength = vel_strength * action_mask
            action_token_mask = action_mask.any(dim=-1)
            hidden_attention_mask = torch.cat(
                (
                    torch.ones(state_features.shape[:2], device=device, dtype=torch.bool),
                    action_token_mask,
                ),
                dim=1,
            )

        # 2. 可选的实时动作分块（RTC）。推理时传入的 action 是上一段动作，
        # 用它的末尾初始化新段的开头，使连续两次预测能平滑衔接。
        if "action" in action_input:
            assert options is not None, "options is not None"
            assert "action_horizon" in options, "action_horizon is not in options"
            assert "rtc_overlap_steps" in options, "rtc_overlap_steps is not in options"
            assert "rtc_frozen_steps" in options, "rtc_frozen_steps is not in options"
            assert "rtc_ramp_rate" in options, "rtc_ramp_rate is not in options"

            action_horizon_before_padding = options["action_horizon"]

            # 按上一段补齐前的有效长度取最后 rtc_overlap_steps 步，避开尾部填充。
            actions[:, : options["rtc_overlap_steps"], :] = action_input["action"][
                :,
                action_horizon_before_padding
                - options["rtc_overlap_steps"] : action_horizon_before_padding,
                :,
            ]
            # 推理延迟期间会执行的前 rtc_frozen_steps 步保持不变。
            # 重叠区剩余位置越靠后，允许更新的幅度越大，rtc_ramp_rate 控制增长曲线。
            vel_strength[:, : options["rtc_frozen_steps"], :] = 0.0
            intermediate_steps = options["rtc_overlap_steps"] - options["rtc_frozen_steps"]
            t = torch.linspace(0.0, 1.0, intermediate_steps + 2, device=device)
            ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * t)
            ramp = ramp / ramp[-1].clamp_min(1e-8)
            ramp = ramp[1:-1]  # 去掉两端的 0 和 1，仅取过渡段的权重。
            vel_strength[
                :,
                options["rtc_frozen_steps"] : options["rtc_overlap_steps"],
                :,
            ] = ramp[None, :, None].to(device)

        # 3. 每次都更新整段轨迹。默认 N=4、时间桶数为 1000，依次用 0、250、500、750。
        for t in range(self.num_inference_timesteps):
            t_cont = t / float(self.num_inference_timesteps)  # 在每个积分区间的起点预测速度。
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # 轨迹和生成时间每轮都在变，因此需要重新编码动作。
            if action_mask is not None:
                actions = actions * action_mask
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs
            if action_token_mask is not None:
                action_features = action_features * action_token_mask.unsqueeze(-1).to(
                    dtype=action_features.dtype
                )

            # 与训练一致，状态和动作拼成 1+H 个 token，图文特征仍由交叉注意力读取。
            sa_embs = torch.cat((state_features, action_features), dim=1)

            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                    hidden_attention_mask=hidden_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    encoder_attention_mask=(
                        backbone_output.backbone_attention_mask
                        if self.config.strict_vl_padding_mask
                        else None
                    ),
                    hidden_attention_mask=hidden_attention_mask,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]
            if action_mask is not None:
                pred_velocity = pred_velocity * action_mask

            # 对应训练中的 dx_t/dt = v。普通推理时，有效位置按 x_{t+dt} = x_t + dt·v 更新。
            actions = actions + dt * pred_velocity * vel_strength
            if action_mask is not None:
                actions = actions * action_mask

        return BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )

    @torch.no_grad()
    def get_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """根据图文特征、状态 [B, T, max_state_dim] 和 embodiment_id [B] 生成动作。

        action_pred [B, H, D] 仍是归一化后的动作。Gr00tPolicy 调用处理器的
        decode_action 去掉填充、按动作组拆分，并还原为机器人使用的物理单位。
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
            action_input=action_input,
            options=options,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """用 BatchFeature 包装整批数据，便于动作头通过属性名访问各字段。"""
        return BatchFeature(data=batch)


def get_backbone_cls(config: Gr00tN1d7Config):
    if "Cosmos-Reason2" in config.model_name or "Qwen3-VL" in config.model_name:
        # Qwen3Backbone 依赖较新版 transformers，选定骨干网络后再导入。
        from gr00t.model.modules.qwen3_backbone import Qwen3Backbone

        return Qwen3Backbone
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")


class Gr00tN1d7(PreTrainedModel):
    """视觉、语言、动作（VLA）模型的总入口。训练调用 forward，生成动作调用 get_action。"""

    # 配置类定义在 gr00t/configs/model/gr00t_n1d7.py，检查点可覆盖其中的默认值。
    config_class = Gr00tN1d7Config
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Gr00tN1d7Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """用同一份 config 构建骨干网络、动作头和图文数据组装器。

        transformers_loading_kwargs 传给骨干网络和图文处理器的 from_pretrained。
        训练时由 setup.py 组装 trust_remote_code、local_files_only、revision、cache_dir 和 token。
        """
        super().__init__(config)
        self.config = config

        # 默认的 Cosmos-Reason2-2B 使用 Qwen3-VL 架构。select_layer 指定保留的
        # 语言模型层数，最后一个保留层的隐藏状态作为图文特征。
        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        self.action_head = Gr00tN1d7ActionHead(config)
        from .processing_gr00t_n1d7 import Gr00tN1d7DataCollator

        self.collator = Gr00tN1d7DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """准备两路输入，并将张量移到模型所在设备。"""

        # 兼容尚未组批的图文输入。已由 Gr00tN1d7DataCollator 处理的批次可跳过此分支。
        if "vlm_content" in inputs:
            vlm_content_list = inputs["vlm_content"]
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # 多环境并行时按原顺序处理所有图文样本，原地替换 inputs 中的 vlm_content。
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        # 两侧都先包装完整批次，计算时各取所需字段。骨干网络读取 input_ids、
        # attention_mask、pixel_values 和 image_grid_thw，动作头读取状态、动作和具身索引等。
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        # 仅浮点张量跟随模型精度，保留 token 索引、具身索引和布尔掩码的类型。
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """训练入口。动作头使用示范动作和 action_mask 计算流匹配损失。"""
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # 骨干网络返回图文特征、有效 token 掩码和标识图像 token 的 image_mask。
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict, options: dict[str, Any] | None = None) -> BatchFeature:
        """推理入口。常规推理只需观测和具身信息，开启严格动作掩码时还需 action_mask。"""
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # 每次观测只运行一次骨干网络，迭代更新动作的循环在动作头内部。
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs, options)

        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Hugging Face 加载检查点时，先按 model_type 找到配置类，再按配置类找到模型类。
AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)
