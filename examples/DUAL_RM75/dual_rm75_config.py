# SPDX-License-Identifier: Apache-2.0

"""DUAL_RM75 的转换、统计和微调共用此配置。"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


TAG = EmbodimentTag.NEW_EMBODIMENT
GROUPS = {
    "left_eef": {"start": 0, "end": 9},
    "right_eef": {"start": 9, "end": 18},
    "left_gripper": {"start": 18, "end": 19},
    "right_gripper": {"start": 19, "end": 20},
}

CONFIG = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["top", "left_wrist", "right_wrist"],
    ),
    "state": ModalityConfig(delta_indices=[0], modality_keys=list(GROUPS)),
    "action": ModalityConfig(
        # 原始 action[t] 已指向下一帧，整段共用 state[t] 作为参考。
        delta_indices=list(range(16)),
        modality_keys=list(GROUPS),
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROT6D,
                state_key="left_eef",
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROT6D,
                state_key="right_eef",
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(CONFIG, embodiment_tag=TAG)
