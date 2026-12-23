# SPDX-License-Identifier: Apache-2.0

"""将 DUAL_RM75 的 LeRobot v2.1 数据转换为 GR00T 双臂末端训练集。"""

import argparse
import json
from pathlib import Path
import shutil

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats, generate_stats
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


TAG = EmbodimentTag.DUAL_RM75
CONFIG = MODALITY_CONFIGS[TAG.value]
GROUPS = {
    "left_eef": {"start": 0, "end": 9},
    "right_eef": {"start": 9, "end": 18},
    "left_gripper": {"start": 18, "end": 19},
    "right_gripper": {"start": 19, "end": 20},
}
SIDES = ("left", "right")
GRIPPERS = [f"{side}_gripper.{side}_opening" for side in SIDES]


def convert_pose(values: np.ndarray) -> np.ndarray:
    """将 (..., 30) 转为双臂绝对位姿和夹爪开度 (..., 20)。"""
    if values.shape[-1] != 30 or not np.isfinite(values).all():
        raise ValueError("DUAL_RM75 输入应为有限的 30 维向量")
    # 两臂各占 14 维，跳过每臂的前 7 个关节角，仅取 XYZ + XYZW。
    poses = values[..., :28].reshape(-1, 14)[:, 7:]
    # GR00T 按行展开旋转矩阵的前两行。保留绝对位姿，训练时再计算相对量。
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    eef = np.column_stack([poses[:, :3], rotations[:, :2, :].reshape(-1, 6)])
    eef = eef.reshape(*values.shape[:-1], 18)
    return np.concatenate([eef, values[..., 28:]], axis=-1).astype(np.float32)


def prepare_data(source: Path, output: Path) -> None:
    meta = source / "meta"
    info = json.loads((meta / "info.json").read_text())
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    cameras = {
        key: {"original_key": f"observation.images.{key}"} for key in CONFIG["video"].modality_keys
    }
    modality = {
        "state": GROUPS,
        "action": GROUPS,
        "video": cameras,
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    # 兼容原始采集数据的旧名称，仅在转换后的副本中使用新名称。
    if info["robot_type"] == "lingx_v1":
        info["robot_type"] = TAG.value
    if info["robot_type"] != TAG.value or any(
        v["original_key"] not in info["features"] for v in cameras.values()
    ):
        raise ValueError("请检查 info.json 中的 robot_type 字段和三路相机名称")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        names = feature["names"]
        for side, start in zip(SIDES, (7, 21)):
            expected = [f"{side}_arm_pose.{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
            if names[start : start + 7] != expected or names[28:] != GRIPPERS:
                raise ValueError(f"{key} 的末端位姿或夹爪顺序不匹配")
        axes = ("x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12")
        feature["names"] = [f"{side}_eef.{axis}" for side in SIDES for axis in axes] + GRIPPERS
        feature["shape"] = [20]

    # 独立目录存放 Parquet 和统计量，视频只读复用，拒绝覆盖已有数据。
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "meta"
    dest.mkdir()
    (output / "videos").symlink_to(
        (source / "videos").resolve(strict=True), target_is_directory=True
    )
    shutil.copyfile(meta / "tasks.jsonl", dest / "tasks.jsonl")
    shutil.copyfile(meta / "episodes.jsonl", dest / "episodes.jsonl")
    for episode in episodes:
        i = episode["episode_index"]
        path = Path(
            info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        )
        if path.is_absolute() or ".." in path.parts or path.parts[0] != "data":
            raise ValueError(f"无效的 Parquet 相对路径 {path}")
        df = pd.read_parquet(source / path)
        for key in ("observation.state", "action"):
            df[key] = list(convert_pose(np.stack(df[key])))
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output / path, index=False)

    (dest / "info.json").write_text(json.dumps(info, indent=2))
    (dest / "modality.json").write_text(json.dumps(modality, indent=2))
    print(f"{len(episodes)} 条轨迹，共 {sum(ep['length'] for ep in episodes)} 帧")
    generate_stats(output)
    generate_rel_stats(output, TAG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始 LeRobot v2.1 目录")
    parser.add_argument("output", type=Path, help="新建的 GR00T 训练目录")
    args = parser.parse_args()
    prepare_data(args.source, args.output)
