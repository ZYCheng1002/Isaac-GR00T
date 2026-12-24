# DUAL_RM75 双臂操作工位的末端位姿微调

工位配有两台正立安装的睿尔曼 RM75 机械臂和三台相机。一台相机从上方俯视工位，另外两台分别安装在左右臂的腕部。

本示例直接使用 `NEW_EMBODIMENT`。[dual_rm75_config.py](dual_rm75_config.py) 定义相机、状态、动作和语言配置，
转换和微调都加载这份配置。无需修改 GR00T 的标签或投影表。以下命令在仓库根目录执行。

## 从 LeRobot v2.1 生成训练集

在装有 GR00T 依赖的 Python 环境中运行。

```bash
python -m scripts.lerobot_conversion.prepare_dual_rm75 \
    "$HOME/mnt/DATA/datasets/lerobot_datasets/2.1/vla-factory/motor-insp/v4_merge" \
    data/dual_rm75
```

输出目录必须是新目录。脚本保留每条轨迹的全部帧，将状态和动作从 30 维转为 20 维，
生成 `meta/modality.json`、`meta/stats.json` 和 `meta/relative_stats.json`。
视频通过软链接复用，训练时请保持原视频路径可访问。相对统计量要遍历双臂的所有完整动作窗口，计算耗时较长。

## 准备模型

微调需要 [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B)
和 [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)。
训练和推理都会按 `nvidia/Cosmos-Reason2-2B` 加载视觉语言模型。`BASE_MODEL_PATH` 只指定 GR00T 基座。

如果两个模型已分别保存在 `~/mnt/DATA/model_zoo/GR00T-N1.7-3B` 和
`~/mnt/DATA/model_zoo/Cosmos-Reason2-2B`，且仓库根目录还没有 `nvidia`，可一次性创建下方软链接，
让默认模型路径直接指向本地文件。使用 Hugging Face 缓存时可跳过此步。

```bash
ln -sT "$HOME/mnt/DATA/model_zoo" nvidia
```

首次下载请先申请 Cosmos 访问权限，设置 `HF_TOKEN` 或登录 Hugging Face。
可将 [download_models.py](download_models.py) 的 `model_dir` 设为 `"nvidia"`，
再运行 `python examples/DUAL_RM75/download_models.py`。留空时脚本会把两个模型下载到当前目录下。

## 微调

激活 GR00T 训练环境，确保已生成 `data/dual_rm75`。

```bash
bash examples/DUAL_RM75/finetune.sh
```

脚本调用通用的 `examples/finetune.sh`，传入 `--embodiment-tag NEW_EMBODIMENT` 和
`--modality-config-path examples/DUAL_RM75/dual_rm75_config.py`。
默认使用 `nvidia/GR00T-N1.7-3B`，输出到 `outputs/dual_rm75`，关闭 W&B。
可通过 `BASE_MODEL_PATH`、`DATASET_PATH`、`OUTPUT_DIR`、`NUM_GPUS` 和
`GLOBAL_BATCH_SIZE` 调整。每个使用 `NEW_EMBODIMENT` 的工位应保留自己的微调检查点。

为减少三路视频解码时的内存占用，示例默认使用 `DATALOADER_NUM_WORKERS=1`、
`EPISODE_SAMPLING_RATE=0.05` 和 `SHARD_SIZE=256`。采样率控制每条轨迹如何拆分，
完整的 16 步窗口都会参与分片。可通过同名环境变量调整。

## 推理

选择本工位微调生成的检查点。标准策略从检查点读取模态配置、统计量和投影编号，推理时无需再传配置文件。
可先用一段数据做开环验证。

```bash
python gr00t/eval/open_loop_eval.py \
    --model-path outputs/dual_rm75/checkpoint-10000 \
    --embodiment-tag NEW_EMBODIMENT --dataset-path data/dual_rm75 \
    --steps 16 --execution-horizon 16
```

启动本机推理服务时，将检查点目录换成实际路径。

```bash
python gr00t/eval/run_gr00t_server.py \
    --model-path outputs/dual_rm75/checkpoint-10000 \
    --embodiment-tag NEW_EMBODIMENT --host 127.0.0.1 --port 5555
```

## 输入和输出

三路视频按 `top`、`left_wrist`、`right_wrist` 排列，语言通过 `task_index` 查表。
状态和动作均为 20 维，使用同一字段顺序。

| 字段 | 切片 | 训练目标 |
| --- | --- | --- |
| `left_eef` | `[0:9]` | 左臂相对位姿 |
| `right_eef` | `[9:18]` | 右臂相对位姿 |
| `left_gripper` | `[18:19]` | 左夹爪绝对开度 |
| `right_gripper` | `[19:20]` | 右夹爪绝对开度 |

原始位姿按 `x y z qx qy qz qw` 读取。转换后为 `x y z r00 r01 r02 r10 r11 r12`，
即旋转矩阵的前两行。两臂的第一个目标已对应下一帧状态，无需再次移位。
Parquet 保留绝对目标。训练时每臂的 16 步动作都以当前观测为参考，
按 `T_state(t)⁻¹ @ T_action(t+k)` 计算，平移也在当前末端坐标系中表达。
相对目标按每个预测步各维的最小值和最大值归一化。夹爪保留原始目标开度（0–99）。

客户端输入一帧原始 30 维 `raw_state`、三张同步的 `uint8` RGB 图像（形状为 `H × W × 3`）
和任务字符串 `task`。若已有绝对 XYZ + Rot6D 状态，直接使用表中的分组即可。

```python
from gr00t.policy.server_client import PolicyClient
from scripts.lerobot_conversion.prepare_dual_rm75 import convert_pose

state = convert_pose(raw_state)[None, None, :]
obs = {
    "video": {
        "top": top[None, None],
        "left_wrist": left_wrist[None, None],
        "right_wrist": right_wrist[None, None],
    },
    "state": {
        "left_eef": state[..., :9],
        "right_eef": state[..., 9:18],
        "left_gripper": state[..., 18:19],
        "right_gripper": state[..., 19:20],
    },
    "language": {"annotation.human.task_description": [[task]]},
}
with PolicyClient(host="127.0.0.1", port=5555) as client:
    actions, _ = client.get_action(obs)
```

`actions` 使用表中四个字段名。两臂各返回 `(1, 16, 9)` 的**绝对 XYZ + Rot6D**，
两夹爪各返回 `(1, 16, 1)` 的**绝对开度**。无需再次乘以当前位姿或逐步累加。
控制器若接收 XYZW，先将 Rot6D 转回四元数。
