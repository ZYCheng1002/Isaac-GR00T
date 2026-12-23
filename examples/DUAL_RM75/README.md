# DUAL_RM75 双臂操作工位的末端位姿微调

工位配有两台正立安装的睿尔曼 RM75 机械臂和三台相机。一台相机从上方俯视工位，另外两台分别安装在左右臂的腕部。

以下命令在仓库根目录执行。

## 下载模型

微调需要 [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B)
和 [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)。
Cosmos 使用 Qwen3-VL 架构，无需单独下载 Qwen。请先在 Cosmos 模型页申请访问权限。

在 [download_models.py](download_models.py) 第一行的 `hf_token = ""` 中填写 Hugging Face
只读令牌，提交代码前请清空。留空时脚本会使用环境变量 `HF_TOKEN`、`hf_token` 或本机登录凭据。
在安装了 `huggingface_hub` 的 Python 环境中运行以下命令。

```bash
python examples/DUAL_RM75/download_models.py
```

单独下载时，在脚本名后加 `gr00t` 或 `cosmos`。两个模型共约 12 GB，
默认使用 Hugging Face 缓存。如需指定位置，请在下载和训练前设置相同的
`HF_HUB_CACHE`，例如 `export HF_HUB_CACHE=/path/to/hf_cache`。

## 微调

激活 GR00T 训练环境，确保已生成 `data/dual_rm75`。

```bash
bash examples/DUAL_RM75/finetune.sh
```

默认使用 `nvidia/GR00T-N1.7-3B`，输出到 `outputs/dual_rm75`，关闭 W&B。
可通过 `BASE_MODEL_PATH`、`DATASET_PATH`、`OUTPUT_DIR`、`NUM_GPUS` 和
`GLOBAL_BATCH_SIZE` 调整。模型使用独立的投影编号 30。自定义基座需确认该编号可用。

## 从 LeRobot v2.1 生成训练集

```bash
python -m scripts.lerobot_conversion.prepare_dual_rm75 \
    /path/to/v4_merge data/dual_rm75
```

输出目录必须是新目录。脚本保留每条轨迹的全部帧，转换低维数据，生成模态描述和统计量，软链接原视频。
保留原视频的挂载路径。训练时请使用转换后的目录。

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

推理使用微调后的 checkpoint 和 `--embodiment-tag DUAL_RM75`。
输入的绝对状态可复用转换脚本的 `convert_pose`。标准策略返回已还原的绝对 XYZ + ROT6D
和夹爪开度，无需累加。控制器若接收 XYZW，先将 ROT6D 转回四元数。
