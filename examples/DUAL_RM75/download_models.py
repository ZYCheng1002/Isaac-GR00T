hf_token = ""

# 下载根目录，留空时保存在当前工作目录下，每个模型单独保存。
model_dir = ""

MODELS = {
    "gr00t": "nvidia/GR00T-N1.7-3B",
    "cosmos": "nvidia/Cosmos-Reason2-2B",
}


def main():
    import argparse
    import os
    from pathlib import Path

    # 在导入 huggingface_hub 前设置镜像，并使用普通 HTTP 下载。
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    parser = argparse.ArgumentParser(description="下载 DUAL_RM75 微调所需的模型")
    parser.add_argument("model", nargs="?", choices=["all", *MODELS], default="all")
    args = parser.parse_args()

    # 保留原来的令牌获取逻辑，留空时使用环境变量或本机已登录的账号。
    token = hf_token.strip() or os.getenv("HF_TOKEN") or os.getenv("hf_token") or None

    for name, repo_id in MODELS.items():
        if args.model not in ("all", name):
            continue

        local_dir = Path(model_dir).expanduser() / repo_id.rsplit("/", 1)[-1]
        print(f"正在从 HF-Mirror 下载 {repo_id} 到 {local_dir}")

        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                endpoint=os.environ["HF_ENDPOINT"],
                # GR00T 公开可读，仅在下载 Cosmos 时使用令牌。
                token=False if name == "gr00t" else token,
            )
        except GatedRepoError:
            raise SystemExit(
                f"请检查令牌，并在 https://huggingface.co/{repo_id} 确认访问权限。"
            ) from None

        print(f"已保存到 {local_dir.resolve()}")


if __name__ == "__main__":
    main()