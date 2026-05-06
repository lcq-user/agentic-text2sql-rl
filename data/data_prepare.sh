#!/usr/bin/bash

set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=300

# SFT training
hf download birdsql/bird23-train-filtered --repo-type dataset --local-dir data/bird23-train-filtered

# SFT evaluation
hf download birdsql/bird_mini_dev --repo-type dataset --local-dir data/bird_mini_dev

# RL training
hf download birdsql/mini-interact --repo-type dataset --local-dir data/mini-interact --max-workers 1

# RL evaluation
hf download birdsql/bird-interact-lite --repo-type dataset --local-dir data/bird-interact-lite --max-workers 1

# 完整的数据可自行从 Hugging Face 下载。
