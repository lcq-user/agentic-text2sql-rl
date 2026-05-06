# Agentic RL for Interactive Text-to-SQL

这是一个面向个人研究的 Agentic RL 项目。项目基于 BIRD / mini-interact 数据，使用 Qwen3-4B-Instruct 作为开源底座模型，完成了从单轮 Text-to-SQL SFT 到多轮交互式 SQL Agent 的环境构建、轨迹采样、PPO 训练和评估闭环。

## 项目特点

- 基于 BIRD Mini-Dev 构建单轮 Text-to-SQL baseline 与 SFT 评估。
- 使用 Qwen3-4B-Instruct + LoRA 进行监督微调。
- 基于 mini-interact 实现多轮 agent 环境，支持 `reset()` / `step()`。
- 设计工具式动作空间：`ASK_USER[...]`、`LOOKUP_KNOWLEDGE[...]`、`RUN_SQL[...]`、`FINISH[...]`。
- 支持 SQLite 执行评估、知识检索、动作解析、reward 计算和 trajectory 记录。
- 实现轻量 PPO 训练，包含 rollout buffer、minibatch update、clipped objective、KL penalty。
- 可选支持 value head + GAE，用于对比完整 PPO 与简化 PPO 的训练效果。
- 使用固定 train/dev/test split 对 Agentic RL policy 做可复现实验。

## 目录结构

```text
.
├── data/
│   ├── data_prepare.sh           # 数据下载脚本
│   └── birdsql数据集介绍.md
├── scripts/
│   ├── sft/
│   │   ├── train_sft.py          # LoRA SFT 训练
│   │   └── eval_bird_minidev.py  # BIRD Mini-Dev 单轮 SQL 评估
│   └── agentic_rl/
│       ├── mini_interact_env.py          # mini-interact 环境
│       ├── run_mini_interact_rollout.py  # 单任务 rollout
│       ├── collect_rollouts.py           # 批量 trajectory 采样
│       ├── evaluate_agentic_policy.py    # Agent policy 评估
│       ├── train_agentic_rl.py           # PPO / REINFORCE 训练
│       └── create_mini_interact_splits.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 环境安装

建议使用 Python 3.10+，并准备一张至少 24GB 显存的 GPU。项目开发时使用单张 RTX 4090 24GB。

```bash
pip install -r requirements.txt
```

如果使用本地 Hugging Face 模型，请确保模型目录可访问。例如：

```text
/path/to/Qwen3-4B-Instruct-2507
```

## 数据准备

本项目用到两类数据：

- BIRD Text-to-SQL 数据：用于 SFT 和单轮 SQL 评估。
- mini-interact 数据：用于 Agentic RL 环境、rollout 和多轮评估。

当前代码默认路径：

```text
data/bird23-train-filtered/train
data/bird_mini_dev/minidev/MINIDEV
data/mini-interact
```

mini-interact 的 GT 文件需要按官方说明邮件获取。代码会读取：

```text
data/mini-interact/mini_interact.jsonl
data/mini-interact/mini_interact_GTs_20251112.jsonl
```

## 1. 单轮 Text-to-SQL SFT

使用 Qwen3-4B-Instruct 和 LoRA 进行 SFT：

```bash
export OMP_NUM_THREADS=1

python scripts/sft/train_sft.py \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --train-file data/bird23-train-filtered/train/train.json \
  --tables-json data/bird23-train-filtered/train/train_tables.json \
  --output-dir outputs/qwen3_4b_instruct_sft_v1 \
  --logging-dir logs/qwen3_4b_instruct_sft_v1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --max-length 1024 \
  --num-train-epochs 3 \
  --learning-rate 2e-4 \
  --val-ratio 0.02 \
  --eval-steps 100 \
  --save-steps 100 \
  --gradient-checkpointing
```

单轮 Mini-Dev 评估：

```bash
python scripts/sft/eval_bird_minidev.py \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --lora-path outputs/qwen3_4b_instruct_sft_v1/checkpoint-3465 \
  --output-path eval_results/qwen3_4b_instruct_sft_v1/predictions_mini_dev_sqlite.jsonl \
  --metrics-path eval_results/qwen3_4b_instruct_sft_v1/metrics_mini_dev_sqlite.json
```

## 2. 创建 mini-interact Split

```bash
python scripts/agentic_rl/create_mini_interact_splits.py \
  --dataset-root data/mini-interact \
  --output-path data/mini-interact/splits_v1.json \
  --train-size 240 \
  --dev-size 30 \
  --test-size 30 \
  --seed 42
```

## 3. SFT Policy 的 Agentic 评估

```bash
python scripts/agentic_rl/evaluate_agentic_policy.py \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --lora-path outputs/qwen3_4b_instruct_sft_v1/checkpoint-3465 \
  --dataset-root data/mini-interact \
  --split-file data/mini-interact/splits_v1.json \
  --split dev \
  --limit 30 \
  --max-steps 8 \
  --probe-max-new-tokens 128 \
  --finish-max-new-tokens 384 \
  --output-path eval_results/agentic_policy_sft_dev/predictions_mini_interact.jsonl \
  --metrics-path eval_results/agentic_policy_sft_dev/metrics_mini_interact.json
```

主要指标：

- `success_rate`：最终 `FINISH[sql]` 的执行结果是否与 GT SQL 一致。
- `avg_reward`：平均 episode reward。
- `finish_rate`：每个 episode 是否触发过 `FINISH`。
- `sql_exec_success_rate`：`RUN_SQL` / `FINISH` 中 SQL 可执行比例。
- `invalid_action_rate`：非法动作比例。
- `knowledge_hit_rate`：知识检索命中比例。

## 4. Agentic RL 训练

默认 PPO 是简化版，不启用 value head / GAE。该版本在当前任务上更稳定，适合作为主线实验。

```bash
python scripts/agentic_rl/train_agentic_rl.py \
  --algorithm ppo \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --lora-path outputs/qwen3_4b_instruct_sft_v1/checkpoint-3465 \
  --dataset-root data/mini-interact \
  --split-file data/mini-interact/splits_v1.json \
  --split train \
  --limit 80 \
  --num-epochs 1 \
  --max-steps 8 \
  --probe-max-new-tokens 128 \
  --finish-max-new-tokens 384 \
  --max-prompt-chars 1800 \
  --learning-rate 5e-6 \
  --ppo-clip-eps 0.2 \
  --ppo-update-epochs 1 \
  --rollout-batch-size 4 \
  --minibatch-size 1 \
  --kl-coef 0.02 \
  --normalize-advantage \
  --gradient-checkpointing \
  --output-dir outputs/qwen3_4b_instruct_agentic_rl_ppo \
  --logging-dir logs/qwen3_4b_instruct_agentic_rl_ppo
```

训练后评估：

```bash
python scripts/agentic_rl/evaluate_agentic_policy.py \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --lora-path outputs/qwen3_4b_instruct_agentic_rl_ppo \
  --dataset-root data/mini-interact \
  --split-file data/mini-interact/splits_v1.json \
  --split dev \
  --limit 30 \
  --max-steps 8 \
  --probe-max-new-tokens 128 \
  --finish-max-new-tokens 384 \
  --output-path eval_results/agentic_policy_ppo_dev/predictions_mini_interact.jsonl \
  --metrics-path eval_results/agentic_policy_ppo_dev/metrics_mini_interact.json
```

如果需要启用 value head + GAE，可以加：

```bash
--use-value-model \
--value-lr 1e-4 \
--value-coef 0.5 \
--gae-lambda 0.95
```

## 当前实验观察

当前实验显示，PPO 可以改善部分过程指标，例如降低非法动作率、提升平均 reward 或 SQL 可执行比例；但最终 `success_rate` 仍然较低。原因可能为：

- mini-interact 的最终成功判定严格，需要 `FINISH[sql]` 执行结果与 GT SQL 对齐。
- Qwen3-4B 对长 SQL、复杂 schema linking 和多步决策有能力瓶颈。
- 当前 reward 中中间动作奖励较容易获得，模型可能学会反复检索或 probe，而不是稳定完成最终提交。

整体来说，目前的项目还有较大提升空间，后续可以通过调整 reward、增加训练稳定性等方向进行改进。

## 后续改进方向

- 调整 reward shaping，降低过程奖励，提高 final success 权重。
- 对重复 `LOOKUP_KNOWLEDGE` / `RUN_SQL` 增加惩罚。
- 构造 oracle agent trajectory，先做 Agent SFT warm-start，再进行 PPO。
- 扩展到更大模型或多卡训练，提高长 SQL 和复杂 schema linking 能力。

## 参考资料

- BIRD: https://bird-bench.github.io/
- BIRD Mini-Dev: https://huggingface.co/datasets/birdsql/bird_mini_dev
- mini-interact: https://huggingface.co/datasets/birdsql/mini-interact
- Qwen3-4B-Instruct-2507: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- PEFT: https://huggingface.co/docs/peft
