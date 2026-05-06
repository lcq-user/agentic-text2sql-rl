# BIRD-SQL 数据集系列介绍

## 1. BIRD-RL: Agentic RL for SQL 训练生态
*   **定位**：专为 Agentic RL 任务设计的训练资源，包含模型与环境。
*   **核心资源**：
    *   **模型**：BIRD-Talon-7b/14b、BIRD-Zeno-7b 等经过 RL 强化训练的模型。
    *   **环境/数据**：[six-gym-sqlite](https://huggingface.co/datasets/birdsql/six-gym-sqlite) 训练环境。
*   **适用场景**：Agentic RL 模型训练与算法研究。

## 2. LiveSQLBench: 动态 SQL 评测基座
*   **定位**：高质量、动态且无污染的单轮 Text-to-SQL 评测基线。
*   **特点**：覆盖 BI（商业智能）和 CRUD（增删改查）等真实场景，支持自动化评测。
*   **关联**：作为 BIRD-Interact 的底层基座，提供原始无歧义的查询任务。
*   **资源**：[livesqlbench-base-lite](https://huggingface.co/datasets/birdsql/livesqlbench-base-lite)。

## 3. BIRD-SQL: 经典训练与开发集
*   **定位**：标准的 Text-to-SQL 训练与 SFT 数据源集。
*   **核心资源**：[bird23-train-filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered)。
*   **说明**：从原始训练集中筛选出的高质量子集（6,601 / 9,428 条），常用于 SFT 阶段，使模型获得基础的 SQL 编写能力。

## 4. BIRD-Interact: 交互式 Agent 任务
*   **定位**：多轮、交互式 Agent 型 Text-to-SQL 任务。
*   **组成**：包含 mini-interact (轻量版)、bird-interact-lite/full 以及 usersim-guard-v1.5。
*   **特点**：基于 LiveSQLBench 改造，引入了歧义性描述和动态交互逻辑。
*   **资源**：[mini-interact](https://huggingface.co/datasets/birdsql/mini-interact)。

## 5. BIRD-Critic: SQL Debugging 与修复
*   **定位**：SQL 纠错与调试评测基准。
*   **特点**：首个 SQL Debugging 基准，侧重于 LLM 修复真实数据库应用中问题的能力。
*   **覆盖范围**：涵盖 Query、Management、Personalization 等 500 个任务（SQLite 版）。
*   **资源**：[bird-critic-1.0-sqlite](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite)。
