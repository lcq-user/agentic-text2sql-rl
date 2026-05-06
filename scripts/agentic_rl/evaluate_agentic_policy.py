#!/usr/bin/env python3

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from mini_interact_env import MiniInteractEnv
from run_mini_interact_rollout import build_prompt, select_max_new_tokens


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an agentic policy on mini-interact.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/root/autodl-tmp/Qwen3-4B-Instruct-2507",
        help="Base model path.",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default="/root/home/outputs/qwen3_4b_instruct_bird_lora/checkpoint-3465",
        help="Optional LoRA adapter path.",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/root/home/data/mini-interact",
        help="mini-interact root directory.",
    )
    parser.add_argument(
        "--split-file",
        type=str,
        default="",
        help="Optional split json path. If provided, tasks are selected from this split.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "dev", "test"],
        help="Which split to use when --split-file is provided.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start task index.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of tasks to evaluate.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum environment steps per task.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Fallback generation length per action.",
    )
    parser.add_argument(
        "--probe-max-new-tokens",
        type=int,
        default=128,
        help="Generation length for early probing steps.",
    )
    parser.add_argument(
        "--finish-max-new-tokens",
        type=int,
        default=384,
        help="Generation length when the agent should start finishing.",
    )
    parser.add_argument(
        "--sql-timeout",
        type=float,
        default=10.0,
        help="SQL timeout seconds.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/root/home/eval_results/agentic_policy_eval/predictions_mini_interact.jsonl",
        help="Where to save per-episode trajectories.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="/root/home/eval_results/agentic_policy_eval/metrics_mini_interact.json",
        help="Where to save aggregated metrics.",
    )
    return parser.parse_args()


def load_model(model_path, lora_path=""):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    return tokenizer, model


def generate_action(tokenizer, model, prompt, max_new_tokens):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    gen_ids = output_ids[0][len(inputs.input_ids[0]) :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def run_episode(
    env,
    tokenizer,
    model,
    instance_id,
    max_steps,
    max_new_tokens,
    probe_max_new_tokens,
    finish_max_new_tokens,
):
    obs = env.reset(instance_id=instance_id)
    trace = []
    total_reward = 0.0
    success = False
    invalid_actions = 0
    sql_actions = 0
    sql_exec_successes = 0
    knowledge_actions = 0
    knowledge_hits = 0
    finish_actions = 0

    for step_idx in range(max_steps):
        prompt = build_prompt(obs)
        step_max_new_tokens = select_max_new_tokens(
            obs=obs,
            fallback_max_new_tokens=max_new_tokens,
            probe_max_new_tokens=probe_max_new_tokens,
            finish_max_new_tokens=finish_max_new_tokens,
        )
        action = generate_action(tokenizer, model, prompt, step_max_new_tokens)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        history_tail = obs["history"][-1] if obs["history"] else None
        action_name = history_tail["action"] if history_tail else "UNKNOWN"

        if action_name == "INVALID":
            invalid_actions += 1
        if action_name == "LOOKUP_KNOWLEDGE":
            knowledge_actions += 1
            observation = history_tail.get("observation", "") if history_tail else ""
            if observation and observation != "No matching knowledge found.":
                knowledge_hits += 1
        if action_name in {"RUN_SQL", "FINISH"}:
            sql_actions += 1
            if info.get("sql_ok"):
                sql_exec_successes += 1
        if action_name == "FINISH":
            finish_actions += 1
        if info.get("success"):
            success = True

        trace.append(
            {
                "step": step_idx + 1,
                "action": action,
                "max_new_tokens": step_max_new_tokens,
                "reward": reward,
                "done": done,
                "info": info,
                "history_tail": history_tail,
            }
        )
        if done:
            break

    return {
        "instance_id": instance_id,
        "db_id": env.task.selected_database,
        "category": env.task.category,
        "num_steps": len(trace),
        "total_reward": total_reward,
        "success": success,
        "invalid_actions": invalid_actions,
        "sql_actions": sql_actions,
        "sql_exec_successes": sql_exec_successes,
        "knowledge_actions": knowledge_actions,
        "knowledge_hits": knowledge_hits,
        "finish_actions": finish_actions,
        "trace": trace,
    }


def select_tasks(dataset, start_index, limit, split_file="", split="test"):
    if split_file:
        with Path(split_file).open("r", encoding="utf-8") as f:
            split_data = json.load(f)
        allowed_ids = split_data[split]
        id_set = set(allowed_ids)
        ordered_tasks = [task for task in dataset.tasks if task.instance_id in id_set]
        ordered_tasks.sort(key=lambda task: allowed_ids.index(task.instance_id))
        ordered_tasks = ordered_tasks[start_index:]
        if limit > 0:
            return ordered_tasks[:limit]
        return ordered_tasks

    return dataset.tasks[start_index : start_index + limit]


def main():
    args = parse_args()
    tokenizer, model = load_model(args.model_path, args.lora_path)
    env = MiniInteractEnv(
        dataset_root=args.dataset_root,
        sql_timeout=args.sql_timeout,
        max_steps=args.max_steps,
    )
    tasks = select_tasks(
        dataset=env.dataset,
        start_index=args.start_index,
        limit=args.limit,
        split_file=args.split_file,
        split=args.split,
    )

    output_path = Path(args.output_path)
    metrics_path = Path(args.metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    total_reward = 0.0
    total_steps = 0
    total_success = 0
    total_invalid_actions = 0
    total_sql_actions = 0
    total_sql_exec_successes = 0
    total_knowledge_actions = 0
    total_knowledge_hits = 0
    total_finish_actions = 0
    db_counter = Counter()

    with output_path.open("w", encoding="utf-8") as f:
        progress = tqdm(tasks, desc="Evaluating agentic policy", unit="task")
        for task in progress:
            episode = run_episode(
                env=env,
                tokenizer=tokenizer,
                model=model,
                instance_id=task.instance_id,
                max_steps=args.max_steps,
                max_new_tokens=args.max_new_tokens,
                probe_max_new_tokens=args.probe_max_new_tokens,
                finish_max_new_tokens=args.finish_max_new_tokens,
            )
            total_reward += episode["total_reward"]
            total_steps += episode["num_steps"]
            total_success += int(episode["success"])
            total_invalid_actions += episode["invalid_actions"]
            total_sql_actions += episode["sql_actions"]
            total_sql_exec_successes += episode["sql_exec_successes"]
            total_knowledge_actions += episode["knowledge_actions"]
            total_knowledge_hits += episode["knowledge_hits"]
            total_finish_actions += episode["finish_actions"]
            db_counter[episode["db_id"]] += 1

            f.write(json.dumps(episode, ensure_ascii=False) + "\n")
            f.flush()

            denom_tasks = max(sum(db_counter.values()), 1)
            progress.set_postfix(
                success=f"{total_success / denom_tasks:.3f}",
                reward=f"{total_reward / denom_tasks:.3f}",
            )

    num_tasks = len(tasks)
    metrics = {
        "num_tasks": num_tasks,
        "success_rate": total_success / max(num_tasks, 1),
        "avg_reward": total_reward / max(num_tasks, 1),
        "avg_steps": total_steps / max(num_tasks, 1),
        "invalid_action_rate": total_invalid_actions / max(total_steps, 1),
        "finish_rate": total_finish_actions / max(num_tasks, 1),
        "sql_exec_success_rate": total_sql_exec_successes / max(total_sql_actions, 1),
        "knowledge_hit_rate": total_knowledge_hits / max(total_knowledge_actions, 1),
        "num_sql_actions": total_sql_actions,
        "num_knowledge_actions": total_knowledge_actions,
        "db_counts": dict(db_counter),
        "output_path": str(output_path),
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Predictions written to: {output_path}")
    print(f"Metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
