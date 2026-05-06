#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_interact_env import MiniInteractEnv
from run_mini_interact_rollout import build_prompt, select_max_new_tokens


def parse_args():
    parser = argparse.ArgumentParser(description="Collect batch rollouts on mini-interact.")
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
        default="train",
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
        default=10,
        help="Number of tasks to run.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum steps per task.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Fallback generation length.",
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
        default="/root/home/eval_results/mini_interact_rollouts.jsonl",
        help="Where to save rollout trajectories.",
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
                "history_tail": obs["history"][-1] if obs["history"] else None,
            }
        )
        if done:
            break

    return {
        "instance_id": instance_id,
        "db_id": env.task.selected_database,
        "num_steps": len(trace),
        "total_reward": total_reward,
        "success": success,
        "trace": trace,
    }


def select_tasks(dataset, start_index, limit, split_file="", split="train"):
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
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success_count = 0
    reward_sum = 0.0
    with output_path.open("w", encoding="utf-8") as f:
        for task in tqdm(tasks, desc="Collecting rollouts", unit="task"):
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
            success_count += int(episode["success"])
            reward_sum += episode["total_reward"]
            f.write(json.dumps(episode, ensure_ascii=False) + "\n")
            f.flush()

    total = len(tasks) if tasks else 1
    summary = {
        "num_tasks": len(tasks),
        "success_rate": success_count / total,
        "avg_reward": reward_sum / total,
        "output_path": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
