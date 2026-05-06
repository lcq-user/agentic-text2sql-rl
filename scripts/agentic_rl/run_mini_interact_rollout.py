#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_interact_env import MiniInteractEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Run a minimal mini-interact closed-loop rollout.")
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
        "--instance-id",
        type=str,
        default="alien_1",
        help="Task instance_id to run.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum environment steps.",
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
        default="/root/home/eval_results/mini_interact_rollout_alien_1.json",
        help="Where to save the rollout trace.",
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


def build_prompt(obs):
    column_items = list(obs["column_meanings"].items())[:8]
    column_lines = [f"- {k}: {v}" for k, v in column_items]
    knowledge_lines = []
    for item in obs["target_knowledge"][:4]:
        knowledge_lines.append(
            f"- id={item['id']} | {item.get('knowledge', '')}: {item.get('definition', '')}"
        )

    history_lines = []
    for item in obs["history"][-3:]:
        history_lines.append(
            f"{item['action']}: {item['content']}\nOBSERVATION: {item['observation']}"
        )

    history_block = "\n\n".join(history_lines) if history_lines else "None"
    knowledge_block = "\n".join(knowledge_lines) if knowledge_lines else "None"
    column_block = "\n".join(column_lines) if column_lines else "None"
    remaining_steps = max(obs["max_steps"] - obs["step_count"], 0)

    return (
        "You are an interactive text-to-SQL agent.\n"
        "Choose exactly one next action.\n"
        "You must output exactly one line in one of these formats:\n"
        "ASK_USER[question]\n"
        "LOOKUP_KNOWLEDGE[term]\n"
        "RUN_SQL[sql]\n"
        "FINISH[sql]\n"
        "Do not output explanations.\n"
        "Do not output markdown.\n"
        "Do not output a prefix like Action:.\n"
        "Do not output anything before or after the action.\n"
        "The first character of your output must be A, L, R, or F.\n"
        "If you choose ASK_USER, LOOKUP_KNOWLEDGE, RUN_SQL, or FINISH, you must use square brackets.\n"
        "Do not use curly braces.\n"
        "Do not write RUN_SQLSELECT, RUN_SQL;, FINISHSELECT, or LOOKUP_KNOWLEDGE{...}.\n"
        "Prefer LOOKUP_KNOWLEDGE before writing SQL when a metric or business term is unclear.\n"
        "LOOKUP_KNOWLEDGE should contain a short term, not a full sentence.\n"
        "Prefer short probing SQL in RUN_SQL.\n"
        "RUN_SQL should usually be a compact query that checks one hypothesis, one join path, or one aggregation.\n"
        "Avoid very long SQL in RUN_SQL.\n"
        "Use FINISH only for the final SQL, which may be longer than RUN_SQL if needed.\n"
        "Use RUN_SQL only for intermediate probing queries.\n"
        "Use FINISH only when you are ready to submit the final SQL.\n"
        "If a RUN_SQL query executes successfully and gives a useful result preview, prefer FINISH instead of repeating similar probes.\n"
        "Avoid repeating the same LOOKUP_KNOWLEDGE or RUN_SQL action more than once unless the previous result clearly suggests a correction.\n"
        "If there are 2 or fewer steps remaining, prefer FINISH over more probing.\n\n"
        "Examples:\n"
        "LOOKUP_KNOWLEDGE[SNQI]\n"
        "RUN_SQL[SELECT col FROM table LIMIT 5;]\n"
        "FINISH[SELECT ...;]\n\n"
        f"Database: {obs['db_id']}\n\n"
        f"Remaining steps: {remaining_steps}\n\n"
        f"User request:\n{obs['amb_user_query']}\n\n"
        f"Schema:\n{obs['schema_text'][:2500]}\n\n"
        f"Column meaning hints:\n{column_block}\n\n"
        f"Reference knowledge targets:\n{knowledge_block}\n\n"
        f"History:\n{history_block}\n\n"
        "Next action:"
    )


def select_max_new_tokens(obs, fallback_max_new_tokens, probe_max_new_tokens, finish_max_new_tokens):
    remaining_steps = max(obs["max_steps"] - obs["step_count"], 0)
    if remaining_steps <= 3:
        return finish_max_new_tokens
    return probe_max_new_tokens or fallback_max_new_tokens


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


def main():
    args = parse_args()
    tokenizer, model = load_model(args.model_path, args.lora_path)
    env = MiniInteractEnv(
        dataset_root=args.dataset_root,
        sql_timeout=args.sql_timeout,
        max_steps=args.max_steps,
    )
    obs = env.reset(instance_id=args.instance_id)
    trace = []
    total_reward = 0.0

    for step_idx in range(args.max_steps):
        prompt = build_prompt(obs)
        step_max_new_tokens = select_max_new_tokens(
            obs=obs,
            fallback_max_new_tokens=args.max_new_tokens,
            probe_max_new_tokens=args.probe_max_new_tokens,
            finish_max_new_tokens=args.finish_max_new_tokens,
        )
        action = generate_action(tokenizer, model, prompt, step_max_new_tokens)
        obs, reward, done, info = env.step(action)
        total_reward += reward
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

    result = {
        "instance_id": args.instance_id,
        "total_reward": total_reward,
        "num_steps": len(trace),
        "final_done": env.done,
        "trace": trace,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Rollout written to: {output_path}")


if __name__ == "__main__":
    main()
