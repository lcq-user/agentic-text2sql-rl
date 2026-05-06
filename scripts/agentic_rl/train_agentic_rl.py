#!/usr/bin/env python3

import argparse
import math
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from mini_interact_env import MiniInteractEnv
from run_mini_interact_rollout import build_prompt, select_max_new_tokens


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal Agentic RL trainer with REINFORCE/PPO.")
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
        help="Initial LoRA adapter path.",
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
        "--output-dir",
        type=str,
        default="/root/home/outputs/qwen3_4b_instruct_agentic_rl_v1",
        help="Directory to save RL checkpoints.",
    )
    parser.add_argument(
        "--logging-dir",
        type=str,
        default="/root/home/logs/qwen3_4b_instruct_agentic_rl_v1",
        help="Directory to save logs.",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help="Number of RL epochs over the selected task subset.",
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
        default=32,
        help="Number of tasks to use for training.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum environment steps per episode.",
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
        "--learning-rate",
        type=float,
        default=5e-6,
        help="RL learning rate.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        choices=["reinforce", "ppo"],
        help="RL update algorithm.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Weight decay.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup ratio for scheduler.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping norm.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Reward discount factor.",
    )
    parser.add_argument(
        "--ppo-clip-eps",
        type=float,
        default=0.2,
        help="PPO clipping epsilon.",
    )
    parser.add_argument(
        "--ppo-update-epochs",
        type=int,
        default=2,
        help="Number of PPO optimization passes over one sampled episode.",
    )
    parser.add_argument(
        "--normalize-advantage",
        action="store_true",
        help="Normalize advantages before policy update.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Sampling top-p.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Save adapter every N episodes.",
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=32,
        help="Number of episodes to collect before one policy update pass.",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=32,
        help="Number of step records per PPO minibatch.",
    )
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.02,
        help="Coefficient for old-policy KL penalty.",
    )
    parser.add_argument(
        "--value-coef",
        type=float,
        default=0.5,
        help="Coefficient for value loss.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda.",
    )
    parser.add_argument(
        "--value-lr",
        type=float,
        default=1e-4,
        help="Learning rate for the value head.",
    )
    parser.add_argument(
        "--use-value-model",
        action="store_true",
        help="Enable value head and GAE. Disabled by default to match the simpler PPO baseline.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for PPO updates.",
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=2500,
        help="Truncate RL prompt length in characters before tokenization.",
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_path, lora_path=""):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path, is_trainable=True)
    model.config.use_cache = False
    model.train()
    return tokenizer, model


class ValueHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)

    def forward(self, hidden_state):
        if hidden_state.dtype != self.proj.weight.dtype:
            hidden_state = hidden_state.to(self.proj.weight.dtype)
        return self.proj(hidden_state).squeeze(-1)


def maybe_truncate_prompt(prompt, max_prompt_chars):
    if max_prompt_chars <= 0 or len(prompt) <= max_prompt_chars:
        return prompt
    return prompt[:max_prompt_chars]


def sample_action_and_logprob(
    tokenizer, model, prompt, max_new_tokens, temperature, top_p, max_prompt_chars
):
    prompt = maybe_truncate_prompt(prompt, max_prompt_chars=max_prompt_chars)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
        )
    if was_training:
        model.train()

    full_ids = outputs.sequences[0]
    prompt_len = inputs.input_ids.shape[1]
    gen_ids = full_ids[prompt_len:]
    action_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    if len(outputs.scores) == 0:
        logprob = torch.tensor(0.0, device=model.device)
    else:
        token_logprobs = []
        for step_idx, scores in enumerate(outputs.scores):
            probs = torch.log_softmax(scores[0], dim=-1)
            token_id = gen_ids[step_idx]
            token_logprobs.append(probs[token_id])
        logprob = torch.stack(token_logprobs).sum()

    return action_text, logprob


def compute_action_logprob(tokenizer, model, prompt, action_text, max_prompt_chars):
    prompt = maybe_truncate_prompt(prompt, max_prompt_chars=max_prompt_chars)
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt_text + action_text
    full_inputs = tokenizer(full_text, return_tensors="pt").to(model.device)
    prompt_inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    prompt_len = prompt_inputs.input_ids.shape[1]

    outputs = model(**full_inputs)
    logits = outputs.logits[:, :-1, :]
    labels = full_inputs.input_ids[:, 1:]

    action_start = max(prompt_len - 1, 0)
    if action_start >= labels.shape[1]:
        return torch.tensor(0.0, device=model.device)

    action_logits = logits[:, action_start:, :]
    action_labels = labels[:, action_start:]
    token_logprobs = torch.log_softmax(action_logits, dim=-1).gather(
        -1, action_labels.unsqueeze(-1)
    ).squeeze(-1)
    return token_logprobs.sum()


def encode_prompt(tokenizer, model, prompt, max_prompt_chars):
    prompt = maybe_truncate_prompt(prompt, max_prompt_chars=max_prompt_chars)
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(prompt_text, return_tensors="pt").to(model.device)


def compute_prompt_value(tokenizer, model, value_head, prompt, max_prompt_chars):
    inputs = encode_prompt(tokenizer, model, prompt, max_prompt_chars)
    outputs = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = outputs.hidden_states[-1][:, -1, :]
    return value_head(hidden).squeeze(0)


def discounted_returns(rewards, gamma):
    returns = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    return list(reversed(returns))


def compute_gae(rewards, values, dones, gamma, gae_lambda):
    advantages = []
    gae = 0.0
    next_value = 0.0
    for idx in reversed(range(len(rewards))):
        mask = 0.0 if dones[idx] else 1.0
        delta = rewards[idx] + gamma * next_value * mask - values[idx]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages.append(gae)
        next_value = values[idx]
    advantages.reverse()
    returns = [adv + value for adv, value in zip(advantages, values)]
    return advantages, returns


def run_episode(env, tokenizer, model, value_head, instance_id, args):
    obs = env.reset(instance_id=instance_id)
    step_records = []
    rewards = []
    total_reward = 0.0
    success = False

    for step_idx in range(args.max_steps):
        prompt = build_prompt(obs)
        prompt = maybe_truncate_prompt(prompt, args.max_prompt_chars)
        value = None
        if value_head is not None:
            was_training = model.training
            model.eval()
            value_head.eval()
            with torch.no_grad():
                value = compute_prompt_value(
                    tokenizer=tokenizer,
                    model=model,
                    value_head=value_head,
                    prompt=prompt,
                    max_prompt_chars=args.max_prompt_chars,
                )
            if was_training:
                model.train()
                value_head.train()
        step_max_new_tokens = select_max_new_tokens(
            obs=obs,
            fallback_max_new_tokens=args.max_new_tokens,
            probe_max_new_tokens=args.probe_max_new_tokens,
            finish_max_new_tokens=args.finish_max_new_tokens,
        )
        action_text, logprob = sample_action_and_logprob(
            tokenizer=tokenizer,
            model=model,
            prompt=prompt,
            max_new_tokens=step_max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            max_prompt_chars=args.max_prompt_chars,
        )
        obs, reward, done, info = env.step(action_text)
        rewards.append(reward)
        total_reward += reward
        if info.get("success"):
            success = True
        step_records.append(
            {
                "prompt": prompt,
                "action": action_text,
                "max_new_tokens": step_max_new_tokens,
                "reward": reward,
                "old_logprob": logprob.detach().float().cpu(),
                "done": done,
                "info": info,
            }
        )
        if value is not None:
            step_records[-1]["old_value"] = float(value.detach().float().cpu().item())
        if done:
            break

    if value_head is not None:
        values = [record["old_value"] for record in step_records]
        dones = [record["done"] for record in step_records]
        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
        )
        for record, adv, ret in zip(step_records, advantages, returns):
            record["advantage"] = adv
            record["return"] = ret
    else:
        returns = discounted_returns(rewards, args.gamma)
        for record, ret in zip(step_records, returns):
            record["return"] = ret

    return {
        "instance_id": instance_id,
        "db_id": env.task.selected_database,
        "steps": step_records,
        "num_steps": len(step_records),
        "total_reward": total_reward,
        "success": success,
    }


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_step_buffer(episodes, normalize_advantage, device, use_value_model):
    buffer = []
    advantages = []
    for episode in episodes:
        episode_baseline = episode["baseline"]
        for step in episode["steps"]:
            advantage = step["advantage"] if use_value_model else step["return"] - episode_baseline
            buffer.append(
                {
                    "prompt": step["prompt"],
                    "action": step["action"],
                    "old_logprob": step["old_logprob"].detach(),
                    "return": step["return"],
                    "advantage": advantage,
                }
            )
            if use_value_model:
                buffer[-1]["old_value"] = step["old_value"]
            advantages.append(advantage)

    if normalize_advantage and buffer:
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
        adv_mean = adv_tensor.mean()
        adv_std = adv_tensor.std(unbiased=False).clamp_min(1e-6)
        normalized = ((adv_tensor - adv_mean) / adv_std).tolist()
        for item, norm_adv in zip(buffer, normalized):
            item["advantage"] = norm_adv

    return buffer


def update_policy_from_buffer(
    args, tokenizer, model, value_head, optimizer, scheduler, trainable_params, step_buffer
):
    if not step_buffer:
        return 0.0, 0.0, 0

    loss_values = []
    policy_loss_values = []
    value_loss_values = []
    kl_values = []
    num_updates = 0
    minibatch_size = max(args.minibatch_size, 1)

    for _ in range(1 if args.algorithm == "reinforce" else args.ppo_update_epochs):
        random.shuffle(step_buffer)
        for start in range(0, len(step_buffer), minibatch_size):
            minibatch = step_buffer[start : start + minibatch_size]
            step_losses = []
            step_kls = []
            for step in minibatch:
                new_logprob = compute_action_logprob(
                    tokenizer=tokenizer,
                    model=model,
                    prompt=step["prompt"],
                    action_text=step["action"],
                    max_prompt_chars=args.max_prompt_chars,
                )
                old_logprob = step["old_logprob"].to(model.device)
                adv_tensor = torch.tensor(
                    step["advantage"], dtype=torch.float32, device=model.device
                )
                return_tensor = torch.tensor(
                    step["return"], dtype=torch.float32, device=model.device
                )
                logratio = new_logprob - old_logprob
                ratio = torch.exp(logratio)
                approx_kl = (ratio - 1.0) - logratio
                value_pred = compute_prompt_value(
                    tokenizer=tokenizer,
                    model=model,
                    value_head=value_head,
                    prompt=step["prompt"],
                    max_prompt_chars=args.max_prompt_chars,
                ) if value_head is not None else None
                value_loss = (
                    0.5 * (value_pred - return_tensor).pow(2)
                    if value_pred is not None
                    else torch.tensor(0.0, device=model.device)
                )

                if args.algorithm == "ppo":
                    clipped_ratio = torch.clamp(
                        ratio, 1.0 - args.ppo_clip_eps, 1.0 + args.ppo_clip_eps
                    )
                    policy_loss = -torch.min(ratio * adv_tensor, clipped_ratio * adv_tensor)
                else:
                    policy_loss = -new_logprob * adv_tensor

                step_losses.append(
                    policy_loss
                    + args.kl_coef * approx_kl
                    + (args.value_coef * value_loss if value_head is not None else 0.0)
                )
                step_kls.append(approx_kl.detach())
                policy_loss_values.append(float(policy_loss.detach().cpu().item()))
                value_loss_values.append(float(value_loss.detach().cpu().item()))

            if step_losses:
                loss = torch.stack(step_losses).mean()
                approx_kl_value = torch.stack(step_kls).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()
                loss_values.append(float(loss.detach().cpu().item()))
                kl_values.append(float(approx_kl_value.cpu().item()))
                num_updates += 1

    if num_updates > 0:
        scheduler.step()

    avg_loss = sum(loss_values) / max(len(loss_values), 1)
    avg_policy_loss = sum(policy_loss_values) / max(len(policy_loss_values), 1)
    avg_value_loss = sum(value_loss_values) / max(len(value_loss_values), 1)
    avg_kl = sum(kl_values) / max(len(kl_values), 1)
    return avg_loss, avg_policy_loss, avg_value_loss, avg_kl, num_updates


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
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    logging_dir = Path(args.logging_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_path, args.lora_path)
    value_head = None
    if args.use_value_model:
        hidden_size = getattr(model.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Model config does not expose hidden_size for the value head.")
        model_dtype = next(model.parameters()).dtype
        value_head = ValueHead(hidden_size).to(device=model.device, dtype=model_dtype)
        value_head.train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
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

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    value_params = list(value_head.parameters()) if value_head is not None else []
    optimizer_groups = [{"params": trainable_params, "lr": args.learning_rate}]
    if value_params:
        optimizer_groups.append({"params": value_params, "lr": args.value_lr})
    optimizer = AdamW(optimizer_groups, weight_decay=args.weight_decay)
    episodes_per_epoch = len(tasks)
    total_episodes = max(episodes_per_epoch * args.num_epochs, 1)
    updates_per_epoch = max(math.ceil(max(episodes_per_epoch, 1) / max(args.rollout_batch_size, 1)), 1)
    total_policy_updates = max(updates_per_epoch * args.num_epochs, 1)
    warmup_steps = max(int(total_policy_updates * args.warmup_ratio), 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_policy_updates,
    )

    baseline = 0.0
    baseline_momentum = 0.9
    log_history = []
    global_episode = 0

    for epoch in range(args.num_epochs):
        epoch_tasks = list(tasks)
        random.shuffle(epoch_tasks)
        progress = tqdm(epoch_tasks, desc=f"RL epoch {epoch + 1}", unit="episode")
        rollout_buffer = []
        for task in progress:
            global_episode += 1
            episode_baseline = baseline
            episode = run_episode(env, tokenizer, model, value_head, task.instance_id, args)
            episode["baseline"] = episode_baseline
            rollout_buffer.append(episode)

            episode_return = episode["total_reward"]
            baseline = baseline_momentum * baseline + (1 - baseline_momentum) * episode_return
            advantage = episode_return - episode_baseline

            log_item = {
                "episode": global_episode,
                "epoch": epoch + 1,
                "instance_id": episode["instance_id"],
                "db_id": episode["db_id"],
                "num_steps": episode["num_steps"],
                "total_reward": episode_return,
                "success": episode["success"],
                "baseline": baseline,
                "advantage": advantage,
                "loss": None,
                "policy_loss": None,
                "value_loss": None,
                "approx_kl": None,
                "num_policy_updates": 0,
                "algorithm": args.algorithm,
                "lr": scheduler.get_last_lr()[0],
            }
            log_history.append(log_item)
            progress.set_postfix(
                reward=f"{episode_return:.3f}",
                success=int(episode["success"]),
                buffered=len(rollout_buffer),
            )

            should_update = (
                len(rollout_buffer) >= args.rollout_batch_size
                or global_episode == total_episodes
                or task is epoch_tasks[-1]
            )
            if not should_update:
                continue

            step_buffer = build_step_buffer(
                episodes=rollout_buffer,
                normalize_advantage=args.normalize_advantage,
                device=model.device,
                use_value_model=args.use_value_model,
            )
            (
                loss_value,
                policy_loss_value,
                value_loss_value,
                approx_kl_value,
                num_updates,
            ) = update_policy_from_buffer(
                args=args,
                tokenizer=tokenizer,
                model=model,
                value_head=value_head,
                optimizer=optimizer,
                scheduler=scheduler,
                trainable_params=trainable_params + value_params,
                step_buffer=step_buffer,
            )

            for item in log_history[-len(rollout_buffer) :]:
                item["loss"] = loss_value
                item["policy_loss"] = policy_loss_value
                item["value_loss"] = value_loss_value
                item["approx_kl"] = approx_kl_value
                item["num_policy_updates"] = num_updates
                item["lr"] = scheduler.get_last_lr()[0]

            rollout_buffer = []

            if global_episode % args.save_every == 0:
                ckpt_dir = output_dir / f"episode-{global_episode}"
                model.save_pretrained(ckpt_dir)
                if value_head is not None:
                    torch.save(value_head.state_dict(), ckpt_dir / "value_head.pt")
                tokenizer.save_pretrained(ckpt_dir)
                save_json(logging_dir / f"log_history_until_{global_episode}.json", log_history)

    model.save_pretrained(output_dir)
    if value_head is not None:
        torch.save(value_head.state_dict(), output_dir / "value_head.pt")
    tokenizer.save_pretrained(output_dir)
    save_json(logging_dir / "log_history.json", log_history)

    num_success = sum(int(item["success"]) for item in log_history)
    avg_reward = sum(item["total_reward"] for item in log_history) / max(len(log_history), 1)
    summary = {
        "num_episodes": len(log_history),
        "success_rate": num_success / max(len(log_history), 1),
        "avg_reward": avg_reward,
        "output_dir": str(output_dir),
        "logging_dir": str(logging_dir),
    }
    save_json(logging_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
