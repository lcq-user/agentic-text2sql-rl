#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA SFT training for BIRD train set.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/root/autodl-tmp/Qwen3-4B-Instruct-2507",
        help="Local model path or Hugging Face model id.",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="/root/home/data/bird23-train-filtered/train/train.json",
        help="Path to BIRD training samples.",
    )
    parser.add_argument(
        "--tables-json",
        type=str,
        default="/root/home/data/bird23-train-filtered/train/train_tables.json",
        help="Path to BIRD schema metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/root/home/outputs/qwen3_4b_instruct_sft_v4",
        help="Where to save LoRA checkpoints.",
    )
    parser.add_argument(
        "--logging-dir",
        type=str,
        default="/root/home/logs/qwen3_4b_instruct_sft_v4",
        help="Where to save training logs.",
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N samples.")
    return parser.parse_args()


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def build_schema_text(table_schema):
    table_names = table_schema["table_names_original"]
    column_names = table_schema["column_names_original"]
    column_types = table_schema["column_types"]
    primary_keys = table_schema["primary_keys"]
    foreign_keys = table_schema["foreign_keys"]

    table_to_columns = {idx: [] for idx in range(len(table_names))}
    for col_idx, (table_idx, col_name) in enumerate(column_names):
        if table_idx == -1:
            continue
        col_type = column_types[col_idx]
        table_to_columns[table_idx].append((col_name, col_type, col_idx))

    pk_indices = set()
    for pk in primary_keys:
        if isinstance(pk, list):
            pk_indices.update(pk)
        else:
            pk_indices.add(pk)

    fk_pairs = []
    for src_idx, dst_idx in foreign_keys:
        src_table_idx, src_col = column_names[src_idx]
        dst_table_idx, dst_col = column_names[dst_idx]
        fk_pairs.append(
            f"{table_names[src_table_idx]}.{src_col} -> {table_names[dst_table_idx]}.{dst_col}"
        )

    schema_lines = []
    for table_idx, table_name in enumerate(table_names):
        col_parts = []
        for col_name, col_type, col_idx in table_to_columns[table_idx]:
            suffix = " PRIMARY KEY" if col_idx in pk_indices else ""
            col_parts.append(f"{col_name} {col_type}{suffix}")
        schema_lines.append(f"{table_name}({', '.join(col_parts)})")

    if fk_pairs:
        schema_lines.append("Foreign keys:")
        schema_lines.extend(fk_pairs)

    return "\n".join(schema_lines)


def build_prompt(question, evidence, schema_text):
    evidence_text = evidence.strip() if evidence else "None"
    return (
        "You are a text-to-SQL model.\n"
        "Return exactly one valid SQLite SQL query.\n"
        "Output SQL only.\n"
        "Do not output any explanation, markdown, comments, or code fences.\n"
        "Use SQLite syntax only.\n"
        "Use the database schema to resolve joins, column meanings, and value constraints.\n"
        "If date extraction is needed, prefer SQLite-compatible functions such as STRFTIME.\n\n"
        f"Database schema:\n{schema_text}\n\n"
        f"Question: {question}\n"
        f"Evidence: {evidence_text}\n\n"
        "SQL:"
    )


def prepare_examples(train_samples, table_schemas):
    schema_map = {item["db_id"]: item for item in table_schemas}
    processed = []
    for sample in train_samples:
        schema_text = build_schema_text(schema_map[sample["db_id"]])
        prompt = build_prompt(sample["question"], sample.get("evidence", ""), schema_text)
        processed.append(
            {
                "prompt": prompt,
                "response": sample["SQL"].strip() + ";",
            }
        )
    return processed


def tokenize_example(example, tokenizer, max_length):
    messages = [
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["response"]},
    ]
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    user_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    user_tokens = tokenizer(
        user_text,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    input_ids = full_tokens["input_ids"]
    attention_mask = full_tokens["attention_mask"]
    prompt_len = len(user_tokens["input_ids"])

    labels = input_ids.copy()
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def collate_fn(features):
    max_len = max(len(x["input_ids"]) for x in features)
    input_ids = []
    attention_mask = []
    labels = []

    for feature in features:
        pad_len = max_len - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [0] * pad_len)
        attention_mask.append(feature["attention_mask"] + [0] * pad_len)
        labels.append(feature["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    train_samples = load_data(args.train_file)
    table_schemas = load_data(args.tables_json)
    if args.limit > 0:
        train_samples = train_samples[: args.limit]

    processed = prepare_examples(train_samples, table_schemas)
    dataset = Dataset.from_list(processed)
    if args.val_ratio > 0 and len(dataset) > 1:
        dataset_split = dataset.train_test_split(test_size=args.val_ratio, seed=args.seed)
        train_dataset = dataset_split["train"]
        eval_dataset = dataset_split["test"]
    else:
        train_dataset = dataset
        eval_dataset = None

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = train_dataset.map(
        lambda x: tokenize_example(x, tokenizer, args.max_length),
        remove_columns=train_dataset.column_names,
    )
    if eval_dataset is not None:
        eval_dataset = eval_dataset.map(
            lambda x: tokenize_example(x, tokenizer, args.max_length),
            remove_columns=eval_dataset.column_names,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logging_dir = Path(args.logging_dir)
    logging_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=str(logging_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=2,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=False,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
        greater_is_better=False if eval_dataset is not None else None,
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
    )

    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    log_history_path = logging_dir / "log_history.json"
    with log_history_path.open("w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=2)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
