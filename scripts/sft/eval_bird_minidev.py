#!/usr/bin/env python3

import argparse
import csv
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal BIRD Mini-Dev SQLite evaluator.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/root/autodl-tmp/Qwen3-4B-Instruct-2507",
        help="Local model path or Hugging Face model id.",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default="",
        help="Optional LoRA adapter path. If provided, load adapter on top of base model.",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/root/home/data/bird_mini_dev/minidev/MINIDEV",
        help="Path to the extracted MINIDEV directory.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/root/home/eval_results/predictions_mini_dev_sqlite.jsonl",
        help="Where to write predictions.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="/root/home/eval_results/metrics_mini_dev_sqlite.json",
        help="Where to write aggregated metrics as JSON.",
    )
    parser.add_argument(
        "--from-predictions",
        type=str,
        default="",
        help="If provided, skip generation and aggregate metrics from an existing predictions jsonl file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only evaluate the first N examples. Use 0 for all examples.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max tokens for generation.",
    )
    parser.add_argument(
        "--sql-timeout",
        type=float,
        default=10.0,
        help="Per-SQL execution timeout in seconds.",
    )
    return parser.parse_args()


def load_examples(dataset_root):
    data_path = Path(dataset_root) / "mini_dev_sqlite.json"
    with data_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_table_schemas(dataset_root):
    schema_path = Path(dataset_root) / "dev_tables.json"
    with schema_path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    return {item["db_id"]: item for item in items}


def build_db_path(dataset_root, db_id):
    return Path(dataset_root) / "dev_databases" / db_id / f"{db_id}.sqlite"


def build_description_dir(dataset_root, db_id):
    return Path(dataset_root) / "dev_databases" / db_id / "database_description"


def fetch_schema_text(table_schema):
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


def load_csv_descriptions(description_dir):
    table_notes = {}
    if not description_dir.exists():
        return table_notes

    for csv_path in sorted(description_dir.glob("*.csv")):
        table_name = csv_path.stem
        notes = []
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    original_name = (row.get("original_column_name") or "").strip()
                    alias_name = (row.get("column_name") or "").strip()
                    column_desc = (row.get("column_description") or "").strip()
                    value_desc = (row.get("value_description") or "").strip()

                    parts = [original_name]
                    if alias_name and alias_name != original_name:
                        parts.append(f"alias={alias_name}")
                    if column_desc:
                        parts.append(f"desc={column_desc}")
                    if value_desc:
                        parts.append(f"values={value_desc}")

                    note = " | ".join(part for part in parts if part)
                    if note:
                        notes.append(note)
        except Exception:
            continue

        if notes:
            table_notes[table_name] = notes

    return table_notes


def build_description_text(table_notes):
    if not table_notes:
        return ""

    lines = ["Column descriptions:"]
    for table_name in sorted(table_notes):
        lines.append(f"{table_name}:")
        for note in table_notes[table_name]:
            lines.append(f"- {note}")
    return "\n".join(lines)


def build_prompt(example, schema_text, description_text):
    evidence = example.get("evidence", "").strip() or "None"
    description_block = f"{description_text}\n\n" if description_text else ""
    return (
        "You are a text-to-SQL model.\n"
        "Return exactly one valid SQLite SQL query.\n"
        "Output SQL only.\n"
        "Do not output any explanation, markdown, comments, or code fences.\n"
        "Use SQLite syntax only.\n"
        "Use the database schema and column descriptions to resolve joins, column meanings, and value constraints.\n"
        "If date extraction is needed, prefer SQLite-compatible functions such as STRFTIME.\n\n"
        f"Database schema:\n{schema_text}\n\n"
        f"{description_block}"
        f"Question: {example['question']}\n"
        f"Evidence: {evidence}\n\n"
        "SQL:"
    )


def extract_sql(text):
    text = text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            candidate = part.strip()
            if candidate and "select" in candidate.lower():
                text = candidate
                break
    text = re.sub(r"^sql\s*", "", text, flags=re.IGNORECASE)
    text = text.split(";")[0].strip()
    return text + ";"


def normalize_sql(sql):
    sql = sql.strip().rstrip(";")
    sql = sql.lower()
    sql = re.sub(r"\s+", " ", sql)
    sql = re.sub(r"\s*,\s*", ", ", sql)
    sql = re.sub(r"\(\s+", "(", sql)
    sql = re.sub(r"\s+\)", ")", sql)
    return sql


def normalize_value(value):
    if isinstance(value, float):
        return round(value, 6)
    return value


def normalize_rows(rows):
    return [tuple(normalize_value(v) for v in row) for row in rows]


def unordered_match(pred_rows, gold_rows):
    return Counter(map(repr, pred_rows)) == Counter(map(repr, gold_rows))


def table_cell_counter(rows):
    counter = Counter()
    for row in rows:
        counter.update(repr(v) for v in row)
    return counter


def soft_f1_score(pred_rows, gold_rows):
    if pred_rows is None:
        return 0.0
    if not pred_rows and not gold_rows:
        return 1.0

    pred_counter = table_cell_counter(pred_rows)
    gold_counter = table_cell_counter(gold_rows)
    tp = sum((pred_counter & gold_counter).values())
    fp = sum((pred_counter - gold_counter).values())
    fn = sum((gold_counter - pred_counter).values())

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def classify_error(error_message):
    if not error_message:
        return None

    error_lower = error_message.lower()
    if "no such function" in error_lower:
        return "missing_function"
    if "no such column" in error_lower:
        return "missing_column"
    if "syntax error" in error_lower or error_lower.startswith("near "):
        return "syntax_error"
    if "misuse of aggregate function" in error_lower:
        return "aggregate_error"
    if "ambiguous column name" in error_lower:
        return "ambiguous_column"
    if "datatype mismatch" in error_lower:
        return "datatype_mismatch"
    if "interrupted" in error_lower:
        return "sql_timeout"
    return "other_sql_error"


def execute_sql(db_path, sql, timeout_seconds):
    conn = sqlite3.connect(db_path, timeout=timeout_seconds)
    try:
        cursor = conn.cursor()
        deadline_ms = int(max(timeout_seconds, 0.001) * 1000)
        cursor.execute(f"PRAGMA busy_timeout = {deadline_ms}")
        start_time = time.monotonic()

        def progress_handler():
            if time.monotonic() - start_time > timeout_seconds:
                return 1
            return 0

        conn.set_progress_handler(progress_handler, 10000)
        rows = cursor.execute(sql).fetchall()
        return {"ok": True, "rows": normalize_rows(rows), "error": None}
    except Exception as exc:
        return {"ok": False, "rows": None, "error": str(exc)}
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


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


def generate_sql(tokenizer, model, prompt, max_new_tokens):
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
    prediction = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return extract_sql(prediction)


def aggregate_predictions(predictions_path, metrics_path):
    exact_match_count = 0
    exec_match_count = 0
    exec_success_count = 0
    soft_f1_total = 0.0
    diff_stats = defaultdict(lambda: {"count": 0, "exact": 0, "exec": 0, "soft_f1": 0.0})
    error_type_counter = Counter()
    raw_error_counter = Counter()
    num_examples = 0
    total_wall_time_seconds = 0.0

    with Path(predictions_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            num_examples += 1
            exact_match = bool(record.get("exact_match", False))
            exec_match = bool(record.get("exec_match", False))
            exec_success = bool(record.get("exec_success", False))
            soft_f1 = float(record.get("soft_f1", 0.0) or 0.0)
            difficulty = record.get("difficulty", "unknown")
            error_type = record.get("error_type")
            pred_error = record.get("pred_error")
            timing = record.get("timing", {})

            exact_match_count += int(exact_match)
            exec_match_count += int(exec_match)
            exec_success_count += int(exec_success)
            soft_f1_total += soft_f1
            total_wall_time_seconds += float(timing.get("sample_seconds", 0.0) or 0.0)

            diff_stats[difficulty]["count"] += 1
            diff_stats[difficulty]["exact"] += int(exact_match)
            diff_stats[difficulty]["exec"] += int(exec_match)
            diff_stats[difficulty]["soft_f1"] += soft_f1

            if error_type:
                error_type_counter[error_type] += 1
            if pred_error:
                raw_error_counter[str(pred_error).split("\n")[0]] += 1

    total = num_examples if num_examples else 1
    metrics = {
        "num_examples": num_examples,
        "exact_match": exact_match_count / total,
        "execution_match": exec_match_count / total,
        "soft_f1": soft_f1_total / total,
        "execution_success": exec_success_count / total,
        "total_wall_time_seconds": total_wall_time_seconds,
        "by_difficulty": {},
        "error_type_counts": dict(error_type_counter),
        "top_raw_errors": [
            {"message": message, "count": count}
            for message, count in raw_error_counter.most_common(20)
        ],
    }

    for difficulty in sorted(diff_stats):
        count = diff_stats[difficulty]["count"]
        metrics["by_difficulty"][difficulty] = {
            "count": count,
            "exact_match": diff_stats[difficulty]["exact"] / count,
            "execution_match": diff_stats[difficulty]["exec"] / count,
            "soft_f1": diff_stats[difficulty]["soft_f1"] / count,
        }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Metrics written to: {metrics_path}")
    return metrics


def main():
    args = parse_args()
    if args.from_predictions:
        aggregate_predictions(args.from_predictions, args.metrics_path)
        return

    dataset_root = Path(args.dataset_root)
    overall_start = time.monotonic()
    examples = load_examples(dataset_root)
    table_schemas = load_table_schemas(dataset_root)
    if args.limit > 0:
        examples = examples[: args.limit]

    tokenizer, model = load_model(args.model_path, args.lora_path)
    output_path = Path(args.output_path)
    metrics_path = Path(args.metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    schema_cache = {}
    description_cache = {}
    exact_match_count = 0
    exec_match_count = 0
    exec_success_count = 0
    soft_f1_total = 0.0
    diff_stats = defaultdict(lambda: {"count": 0, "exact": 0, "exec": 0, "soft_f1": 0.0})
    error_type_counter = Counter()
    raw_error_counter = Counter()

    with output_path.open("w", encoding="utf-8") as f:
        progress = tqdm(examples, desc="Evaluating", unit="example")
        for idx, example in enumerate(progress, start=1):
            sample_start = time.monotonic()
            db_id = example["db_id"]
            db_path = build_db_path(dataset_root, db_id)
            description_dir = build_description_dir(dataset_root, db_id)
            schema_elapsed = 0.0
            if db_id not in schema_cache:
                schema_start = time.monotonic()
                schema_cache[db_id] = fetch_schema_text(table_schemas[db_id])
                schema_elapsed = time.monotonic() - schema_start
            if db_id not in description_cache:
                description_cache[db_id] = build_description_text(
                    load_csv_descriptions(description_dir)
                )

            prompt = build_prompt(
                example,
                schema_cache[db_id],
                description_cache[db_id],
            )
            generation_start = time.monotonic()
            pred_sql = generate_sql(tokenizer, model, prompt, args.max_new_tokens)
            generation_elapsed = time.monotonic() - generation_start
            gold_sql = example["SQL"].strip()

            exact_match = normalize_sql(pred_sql) == normalize_sql(gold_sql)
            exact_match_count += int(exact_match)

            pred_exec_start = time.monotonic()
            pred_exec = execute_sql(db_path, pred_sql, args.sql_timeout)
            pred_exec_elapsed = time.monotonic() - pred_exec_start
            gold_exec_start = time.monotonic()
            gold_exec = execute_sql(db_path, gold_sql, args.sql_timeout)
            gold_exec_elapsed = time.monotonic() - gold_exec_start

            exec_success = pred_exec["ok"]
            exec_success_count += int(exec_success)
            exec_match = False
            soft_f1 = 0.0
            if pred_exec["ok"] and gold_exec["ok"]:
                exec_match = pred_exec["rows"] == gold_exec["rows"] or unordered_match(
                    pred_exec["rows"], gold_exec["rows"]
                )
                soft_f1 = soft_f1_score(pred_exec["rows"], gold_exec["rows"])
            exec_match_count += int(exec_match)
            soft_f1_total += soft_f1

            difficulty = example.get("difficulty", "unknown")
            diff_stats[difficulty]["count"] += 1
            diff_stats[difficulty]["exact"] += int(exact_match)
            diff_stats[difficulty]["exec"] += int(exec_match)
            diff_stats[difficulty]["soft_f1"] += soft_f1
            error_type = classify_error(pred_exec["error"])
            if error_type:
                error_type_counter[error_type] += 1
                raw_error_counter[pred_exec["error"].split("\n")[0]] += 1
            sample_elapsed = time.monotonic() - sample_start

            record = {
                "question_id": example["question_id"],
                "db_id": db_id,
                "difficulty": difficulty,
                "question": example["question"],
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "exact_match": exact_match,
                "exec_match": exec_match,
                "soft_f1": soft_f1,
                "exec_success": exec_success,
                "pred_error": pred_exec["error"],
                "error_type": error_type,
                "timing": {
                    "schema_seconds": round(schema_elapsed, 6),
                    "generation_seconds": round(generation_elapsed, 6),
                    "pred_exec_seconds": round(pred_exec_elapsed, 6),
                    "gold_exec_seconds": round(gold_exec_elapsed, 6),
                    "sample_seconds": round(sample_elapsed, 6),
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            progress.set_postfix(
                exact=f"{exact_match_count / idx:.4f}",
                exec=f"{exec_match_count / idx:.4f}",
                soft_f1=f"{soft_f1_total / idx:.4f}",
                exec_success=f"{exec_success_count / idx:.4f}",
            )

    total = len(examples) if examples else 1
    overall_elapsed = time.monotonic() - overall_start
    print(f"Finished. Exact match: {exact_match_count / total:.4f}")
    print(f"Finished. Execution match: {exec_match_count / total:.4f}")
    print(f"Finished. Soft F1: {soft_f1_total / total:.4f}")
    print(f"Finished. Execution success: {exec_success_count / total:.4f}")
    print(f"Finished. Total wall time: {overall_elapsed:.2f}s")
    print("By difficulty:")
    metrics = {
        "num_examples": len(examples),
        "exact_match": exact_match_count / total,
        "execution_match": exec_match_count / total,
        "soft_f1": soft_f1_total / total,
        "execution_success": exec_success_count / total,
        "total_wall_time_seconds": overall_elapsed,
        "by_difficulty": {},
        "error_type_counts": dict(error_type_counter),
        "top_raw_errors": [
            {"message": message, "count": count}
            for message, count in raw_error_counter.most_common(20)
        ],
    }
    for difficulty in sorted(diff_stats):
        count = diff_stats[difficulty]["count"]
        exact = diff_stats[difficulty]["exact"] / count
        exec_score = diff_stats[difficulty]["exec"] / count
        soft_f1 = diff_stats[difficulty]["soft_f1"] / count
        print(
            f"  {difficulty}: count={count} exact={exact:.4f} "
            f"exec={exec_score:.4f} soft_f1={soft_f1:.4f}"
        )
        metrics["by_difficulty"][difficulty] = {
            "count": count,
            "exact_match": exact,
            "execution_match": exec_score,
            "soft_f1": soft_f1,
        }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Predictions written to: {output_path}")
    print(f"Metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
