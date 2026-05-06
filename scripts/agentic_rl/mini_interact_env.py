#!/usr/bin/env python3

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


def load_jsonl(path):
    items = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def normalize_value(value):
    if isinstance(value, float):
        return round(value, 6)
    return value


def normalize_rows(rows):
    return [tuple(normalize_value(v) for v in row) for row in rows]


def unordered_match(pred_rows, gold_rows):
    return sorted(map(repr, pred_rows)) == sorted(map(repr, gold_rows))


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


def load_column_meanings(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_knowledge(path):
    items = load_jsonl(path)
    return {item["id"]: item for item in items}


@dataclass
class MiniInteractTask:
    instance_id: str
    selected_database: str
    amb_user_query: str
    preprocess_sql: list
    clean_up_sqls: list
    sol_sql: list
    external_knowledge: list
    test_cases: list
    category: str
    high_level: bool
    user_query_ambiguity: dict
    knowledge_ambiguity: list


class MiniInteractDataset:
    def __init__(self, dataset_root):
        self.dataset_root = Path(dataset_root)
        task_items = load_jsonl(self.dataset_root / "mini_interact.jsonl")
        gt_items = load_jsonl(self.dataset_root / "mini_interact_GTs_20251112.jsonl")
        gt_by_id = {item["instance_id"]: item for item in gt_items}
        self.tasks = []
        for item in task_items:
            merged = dict(item)
            merged.update(gt_by_id.get(item["instance_id"], {}))
            self.tasks.append(MiniInteractTask(**merged))

    def get_task(self, instance_id):
        for task in self.tasks:
            if task.instance_id == instance_id:
                return task
        raise KeyError(f"Unknown instance_id: {instance_id}")

    def get_task_by_index(self, index):
        return self.tasks[index]


class MiniInteractEnv:
    def __init__(self, dataset_root, sql_timeout=10.0, max_steps=6):
        self.dataset_root = Path(dataset_root)
        self.dataset = MiniInteractDataset(dataset_root)
        self.sql_timeout = sql_timeout
        self.max_steps = max_steps
        self.task = None
        self.db_dir = None
        self.db_path = None
        self.schema_text = ""
        self.column_meanings = {}
        self.knowledge_map = {}
        self.knowledge_hits = set()
        self.history = []
        self.step_count = 0
        self.done = False

    def reset(self, instance_id=None, index=0):
        self.task = (
            self.dataset.get_task(instance_id)
            if instance_id is not None
            else self.dataset.get_task_by_index(index)
        )
        self.db_dir = self.dataset_root / self.task.selected_database
        self.db_path = self.db_dir / f"{self.task.selected_database}.sqlite"
        self.schema_text = (self.db_dir / f"{self.task.selected_database}_schema.txt").read_text(
            encoding="utf-8"
        )
        self.column_meanings = load_column_meanings(
            self.db_dir / f"{self.task.selected_database}_column_meaning_base.json"
        )
        self.knowledge_map = load_knowledge(
            self.db_dir / f"{self.task.selected_database}_kb.jsonl"
        )
        self.knowledge_hits = set()
        self.history = []
        self.step_count = 0
        self.done = False
        return self._build_observation()

    def _build_observation(self):
        external_knowledge = []
        for knowledge_id in self.task.external_knowledge or []:
            knowledge = self.knowledge_map.get(knowledge_id)
            if knowledge:
                external_knowledge.append(knowledge)

        return {
            "instance_id": self.task.instance_id,
            "db_id": self.task.selected_database,
            "amb_user_query": self.task.amb_user_query,
            "schema_text": self.schema_text,
            "column_meanings": self.column_meanings,
            "target_knowledge": external_knowledge,
            "history": list(self.history),
            "step_count": self.step_count,
            "max_steps": self.max_steps,
        }

    def _parse_action(self, action_text):
        text = action_text.strip()
        text = re.sub(r"\]\s*;\s*$", "]", text)
        text = re.sub(r"\}\s*;\s*$", "}", text)

        compact_patterns = [
            r"^\s*(RUN_SQL)\s*;\s*(SELECT|WITH)\b(.*)$",
            r"^\s*(RUN_SQL)(SELECT|WITH)\b(.*)$",
            r"^\s*(FINISH)\s*;\s*(SELECT|WITH)\b(.*)$",
            r"^\s*(FINISH)(SELECT|WITH)\b(.*)$",
        ]
        for pattern in compact_patterns:
            match = re.match(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                action_name = match.group(1).upper()
                sql_prefix = match.group(2).upper()
                sql_suffix = match.group(3)
                return action_name, f"{sql_prefix}{sql_suffix}".strip()

        match = re.match(r"^\s*([A-Z_]+)\[(.*)\]\s*$", text, re.IGNORECASE | re.DOTALL)
        if match:
            action_type = match.group(1).strip().upper()
            payload = match.group(2).strip()
            return action_type, payload

        brace_match = re.match(r"^\s*([A-Z_]+)\{(.*)\}\s*$", text, re.IGNORECASE | re.DOTALL)
        if brace_match:
            action_type = brace_match.group(1).strip().upper()
            payload = brace_match.group(2).strip()
            return action_type, payload

        fallback = re.match(r"^\s*([A-Z_]+)\s*:\s*(.+?)\s*$", text, re.IGNORECASE | re.DOTALL)
        if fallback:
            return fallback.group(1).strip().upper(), fallback.group(2).strip()

        sql_fallback = re.match(r"^\s*(SELECT|WITH)\b.*$", text, re.IGNORECASE | re.DOTALL)
        if sql_fallback:
            return "RUN_SQL", text
        return None, None

    def _knowledge_lookup(self, payload):
        payload_lower = payload.lower()
        hits = []
        for knowledge_id, item in self.knowledge_map.items():
            haystack = " ".join(
                [
                    str(item.get("knowledge", "")),
                    str(item.get("description", "")),
                    str(item.get("definition", "")),
                ]
            ).lower()
            if payload_lower in haystack:
                hits.append((knowledge_id, item))
        return hits[:3]

    def step(self, action_text):
        if self.done:
            raise RuntimeError("Episode is already done.")

        self.step_count += 1
        reward = -0.02
        info = {"action_text": action_text}
        action_type, payload = self._parse_action(action_text)

        if action_type is None:
            reward -= 0.1
            self.history.append(
                {
                    "role": "agent",
                    "action": "INVALID",
                    "content": action_text,
                    "observation": "Invalid action format. Expected ACTION[payload].",
                }
            )
        elif action_type == "ASK_USER":
            reward += 0.05
            reply = "User clarification is unavailable in the offline mini environment."
            self.history.append(
                {
                    "role": "agent",
                    "action": action_type,
                    "content": payload,
                    "observation": reply,
                }
            )
            info["user_reply"] = reply
        elif action_type == "LOOKUP_KNOWLEDGE":
            hits = self._knowledge_lookup(payload)
            if hits:
                reward += 0.2
                result = []
                for knowledge_id, item in hits:
                    result.append(
                        {
                            "id": knowledge_id,
                            "knowledge": item.get("knowledge"),
                            "definition": item.get("definition"),
                        }
                    )
                    if knowledge_id in (self.task.external_knowledge or []):
                        self.knowledge_hits.add(knowledge_id)
                observation = json.dumps(result, ensure_ascii=False)
            else:
                reward -= 0.05
                observation = "No matching knowledge found."
            self.history.append(
                {
                    "role": "agent",
                    "action": action_type,
                    "content": payload,
                    "observation": observation,
                }
            )
        elif action_type in {"RUN_SQL", "FINISH"}:
            exec_result = execute_sql(self.db_path, payload, self.sql_timeout)
            info["sql"] = payload
            info["sql_ok"] = exec_result["ok"]
            info["sql_error"] = exec_result["error"]
            if exec_result["ok"]:
                reward += 0.2
                preview = exec_result["rows"][:5]
                observation = json.dumps(preview, ensure_ascii=False)
            else:
                reward -= 0.1
                observation = f"SQL error: {exec_result['error']}"
            self.history.append(
                {
                    "role": "agent",
                    "action": action_type,
                    "content": payload,
                    "observation": observation,
                }
            )

            if action_type == "FINISH":
                self.done = True
                gold_sql = (self.task.sol_sql or [""])[0]
                gold_exec = execute_sql(self.db_path, gold_sql, self.sql_timeout)
                if exec_result["ok"] and gold_exec["ok"]:
                    matched = exec_result["rows"] == gold_exec["rows"] or unordered_match(
                        exec_result["rows"], gold_exec["rows"]
                    )
                    if matched:
                        reward += 1.0
                        info["success"] = True
                    else:
                        info["success"] = False
                else:
                    info["success"] = False
                info["gold_sql"] = gold_sql
        else:
            reward -= 0.1
            self.history.append(
                {
                    "role": "agent",
                    "action": action_type,
                    "content": payload,
                    "observation": "Unsupported action.",
                }
            )

        if self.step_count >= self.max_steps:
            self.done = True

        return self._build_observation(), reward, self.done, info
