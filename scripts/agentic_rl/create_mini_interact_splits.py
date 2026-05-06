#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path

from mini_interact_env import MiniInteractDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Create a fixed train/dev/test split for mini-interact.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/root/home/data/mini-interact",
        help="mini-interact root directory.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/root/home/data/mini-interact/splits_v1.json",
        help="Where to save the split json.",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=240,
        help="Number of train tasks.",
    )
    parser.add_argument(
        "--dev-size",
        type=int,
        default=30,
        help="Number of dev tasks.",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=30,
        help="Number of test tasks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = MiniInteractDataset(args.dataset_root)
    instance_ids = [task.instance_id for task in dataset.tasks]
    total_requested = args.train_size + args.dev_size + args.test_size
    if total_requested > len(instance_ids):
        raise ValueError(
            f"Requested {total_requested} tasks, but dataset only has {len(instance_ids)} tasks."
        )

    rng = random.Random(args.seed)
    rng.shuffle(instance_ids)

    train_ids = instance_ids[: args.train_size]
    dev_ids = instance_ids[args.train_size : args.train_size + args.dev_size]
    test_ids = instance_ids[
        args.train_size + args.dev_size : args.train_size + args.dev_size + args.test_size
    ]

    payload = {
        "dataset_root": str(Path(args.dataset_root)),
        "seed": args.seed,
        "sizes": {
            "train": len(train_ids),
            "dev": len(dev_ids),
            "test": len(test_ids),
        },
        "train": train_ids,
        "dev": dev_ids,
        "test": test_ids,
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(payload["sizes"], ensure_ascii=False, indent=2))
    print(f"Split written to: {output_path}")


if __name__ == "__main__":
    main()
