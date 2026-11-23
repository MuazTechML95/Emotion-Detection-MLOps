"""Compare recent prediction distribution with training distribution.

Usage:
    python -m src.monitor
    python -m src.monitor --log logs/predictions.jsonl --metrics models/metrics.json

Prints, for each emotion, the share in training data and the share in
recent predictions. A large gap is a drift signal: check the data and
consider retraining. It does not retrain automatically.
"""

import argparse
import json
import os
from collections import Counter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/predictions.jsonl")
    parser.add_argument("--metrics", default="models/metrics.json")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"No prediction log found at {args.log}. Make some predictions first.")
        return
    emotions = []
    with open(args.log) as f:
        for line in f:
            try:
                emotions.append(json.loads(line)["emotion"])
            except (KeyError, ValueError):
                continue
    if not emotions:
        print("Prediction log is empty.")
        return

    counts = Counter(emotions)
    total = len(emotions)
    train_counts = {}
    if os.path.exists(args.metrics):
        with open(args.metrics) as f:
            metrics = json.load(f)
        # original_class_counts keys are encoded ints; map via classes list
        classes = metrics.get("classes", [])
        for k, v in metrics.get("original_class_counts", {}).items():
            try:
                train_counts[classes[int(k)]] = v
            except (IndexError, ValueError):
                pass
    train_total = sum(train_counts.values()) or 1

    print(f"Recent predictions: {total}")
    print(f"{'emotion':<15} {'train %':>8} {'live %':>8} {'gap pp':>8}")
    for emotion, count in counts.most_common():
        train_pct = 100 * train_counts.get(emotion, 0) / train_total
        live_pct = 100 * count / total
        print(f"{emotion:<15} {train_pct:8.1f} {live_pct:8.1f} {live_pct - train_pct:8.1f}")


if __name__ == "__main__":
    main()
