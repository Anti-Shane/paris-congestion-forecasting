"""Fit the connected LSTM with shuffled historical steps as an exploratory control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import fit_lstm, lstm_predict, score_budget, select_device
from traffic_data import TrafficExamples


PERMUTATION_SEED = 107


def shuffle_history(features, issue_hours):
    """Permute the earlier steps jointly across channels, leaving the latest step in place."""
    _, hour_index = np.unique(issue_hours, return_inverse=True)
    history_length = features.shape[1] - 1
    random = np.random.default_rng(PERMUTATION_SEED)
    orders = random.random((int(hour_index.max()) + 1, history_length)).argsort(axis=1)
    shuffled = features.copy()
    shuffled[:, :-1] = features[np.arange(len(features))[:, None], orders[hour_index]]
    return shuffled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pilot.csv.gz"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.epochs = 10
    torch.set_num_threads(4)
    device = select_device(args.device)
    examples = TrafficExamples(args.data, args.test_data)
    inputs = shuffle_history(examples.inputs("connected"), examples.times)
    labels = examples.labels[examples.folds["train"]]
    positive_weight = np.sqrt((len(labels) - labels.sum()) / labels.sum())
    runs = {}
    for seed in (7, 23, 37):
        args.seed = seed
        checkpoint = args.out / f"shuffled_seed{seed}.pt"
        model, notes = fit_lstm(inputs, examples, args, device, positive_weight, checkpoint)
        metrics = {}
        for fold in ("validation", "test"):
            mask = examples.folds[fold]
            predictions = lstm_predict(model, inputs[mask], device)
            metrics[fold], _ = score_budget(examples.labels[mask], examples.times[mask], predictions)
        runs[str(seed)] = {"training": notes, "evaluations": metrics}
        print(seed, notes["selected_epoch"], metrics["test"]["budgets"]["3"], flush=True)
    summary = {"permutation_seed": PERMUTATION_SEED, "device": str(device), "runs": runs}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
