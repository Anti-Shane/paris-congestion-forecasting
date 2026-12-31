"""Fit and evaluate matched next-hour congestion risk models."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn

from traffic_data import TrafficExamples, instant

CONTEXTS = ("local", "connected", "nearby")
BUDGETS = (1, 2, 3, 5)
MAIN_BUDGET = 3
HIDDEN_SIZE = 32
BASELINE_SEED = 41
HISTORICAL_PRIOR_WEIGHT = 5
BOOTSTRAP_SEED = 73
BOOTSTRAP_DRAWS = 5000


class RiskLSTM(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.sequence = nn.LSTM(feature_count, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, history):
        states, _ = self.sequence(history)
        return self.head(states[:, -1]).squeeze(-1)


@torch.inference_mode()
def lstm_predict(model, data, device):
    model.eval()
    batches = torch.from_numpy(data).split(1024)
    return torch.cat([model(batch.to(device)).cpu() for batch in batches]).numpy()


def fit_lstm(features, examples, args, device, pos_weight, run_path):
    torch.manual_seed(args.seed)
    train = examples.folds["train"]
    validation = examples.folds["validation"]
    train_x = torch.from_numpy(features[train]).to(device)
    train_y = torch.from_numpy(examples.labels[train].astype(np.float32)).to(device)
    val_x, val_y = features[validation], examples.labels[validation]
    model = RiskLSTM(features.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device, dtype=torch.float32))
    shuffler = torch.Generator().manual_seed(args.seed)
    best_ap, best_epoch = -1.0, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_y), generator=shuffler)
        for indices in order.split(512):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_x[indices]), train_y[indices])
            loss.backward()
            optimizer.step()
        ap = average_precision_score(val_y, lstm_predict(model, val_x, device))
        history.append(float(ap))
        if ap > best_ap:
            best_ap, best_epoch = float(ap), epoch
            torch.save(model.state_dict(), run_path)

    model.load_state_dict(torch.load(run_path, map_location=device, weights_only=True))
    return model, {"selected_epoch": best_epoch, "validation_ap_by_epoch": history}


def rank_alerts(times, scores):
    # Input samples are ordered chronologically, then by arc ID through the fixed target list.
    _, starts = np.unique(times, return_index=True)
    stops = np.r_[starts[1:], len(times)]
    selected = np.zeros(len(scores), dtype=np.int16)
    for start, stop in zip(starts, stops):
        ranking = np.argsort(-scores[start:stop], kind="stable")[:max(BUDGETS)] + start
        selected[ranking] = np.arange(1, len(ranking) + 1)
    return selected


def score_budget(labels, times, scores):
    if not len(labels) or not labels.any():
        raise ValueError("The evaluation period must have eligible roads and positive events.")
    selected = rank_alerts(times, scores)
    result = {"average_precision": float(average_precision_score(labels, scores)), "budgets": {}}
    for budget in BUDGETS:
        alerts = (selected > 0) & (selected <= budget)
        hits = int(labels[alerts].sum())
        result["budgets"][str(budget)] = {
            "hits": hits,
            "alerts": int(alerts.sum()),
            "precision": hits / int(alerts.sum()),
            "recall": hits / int(labels.sum()),
        }
    return result, selected


def score_issue_time(labels, times, scores):
    """Rank using the known issue-hour pool and audit alerts without a next-hour outcome."""
    ranks = rank_alerts(times, scores)
    alerts = (ranks > 0) & (ranks <= MAIN_BUDGET)
    outcome_known = labels >= 0
    hits = int(np.count_nonzero(alerts & (labels == 1)))
    scorable_alerts = int(np.count_nonzero(alerts & outcome_known))
    return {
        "hits": hits,
        "alerts": int(alerts.sum()),
        "unscorable_alerts": int(alerts.sum()) - scorable_alerts,
        "recall_observed_onsets": hits / int(np.count_nonzero(labels == 1)),
        "precision_scorable_alerts": hits / scorable_alerts if scorable_alerts else None,
    }


def historical_scores(examples):
    train = examples.folds["train"]
    _, arc_index = np.unique(examples.arcs, return_inverse=True)
    buckets = arc_index * 168 + examples.paris_hour_of_week
    counts = np.bincount(buckets[train], minlength=168 * (arc_index.max() + 1))
    hits = np.bincount(buckets[train], weights=examples.labels[train], minlength=len(counts))
    train_rate = examples.labels[train].mean()
    historical = (hits + HISTORICAL_PRIOR_WEIGHT * train_rate) / (counts + HISTORICAL_PRIOR_WEIGHT)
    return historical[buckets]


def baseline_scores(examples, evaluation_names):
    historical = historical_scores(examples)
    # Keep absent readings below every observed one and retain a common candidate pool.
    absent_score = np.finfo(examples.last_occupancy.dtype).min
    occupancy = np.where(examples.occupancy_observed, examples.last_occupancy, absent_score)
    random = np.random.default_rng(BASELINE_SEED)
    random_missing = np.random.default_rng(BASELINE_SEED + 1)
    scores = {}
    for fold in evaluation_names:
        mask = examples.issue_folds[fold]
        known = examples.outcome_observed[mask]
        random_scores = np.empty(int(mask.sum()))
        random_scores[known] = random.random(int(known.sum()))
        random_scores[~known] = random_missing.random(int((~known).sum()))
        scores[fold] = {
            "Current state + occupancy": examples.state[mask] * 100 + examples.last_occupancy[mask],
            "Occupancy only": occupancy[mask],
            "Historical hour of week": historical[mask],
            "Random": random_scores,
        }
    return scores


def fit_logistic(flattened, train, labels):
    train_labels = labels[train]
    pos_weight = np.sqrt((len(train_labels) - train_labels.sum()) / train_labels.sum())
    model = LogisticRegression(C=1, max_iter=500, class_weight={0: 1.0, 1: pos_weight})
    with threadpool_limits(limits=4):
        model.fit(flattened[train], train_labels)
    return model


def paired_recall_intervals(labels, dates, ranks):
    days, day_index = np.unique(dates, return_inverse=True)
    daily_events = np.bincount(day_index, weights=labels)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(days), size=(BOOTSTRAP_DRAWS, len(days))
    )
    denominators = daily_events[draws].sum(axis=1)
    valid = denominators > 0
    daily_hits = {
        name: np.bincount(day_index, weights=labels * ((ranking > 0) & (ranking <= MAIN_BUDGET)))
        for name, ranking in ranks.items()
    }
    contrasts = {}
    for model in ("Logistic", "LSTM"):
        for control in ("local", "nearby"):
            difference = daily_hits[f"{model} connected"] - daily_hits[f"{model} {control}"]
            estimates = difference[draws[valid]].sum(axis=1) / denominators[valid]
            contrasts[f"{model} connected minus {control}"] = {
                "recall_difference": float(difference.sum() / daily_events.sum()),
                "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            }
    return {"days": len(days), "usable_draws": int(valid.sum()), "contrasts": contrasts}


def write_predictions(path, examples, mask, scores_by_model, ranks_by_model):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        fields = ["observation_end_utc", "forecast_end_utc", "arc", "new_congestion"]
        for name in scores_by_model:
            fields.extend((f"{name}_score", f"{name}_rank"))
        writer.writerow(fields)
        for i, index in enumerate(np.flatnonzero(mask)):
            hour = examples.times[index]
            row = [instant(hour).isoformat(), instant(hour + 1).isoformat(),
                   examples.arcs[index], examples.labels[index]]
            for name in scores_by_model:
                row.extend((float(scores_by_model[name][i]), int(ranks_by_model[name][i])))
            writer.writerow(row)


def select_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pilot.csv.gz"))
    parser.add_argument("--test-data", type=Path, help="Supply later reserved dates only after protocol lock.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    device = select_device(args.device)
    torch.set_num_threads(4)
    examples = TrafficExamples(args.data, args.test_data)
    args.out.mkdir(parents=True, exist_ok=False)
    train = examples.folds["train"]
    evaluation_names = [name for name in examples.folds if name != "train"]
    train_labels = examples.labels[train]
    if np.unique(train_labels).size != 2:
        raise ValueError("The training period must contain both classes.")
    pos_weight = np.sqrt((len(train_labels) - train_labels.sum()) / train_labels.sum())
    summary = {
        "seed": args.seed, "epochs": args.epochs, "device": str(device),
        "torch": torch.__version__, "sklearn": sklearn.__version__, "main_budget": MAIN_BUDGET,
        "positive_weight": float(pos_weight), "architecture": {"lstm_units": HIDDEN_SIZE, "layers": 1},
        "data": examples.audit, "models": {}, "evaluations": {}, "paired_recall_intervals": {},
        "issue_time_evaluations": {},
    }
    scores = baseline_scores(examples, evaluation_names)

    for context in CONTEXTS:
        x = examples.inputs(context)
        flattened = x.reshape(len(x), -1)
        baseline = fit_logistic(flattened, train, examples.labels)
        name = f"LSTM {context}"
        model, notes = fit_lstm(x, examples, args, device, pos_weight, args.out / f"lstm_{context}.pt")
        summary["models"][name] = notes
        print(f"{name}: selected epoch {notes['selected_epoch']}", flush=True)

        for fold in evaluation_names:
            mask = examples.issue_folds[fold]
            scores[fold][f"Logistic {context}"] = baseline.decision_function(flattened[mask])
            scores[fold][name] = lstm_predict(model, x[mask], device)
            if context == "connected":
                blackout = x[mask].copy()
                width = examples.features.shape[-1]
                channel = width + examples.calendar.shape[-1]
                blackout[:, -2:, channel:channel + width] = 0
                scores[fold]["LSTM connected blackout"] = lstm_predict(model, blackout, device)

    for fold in evaluation_names:
        mask = examples.folds[fold]
        issue_mask = examples.issue_folds[fold]
        observed_in_issue_pool = examples.outcome_observed[issue_mask]
        scored_predictions = {}
        metrics, ranks = {}, {}
        summary["issue_time_evaluations"][fold] = {}
        for name, issue_predictions in scores[fold].items():
            predictions = issue_predictions[observed_in_issue_pool]
            scored_predictions[name] = predictions
            metrics[name], ranks[name] = score_budget(examples.labels[mask], examples.times[mask], predictions)
            top = metrics[name]["budgets"][str(MAIN_BUDGET)]
            print(f"{fold} | {name:24s} AP {metrics[name]['average_precision']:.3f}"
                  f"  recall@{MAIN_BUDGET} {top['recall']:.1%} ({top['hits']} events)"
                  f"  precision {top['precision']:.1%}", flush=True)
            summary["issue_time_evaluations"][fold][name] = score_issue_time(
                examples.labels[issue_mask], examples.times[issue_mask], issue_predictions
            )
        summary["evaluations"][fold] = metrics
        summary["paired_recall_intervals"][fold] = paired_recall_intervals(
            examples.labels[mask], examples.paris_dates[mask], ranks
        )
        write_predictions(args.out / f"{fold}_predictions.csv.gz", examples, mask, scored_predictions, ranks)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
