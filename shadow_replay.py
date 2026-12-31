"""Replay alert decisions with a deadline, a model fallback, and a separate outcome audit."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch

from experiment import MAIN_BUDGET, RiskLSTM, fit_logistic, historical_scores, lstm_predict
from traffic_data import TEST_END, TEST_START, TrafficExamples, hour_index, instant

UNKNOWN = -1


def build_scores(examples, mask, args):
    if args.model_unavailable:
        return historical_scores(examples)[mask], "historical_rate"
    if args.primary == "nearby-logistic":
        histories = examples.inputs("nearby")
        flattened = histories.reshape(len(histories), -1)
        model = fit_logistic(flattened, examples.folds["train"], examples.labels)
        return model.decision_function(flattened[mask]), "nearby_logistic"
    histories = examples.inputs("connected")[mask]
    device = torch.device("cpu")
    model = RiskLSTM(histories.shape[-1]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    return lstm_predict(model, histories, device), "connected_lstm"


def decide_hours(times, arcs, scores, scorer, budget, lag, wait):
    """Apply the alert policy using only keys and scores available in the simulation."""
    if not np.isfinite(scores).all():
        raise ValueError("Every candidate must have a finite score.")
    hours, starts, counts = np.unique(times, return_index=True, return_counts=True)
    spans = dict(zip(hours, zip(starts, counts)))
    decisions, alerts = [], []
    for hour in range(hour_index(TEST_START) - 1, hour_index(TEST_END) - 1):
        start, count = spans.get(hour, (0, 0))
        issue_stamp = instant(hour)
        forecast_stamp = instant(hour + 1)
        deadline = issue_stamp + timedelta(minutes=wait)
        ready = issue_stamp + timedelta(minutes=lag)
        decision_stamp, mode, reason = deadline, "abstain", "feed_after_deadline"
        picks = []
        if ready <= deadline:
            reason = "no_eligible_archive_candidates"
            if count:
                decision_stamp = ready
                mode = "fallback" if scorer == "historical_rate" else "primary"
                reason = "model_unavailable" if mode == "fallback" else "scored"
                picks = start + np.argsort(-scores[start:start + count], kind="stable")[:budget]
        issued = {
            "issue_end_utc": issue_stamp.isoformat(),
            "forecast_end_utc": forecast_stamp.isoformat(),
        }
        decisions.append({
            **issued, "simulated_ready_at_utc": ready.isoformat() if count else "",
            "decision_at_utc": decision_stamp.isoformat(), "mode": mode, "reason": reason,
            "visible_candidates": int(count) if ready <= deadline else 0,
            "alerts": len(picks), "lead_minutes": 60 - lag if len(picks) else None,
        })
        for rank, index in enumerate(picks, start=1):
            alerts.append({
                "alert_id": f"{issued['issue_end_utc']}/{arcs[index]}",
                **issued, "decision_at_utc": decision_stamp.isoformat(),
                "arc": arcs[index], "rank": rank, "scorer": scorer, "score": float(scores[index]),
            })
    return decisions, alerts


def audit_alerts(times, arcs, labels, alerts):
    """Join future outcomes only after the alert policy has made its decisions."""
    labels_by_alert = {f"{instant(hour).isoformat()}/{arc}": int(label)
                       for hour, arc, label in zip(times, arcs, labels)}
    audit = []
    for alert in alerts:
        label = labels_by_alert[alert["alert_id"]]
        outcome = {UNKNOWN: "unknown", 0: "no_onset", 1: "onset"}[label]
        audit.append({"alert_id": alert["alert_id"], "outcome": outcome})
    totals = Counter(row["outcome"] for row in audit)
    known = totals["onset"] + totals["no_onset"]
    observed_onsets = int(np.count_nonzero(labels == 1))
    return audit, {
        "observed_onsets": observed_onsets,
        "hits": totals["onset"], "alerts": len(audit), "unscorable_alerts": totals["unknown"],
        "recall_observed_onsets": totals["onset"] / observed_onsets if observed_onsets else None,
        "precision_scorable_alerts": totals["onset"] / known if known else None,
        "precision_bounds": [totals["onset"] / len(audit), (totals["onset"] + totals["unknown"]) / len(audit)]
        if audit else None,
    }


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pilot.csv.gz"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary", choices=("nearby-logistic", "connected-lstm"), default="nearby-logistic")
    parser.add_argument("--checkpoint", type=Path, help="Recorded checkpoint for the connected LSTM.")
    parser.add_argument("--budget", type=int, default=MAIN_BUDGET)
    parser.add_argument("--delivery-lag-minutes", type=int, default=0, help="Simulated delay for all archive batches.")
    parser.add_argument("--max-wait-minutes", type=int, default=5, help="Illustrative decision deadline after issue time.")
    parser.add_argument("--model-unavailable", action="store_true", help="Exercise the historical-rate fallback.")
    args = parser.parse_args()
    if args.budget < 1 or args.delivery_lag_minutes < 0 or not 0 <= args.max_wait_minutes < 60:
        parser.error("Budget must be positive, lag non-negative, and wait between 0 and 59 minutes.")
    if args.primary == "connected-lstm" and not args.model_unavailable and args.checkpoint is None:
        parser.error("--primary connected-lstm requires --checkpoint when the model is available.")
    if args.out.exists():
        parser.error("--out must identify a new directory.")

    torch.set_num_threads(4)
    examples = TrafficExamples(args.data, args.test_data)
    mask = examples.issue_folds["test"]
    times, arcs = examples.times[mask], examples.arcs[mask]
    scores, scorer = build_scores(examples, mask, args)
    decisions, alerts = decide_hours(times, arcs, scores, scorer, args.budget,
                                     args.delivery_lag_minutes, args.max_wait_minutes)
    audit, metrics = audit_alerts(times, arcs, examples.labels[mask], alerts)
    summary = {
        "mode": "historical_replay_with_simulated_delivery",
        "primary": args.primary, "scorer": scorer, "budget": args.budget,
        "simulated_model_unavailable": args.model_unavailable,
        "simulated_delivery_lag_minutes": args.delivery_lag_minutes,
        "decision_deadline_minutes": args.max_wait_minutes,
        "scheduled_issue_hours": len(decisions),
        "decision_reasons": dict(Counter(row["reason"] for row in decisions)),
        "archive_eligible_road_hours": int(mask.sum()),
        "visible_road_hours": sum(row["visible_candidates"] for row in decisions),
        "pilot_data_sha256": fingerprint(args.data), "test_data_sha256": fingerprint(args.test_data),
        "checkpoint_sha256": fingerprint(args.checkpoint) if scorer == "connected_lstm" else None,
        "metrics": metrics,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "decisions.csv", list(decisions[0]), decisions)
    write_rows(args.out / "alerts.csv", ["alert_id", "issue_end_utc", "forecast_end_utc", "decision_at_utc",
                                        "arc", "rank", "scorer", "score"], alerts)
    write_rows(args.out / "outcomes.csv", ["alert_id", "outcome"], audit)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision_reasons": summary["decision_reasons"], **metrics}, indent=2))


if __name__ == "__main__":
    main()
