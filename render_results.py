"""Generate CVPR table rows and figures from a recorded run."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_ORDER = (
    "Current state + occupancy",
    "Occupancy only", "Historical hour of week", "Random",
    "Logistic local", "Logistic connected", "Logistic nearby",
    "LSTM local", "LSTM connected", "LSTM nearby", "LSTM connected blackout",
)
MODEL_LABELS = {
    "Current state + occupancy": "State + occ. rule",
    "Historical hour of week": "Historical rate",
    "LSTM connected blackout": "LSTM conn. (outage)",
}
CURVES = {
    "Current state + occupancy": ("#535D69", "o", "--"),
    "Logistic connected": ("#9B5124", "^", "--"),
    "LSTM local": ("#427A80", "s", "-"),
    "LSTM connected": ("#163D75", "D", "-"),
    "LSTM nearby": ("#76539C", "v", "-"),
}


def render_budget_curve(results, path, fold):
    fig, axis = plt.subplots(figsize=(4.65, 2.92), layout="constrained")
    budgets = [1, 2, 3, 5]
    for name, (color, marker, style) in CURVES.items():
        recalls = [100 * results[name]["budgets"][str(k)]["recall"] for k in budgets]
        axis.plot(budgets, recalls, color=color, marker=marker, linestyle=style,
                  markersize=4, linewidth=1.5, label=MODEL_LABELS.get(name, name))
    axis.set_xticks(budgets)
    axis.set_xlabel("Maximum alerts per hour")
    axis.set_ylabel("New events caught (%)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=7.6, loc="lower right", frameon=False)
    axis.set_title(f"{fold.capitalize()} recall by alert budget", fontsize=11, loc="left")
    fig.savefig(path)
    plt.close(fig)


def render_replay(rows_path, roads, path, fold):
    road = {entry["arc"]: entry for entry in roads}
    groups = defaultdict(list)
    with gzip.open(rows_path, "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            groups[record["forecast_end_utc"]].append(record)

    def category(row):
        actual = row["new_congestion"] == "1"
        flagged = 1 <= int(row["LSTM connected_rank"]) <= 3
        return {(True, True): "Caught", (True, False): "Missed",
                (False, True): "Alert only", (False, False): "Other eligible"}[actual, flagged]

    # The first hour with both outcomes illustrates a catch and a miss without choosing by model gain.
    stamp = next((ts for ts, rows in groups.items()
                  if {"Caught", "Missed"} <= {category(row) for row in rows}),
                 next(ts for ts, rows in groups.items() if any(row["new_congestion"] == "1" for row in rows)))
    rows = groups[stamp]
    categories = {
        "Other eligible": ("#B9C2CE", "o", 27), "Alert only": ("#4B76AE", "^", 44),
        "Missed": ("#AD5122", "X", 62), "Caught": ("#19705E", "D", 55),
    }
    fig, axis = plt.subplots(figsize=(4.65, 3.05), layout="constrained")
    for label, (color, marker, size) in categories.items():
        points = [road[row["arc"]] for row in rows if category(row) == label]
        if points:
            axis.scatter([p["lon"] for p in points], [p["lat"] for p in points],
                         c=color, marker=marker, s=size, zorder=3, label=label)
    axis.set_xlabel("Longitude (°E)")
    axis.set_ylabel("Latitude (°N)")
    axis.ticklabel_format(useOffset=False)
    axis.grid(alpha=0.2)
    axis.legend(fontsize=7.5, loc="best", frameon=True)
    time = stamp[:16].replace("T", " ")
    axis.set_title(f"{fold.capitalize()} replay: {time} UTC", fontsize=10.5, loc="left")
    fig.savefig(path)
    plt.close(fig)
    return stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("report/generated"))
    parser.add_argument("--fold", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.run / "summary.json").read_text())
    metrics = summary["evaluations"][args.fold]
    audit = summary["data"]
    fold = audit["folds"][args.fold]
    rows = []
    for model in MODEL_ORDER:
        if model not in metrics:
            continue
        result = metrics[model]
        budget = result["budgets"]["3"]
        label = MODEL_LABELS.get(model, model).replace("+", r"\,+\,")
        rows.append(f"{label} & {result['average_precision']:.3f} & {budget['hits']} "
                    f"& {budget['recall']:.1%} & {budget['precision']:.1%} \\\\".replace("%", r"\%"))
    (args.out / "metrics_rows.tex").write_text("\n".join(rows) + "\n")

    stamp = render_replay(args.run / f"{args.fold}_predictions.csv.gz", audit["scored_road_details"],
                          args.out / "replay.pdf", args.fold)
    values = {
        "SourceRows": f"{audit['source_rows']:,}",
        "SourceArcs": audit["source_arcs"],
        "FeatureArcs": audit["distinct_feature_arcs"],
        "AliasCount": len(audit["aliases_removed"]),
        "ScoredArcs": fold["arcs"],
        "TrainEvents": audit["folds"]["train"]["events"],
        "TrainExamples": f"{audit['folds']['train']['road_hours']:,}",
        "ScoredEvents": fold["events"],
        "ScoredExamples": f"{fold['road_hours']:,}",
        "ScoredHours": fold["forecast_hours"],
        "AlertCount": f"{metrics['LSTM connected']['budgets']['3']['alerts']:,}",
        "ReplayTime": stamp[:16].replace("T", " "),
    }
    (args.out / "numbers.tex").write_text("".join(
        f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()
    ))
    render_budget_curve(metrics, args.out / "alert_budget.pdf", args.fold)


if __name__ == "__main__":
    main()
