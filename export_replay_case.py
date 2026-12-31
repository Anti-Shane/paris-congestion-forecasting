"""Export the archived report example for the portfolio's interactive replay."""

import argparse
import csv
import gzip
import json
from pathlib import Path

ISSUE_TIME = "2026-11-10T22:00:00+00:00"
CONTEXTS = {
    "local": "LSTM local",
    "connected": "LSTM connected",
    "nearby": "LSTM nearby",
    "outage": "LSTM connected blackout",
}
ROAD_NAMES = {
    "Av_Jean_Jaures": "Avenue Jean Jaurès",
    "Bd_Serurier": "Boulevard Sérurier",
    "PE_Cloture": "Périphérique extérieur · Clôture",
    "PI_Zenith": "Périphérique intérieur · Zénith",
    "Crimee": "Crimée",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/heldout-seed7"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    roads = {road["arc"]: road["name"] for road in summary["data"]["scored_road_details"]}
    with gzip.open(args.run / "test_predictions.csv.gz", "rt", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["observation_end_utc"] == ISSUE_TIME]
    if not rows:
        parser.error(f"No scored candidates at {ISSUE_TIME}.")
    ranks = {}
    for key, model in CONTEXTS.items():
        ranked = sorted((int(row[f"{model}_rank"]), row["arc"]) for row in rows
                        if int(row[f"{model}_rank"]) > 0)
        ranks[key] = [arc for _, arc in ranked]
    onsets = [row["arc"] for row in rows if row["new_congestion"] == "1"]
    visible = sorted(set(onsets).union(*ranks.values()), key=int)
    result = {
        "issue_time_utc": ISSUE_TIME,
        "forecast_end_utc": rows[0]["forecast_end_utc"],
        "seed": summary["seed"],
        "scored_candidates": len(rows),
        "onsets": onsets,
        "ranks": ranks,
        "roads": {arc: ROAD_NAMES.get(roads[arc], roads[arc]) for arc in visible},
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
