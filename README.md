# One-hour congestion warnings in northern Paris

Can traffic measurements from connected roads improve warnings about new congestion if a reviewer can check three roads an hour? This project replays hourly permanent-detector data near Porte d’Aubervilliers and compares a PyTorch LSTM and logistic regression with the same six-hour inputs.

## Results

The chronological test set contains 152 observed onsets, 503 scored hours, and 19 roads. The connected LSTM catches **111–113** onsets across three seeds. The local and nearby-road LSTMs each catch 110–111, and every paired 95% recall-difference interval includes zero. Nearby-road logistic regression catches 114, and nearby-road LSTM leads on average precision (0.252–0.263). The [results note](HELDOUT_RESULTS.md) explains the missing week, alert precision, and the issue-time sensitivity check.

- [Metrics by model and seed](report/heldout/metrics.csv)
- [Paired uncertainty estimates](report/heldout/recall_intervals.csv)
- [Evaluation protocol](REPORT_WORKFLOW.md)
- [Example prediction hour](report/heldout/replay_events.csv)
- [Interactive replay](https://shane-tao-research.oddbasin512.chatgpt.site/paris-traffic.html#hour-replay) and [中文學習筆記](DL_WALKTHROUGH_ZH.md)

## Exploratory time-order control

We retrained the connected LSTM at the same three seeds after shuffling the first five steps of each six-hour sequence. The latest hour stays in place. Across seeds, the control caught 115–118 onsets at three alerts per hour, compared with 111–113 in chronological order. Held-out average precision declined for each matched seed. The control was designed after observing the primary test and uses the same held-out dates, so the apparent fixed-budget gains warrant independent evaluation. Explicit calendar features travel with each shuffled step.

[Recorded runs](runs/temporal-shuffle/summary.json)

```bash
python temporal_ablation.py --out runs/reproduced-temporal-shuffle
```

## Operational replay

The replay applies an hourly alert budget before joining the later outcomes. A fresh batch with an unavailable model uses training-only historical rates. If the batch misses an illustrative five-minute decision deadline, neither scoring policy acts on that hour. The archive has no measured delivery timestamps, so the test uses simulated batch delivery and model availability.

| Scenario | Observed onsets caught | Alerts | Unknown outcomes |
| --- | ---: | ---: | ---: |
| [On-time batch, nearby logistic](runs/shadow-nearby/summary.json) | 114 | 1,512 | 53 |
| [On-time batch, historical fallback](runs/shadow-fallback/summary.json) | 103 | 1,512 | 51 |
| [On-time batch, connected LSTM at seed 7](runs/shadow-lstm/summary.json) | 111 | 1,512 | 51 |
| [Batch delayed by 15 minutes](runs/shadow-late/summary.json) | 0 | 0 | 0 |

```bash
python shadow_replay.py --out runs/reproduced-shadow-nearby
python shadow_replay.py --out runs/reproduced-shadow-fallback --model-unavailable
python shadow_replay.py --out runs/reproduced-shadow-late --delivery-lag-minutes 15
python shadow_replay.py --out runs/reproduced-shadow-lstm --primary connected-lstm \
  --checkpoint runs/heldout-seed7/lstm_connected.pt
```

Each completed run writes the hourly decisions, alerts, and outcome audit to three CSVs, and records the input hashes, replay settings, and metrics in `summary.json`. A live trial would need a timely feed and a new evaluation period.

## Reproduce

Use Python 3.12. This repository includes the training and test snapshots and their query/checksum manifests. The published runs used Apple Silicon MPS. CPU and CUDA are also supported.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
for seed in 7 23 37; do
  python experiment.py --test-data data/test.csv.gz --seed "$seed" --out "runs/reproduced-$seed"
done
python render_results.py --run runs/reproduced-7 --fold test --out report/reproduced-heldout
```

Source data: Ville de Paris, Direction de la Voirie et des Déplacements, [Comptage routier – Données trafic issues des capteurs permanents](https://opendata.paris.fr/explore/dataset/comptages-routiers-permanents/), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The archived `data/*.csv.json` files record the original export queries.

This is a course-project case study. Shane Tao coordinated the project and took responsibility for its experimental workflow and results. Codex assisted with implementation, analysis and writing.
