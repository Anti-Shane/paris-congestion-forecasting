# Paris traffic held-out results

18 December 2026

## What the test supports

At three alerts per hour, the connected LSTM caught 111–113 of the 152 observed new congestion events. It caught 0–2 more events than the local LSTM and 0–3 more than the nearby-road LSTM at the same seed. The paired 95% recall-difference intervals include zero for both comparisons across all three seeds. The nearby-road LSTM had the highest average precision in every run (0.252–0.263). The training-only historical rate reached 0.250 AP and caught 103 events. These results leave the value of connectivity under this alert budget uncertain.

| Model or rule | Hits out of 152 | Recall at 3 | Precision at 3 | Average precision |
|---|---:|---:|---:|---:|
| Random, one fixed ranking | 23 | 15.1% | 1.5% | 0.019 |
| Current occupancy | 102 | 67.1% | 6.8% | 0.147 |
| Historical hour of week | 103 | 67.8% | 6.8% | 0.250 |
| Logistic, local | 108 | 71.1% | 7.2% | 0.172 |
| Logistic, connected | 105 | 69.1% | 7.0% | 0.158 |
| Logistic, nearby | 114 | 75.0% | 7.6% | 0.180 |
| LSTM, local | 110–111 | 72.4–73.0% | 7.3–7.4% | 0.174–0.210 |
| LSTM, connected | 111–113 | 73.0–74.3% | 7.4–7.5% | 0.204–0.217 |
| LSTM, nearby | 110–111 | 72.4–73.0% | 7.3–7.4% | 0.252–0.263 |

LSTM ranges are across seeds 7, 23 and 37. Every row uses the same primary pool and 1,509 alerts. Precision is low across methods, so the video and report should show false alerts as well as successful alerts.

## Coverage and limitations

The reserved target dates are November 9–December 6 (UTC). The Paris Data export contains 504 of the 672 expected hourly timestamps. The corridor query returned no records for November 17–23. A separate count request for that week also returned zero, and the same query returned 2,448 records for November 24. Scoring covers 503 hours, 19 roads, 8,168 road-hours and 152 onsets. The missing week limits the population to which these results apply. The test snapshot preserves the training and validation rows, labels and model inputs.

There are 8,535 eligible road-hours at issue time. In the secondary replay, ranking on that full pool yields 1,512 alerts. For connected LSTM, 49–60 alerts per seed have no scorable next-hour outcome. It catches 110–113 of the observed onsets, compared with 110–111 for local LSTM. Connected and nearby groups match the number of neighbours. Their distance and typical flow distributions still constrain what the comparison says about road connectivity.

## Materials for the report and video

- [Held-out metrics](report/heldout/metrics.csv) contains AP, top-three results and the issue-time check for each seed and model. [Paired intervals](report/heldout/recall_intervals.csv) gives point estimates and intervals in percentage points.
- [Budget curve](report/heldout/alert_budget.pdf) and [example replay](report/heldout/replay.pdf) are generated from seed 7. The replay starts at 23:00 Paris time on November 10 and forecasts the hour ending at midnight. It flags arc 1505 on Boulevard Sérurier (rank 3, onset) and arc 1516 on Avenue Jean Jaurès (rank 1, onset). The [replay event list](report/heldout/replay_events.csv) identifies the false alert on arc 1513 and the missed onsets on arcs 1514 and 1515. Several map markers overlap on Avenue Jean Jaurès. Use the arc IDs and event list for a legible video overlay.
- The frozen evaluation rules are in [the workflow](REPORT_WORKFLOW.md). Run summaries are in `runs/heldout-seed7/`, `runs/heldout-seed23/` and `runs/heldout-seed37/`. The archived data query and checksum are in [the test manifest](data/test.csv.json).
