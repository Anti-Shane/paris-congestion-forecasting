# Evaluation protocol

Recorded on 18 December 2026 before opening the reserved data.

- Use the original corridor and the road groups selected from training. The test target timestamps are November 9 through December 6 in UTC. The November 8 records provide input history. Keep training and validation cutoffs and all model settings from the pilot. Train with seeds 7, 23 and 37 for ten epochs and select checkpoints by validation average precision (AP).
- The primary measure is recall at up to three alerts per hour among road-hours with a scorable next-hour outcome. Report precision and AP, and retain the other alert budgets as secondary comparisons. Report all three LSTM seeds. Compare connected versus local inputs and connected versus the nearest nearby roads with disjoint endpoints, using the same two-neighbour count. Use the paired daily bootstrap within each seed. These 95% intervals are descriptive and have no multiplicity correction.
- For a secondary replay, rank all candidates that are eligible at issue time. Apply the same alert cap and count alerts whose outcomes cannot be scored. Report recall among observed onsets and precision among alerts with observed outcomes. Check coverage and counts before interpreting the held-out results.
- Keep the historical-rate, occupancy and random rules as benchmarks and the two-hour neighbour blackout as a stress check. The primary road comparison matches counts only. Distance and flow remain potential confounders.
