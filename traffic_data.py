"""Build aligned, leakage-safe examples from Paris Data hourly detector records."""

import csv
import gzip
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

START = datetime(2026, 8, 3, tzinfo=timezone.utc)
TRAIN_END = datetime(2026, 10, 12, tzinfo=timezone.utc)
VALIDATION_END = datetime(2026, 11, 2, tzinfo=timezone.utc)
TEST_START = datetime(2026, 11, 9, tzinfo=timezone.utc)
TEST_END = datetime(2026, 12, 7, tzinfo=timezone.utc)
WINDOW = 6
NEIGHBOURS = 2
MIN_COVERAGE = 0.65
MIN_ALIAS_HOURS = 168
STATES = {"Fluide": 1, "Pré-saturé": 2, "Saturé": 3, "Bloqué": 4}
PARIS = ZoneInfo("Europe/Paris")


def hour_index(instant):
    if instant.tzinfo is None:
        raise ValueError(f"Expected a timezone-aware timestamp: {instant}")
    hours = (instant - START).total_seconds() / 3600
    if not hours.is_integer():
        raise ValueError(f"Expected an hourly timestamp: {instant}")
    return int(hours)


def instant(index):
    return START + timedelta(hours=int(index))


def read_traffic(paths, stop):
    """Treat conflicting records and non-open road-hours as unavailable."""
    hours = hour_index(stop)
    train_end = hour_index(TRAIN_END)
    values = {}
    seen = defaultdict(dict)
    meta = defaultdict(Counter)
    conflicts = set()
    rows = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source, delimiter=";"):
                idx = hour_index(datetime.fromisoformat(row["t_1h"]))
                if not 0 <= idx < hours:
                    continue
                rows += 1
                arc = row["iu_ac"]
                opened = row["etat_barre"] == "Ouvert"
                q = float(row["q"]) if opened and row["q"] else None
                k = float(row["k"]) if opened and row["k"] else None
                state = STATES.get(row["etat_trafic"], 0) if opened else 0
                measure = (q, k, state)
                previous = seen[arc].setdefault(idx, measure)
                if previous != measure:
                    conflicts.add((arc, idx))
                if idx < train_end and row["geo_point_2d"]:
                    lat, lon = map(float, row["geo_point_2d"].split(","))
                    geometry = (
                        row["libelle"], row["iu_nd_amont"], row["iu_nd_aval"], lat, lon
                    )
                    meta[arc][geometry] += 1

    for arc, samples in seen.items():
        series = np.full((hours, 3), np.nan, dtype=np.float64)
        for idx, (q, k, state) in samples.items():
            if (arc, idx) not in conflicts:
                series[idx] = (q, k, state or np.nan)
        values[arc] = series
    metadata = {arc: counts.most_common(1)[0][0] for arc, counts in meta.items()}
    return values, metadata, rows, len(conflicts)


def same_measurements(left, right, train_end):
    left, right = left[:train_end, :2], right[:train_end, :2]
    observed_left = np.isfinite(left).all(axis=1)
    observed_right = np.isfinite(right).all(axis=1)
    overlap = observed_left & observed_right
    n_overlap = overlap.sum()
    return (
        n_overlap >= MIN_ALIAS_HOURS
        and n_overlap >= 0.95 * min(observed_left.sum(), observed_right.sum())
        and np.ptp(left[overlap, 0]) > 0
        and np.array_equal(left[overlap], right[overlap])
    )


def choose_roads(values, metadata):
    train_end = hour_index(TRAIN_END)
    coverage = {
        arc: float(np.isfinite(series[:train_end, 2]).mean())
        for arc, series in values.items()
    }
    eligible = [
        arc for arc in values
        if coverage[arc] >= MIN_COVERAGE and arc in metadata and all(metadata[arc][1:3])
    ]
    representatives, aliases = [], {}
    for arc in sorted(eligible, key=lambda a: (-coverage[a], int(a))):
        for representative in representatives:
            if same_measurements(values[arc], values[representative], train_end):
                aliases[arc] = representative
                break
        else:
            representatives.append(arc)
    return sorted(representatives, key=int), aliases, coverage, len(eligible)


def choose_neighbours(roads, metadata):
    connected, nearby = {}, {}
    for arc in roads:
        _, start, end, lat, lon = metadata[arc]

        def distance(other):
            _, _, _, other_lat, other_lon = metadata[other]
            lon_scale = np.cos(np.deg2rad(lat))
            return (lat - other_lat) ** 2 + ((lon - other_lon) * lon_scale) ** 2

        neighbours, controls = [], []
        for other in sorted((candidate for candidate in roads if candidate != arc), key=distance):
            _, other_start, other_end, _, _ = metadata[other]
            if start == other_end or end == other_start:
                neighbours.append(other)
            elif not {start, end}.intersection((other_start, other_end)):
                controls.append(other)
        if len(neighbours) >= NEIGHBOURS and len(controls) >= NEIGHBOURS:
            connected[arc] = neighbours[:NEIGHBOURS]
            nearby[arc] = controls[:NEIGHBOURS]
    return connected, nearby


class TrafficExamples:
    def __init__(self, path, test_path=None):
        stop = TEST_END if test_path else VALIDATION_END
        paths = [path, test_path] if test_path else [path]
        values, metadata, rows, conflicts = read_traffic(paths, stop)
        roads, aliases, coverage, n_eligible = choose_roads(values, metadata)
        if not roads:
            raise ValueError("No roads meet the training-period coverage condition.")
        self.road_index = {arc: i for i, arc in enumerate(roads)}
        self.connected, self.nearby = choose_neighbours(roads, metadata)
        if not self.connected:
            raise ValueError("No eligible roads have both connected and nearby controls.")

        raw = np.stack([values[arc] for arc in roads], axis=1)
        states = raw[:, :, 2].copy()
        flags = np.isfinite(raw)
        raw[:, :, 0] = np.log1p(raw[:, :, 0].clip(min=0))
        raw[:, :, 1] = raw[:, :, 1].clip(0, 100) / 100
        raw[:, :, 2] /= 4
        # Apply fitted transforms only to continuous measurements, preserving masks.
        train = raw[:hour_index(TRAIN_END), :, :2]
        center = np.nanmean(train, axis=(0, 1))
        scale = np.nanstd(train, axis=(0, 1)).clip(min=1e-6)
        center = np.where(np.isfinite(center), center, 0)
        scale = np.where(np.isfinite(scale), scale, 1)
        raw[:, :, :2] = (raw[:, :, :2] - center) / scale
        self.features = np.concatenate((np.where(flags, raw, 0), flags), axis=-1).astype(np.float32)
        local_times = [instant(i).astimezone(PARIS) for i in range(len(raw))]
        hour = np.array([ts.hour for ts in local_times])
        weekday = np.array([ts.weekday() for ts in local_times])
        daily = 2 * np.pi * hour / 24
        weekly = 2 * np.pi * (24 * weekday + hour) / 168
        self.calendar = np.column_stack((np.sin(daily), np.cos(daily), np.sin(weekly), np.cos(weekly))).astype(np.float32)

        candidate_roads = [self.road_index[arc] for arc in self.connected]
        current_states = states[:-1, candidate_roads]
        future_states = states[1:, candidate_roads]
        eligible_now = current_states <= 2
        eligible_now[:WINDOW - 1] = False
        times, road_slots = np.nonzero(eligible_now)
        target_roads = np.asarray(list(self.connected))
        self.arcs = target_roads[road_slots]
        self.times = times
        self.paris_hour_of_week = (24 * weekday + hour)[times]
        self.paris_dates = np.array([ts.date().isoformat() for ts in local_times])[times]
        self.state = current_states[times, road_slots].astype(np.int32)
        outcomes = future_states[times, road_slots]
        self.outcome_observed = np.isfinite(outcomes)
        self.labels = np.where(self.outcome_observed, outcomes >= 3, -1).astype(np.int32)
        target_indices = np.asarray(candidate_roads)[road_slots]
        self.last_occupancy = self.features[times, target_indices, 1]
        self.occupancy_observed = flags[times, target_indices, 1]
        forecast_times = np.arange(1, len(states))
        fold_hours = {
            "train": forecast_times < hour_index(TRAIN_END),
            "validation": (forecast_times >= hour_index(TRAIN_END)) & (forecast_times < hour_index(VALIDATION_END)),
        }
        if test_path:
            fold_hours["test"] = forecast_times >= hour_index(TEST_START)
        self.issue_folds = {name: hours[times] for name, hours in fold_hours.items()}
        self.folds = {name: mask & self.outcome_observed for name, mask in self.issue_folds.items()}
        self.audit = {
            "source_rows": rows,
            "source_arcs": len(values),
            "conflicting_arc_hours_masked": conflicts,
            "arcs_after_coverage_filter": n_eligible,
            "distinct_feature_arcs": len(roads),
            "aliases_removed": aliases,
            "scored_arcs": len(self.connected),
            "scored_road_details": [
                {"arc": arc, "name": metadata[arc][0], "lat": metadata[arc][3], "lon": metadata[arc][4],
                 "connected": self.connected[arc], "nearby": self.nearby[arc],
                 "training_coverage": coverage[arc]}
                for arc in self.connected
            ],
            "folds": {
                name: {"road_hours": int(mask.sum()), "forecast_hours": int(np.unique(times[mask]).size),
                       "arcs": int(np.unique(self.arcs[mask]).size), "events": int(self.labels[mask].sum()),
                       "eligible_before_label_check": int(self.issue_folds[name].sum())}
                for name, mask in self.folds.items()
            },
        }

    def inputs(self, context):
        arc_indices = np.array([self.road_index[arc] for arc in self.arcs])
        hour_indices = self.times[:, None] - np.arange(WINDOW - 1, -1, -1)
        channels = [self.features[hour_indices, arc_indices[:, None]], self.calendar[hour_indices]]
        if context == "local":
            channels.append(np.zeros((*hour_indices.shape, NEIGHBOURS * self.features.shape[-1]), dtype=np.float32))
        else:
            neighbours = self.connected if context == "connected" else self.nearby
            neighbour_indices = np.array([[self.road_index[other] for other in neighbours[arc]] for arc in self.arcs])
            observed = self.features[hour_indices[:, :, None], neighbour_indices[:, None, :]]
            channels.append(observed.reshape(len(self.times), WINDOW, -1))
        return np.concatenate(channels, axis=-1)
