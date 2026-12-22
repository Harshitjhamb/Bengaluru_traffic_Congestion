import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app.engine import load_bundle, recommend_resources
from app.features import features, severity
from app.geography import summarize_cells
from notebook.train_v2 import choose_threshold, clean, export, split_rows, train_models


def sample():
    # Fictional repeated locations. Both labels vary inside every time segment.
    i = np.arange(300)
    return pd.DataFrame(
        {
            "start_datetime": pd.date_range(
                "2024-01-01", periods=len(i), freq="h", tz="UTC"
            ),
            "closed_datetime": pd.date_range(
                "2024-01-01", periods=len(i), freq="h", tz="UTC"
            )
            + pd.to_timedelta(12 + i % 103, unit="min"),
            "latitude": 12.9716 + (i % 11) * 0.00001,
            "longitude": 77.5946 + (i % 13) * 0.00001,
            "event_type": np.where(i % 3, "unplanned", "planned"),
            "event_cause": np.where(i % 2, "accident", "vehicle_breakdown"),
            "requires_road_closure": np.where(i % 5, "False", "True"),
            "priority": np.where(i % 2, "Low", "High"),
            "police_station": "Example",
            "corridor": "Test",
            "veh_type": "unknown",
            "zone": "Unknown",
        }
    )


class TrainingTests(unittest.TestCase):
    def test_ist_and_missing_values(self):
        raw = sample()
        raw.loc[1, "priority"] = None
        raw.loc[2, "requires_road_closure"] = "invalid"
        raw.loc[3, "latitude"] = 0
        raw.loc[4, "closed_datetime"] = pd.NaT
        raw.loc[5, "event_cause"] = "test_demo"
        d = clean(raw)
        self.assertEqual(len(d), 296)
        self.assertEqual(d.hour.iat[0], 5)
        self.assertEqual(d.start_datetime.iat[0].minute, 30)
        self.assertEqual(d.close[:2].tolist(), [1, 0])
        self.assertTrue(pd.isna(d.duration.iat[1]))
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            clean(raw.drop(columns="zone").drop(columns="priority"))

    def test_temporal_and_spatial_disjointness(self):
        data = clean(sample())
        a, b, c = split_rows(data, "time")
        self.assertLess(a.start_datetime.max(), b.start_datetime.min())
        self.assertLess(b.start_datetime.max(), c.start_datetime.min())
        data["latitude"] = 12.85 + (np.arange(len(data)) % 10) * 0.02
        parts = split_rows(data, "spatial")
        groups = [set((f.latitude * 50).round()) for f in parts]
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            self.assertFalse(groups[i] & groups[j])

    def test_feature_parity_and_no_outcomes(self):
        d = clean(sample())
        self.assertNotIn("corridor_Test", features(d, "priority").columns)
        self.assertIn("corridor_Test", features(d, "closure").columns)
        train = features(d, "closure")
        single = features(d.iloc[[1]], "closure", columns=train.columns)
        pd.testing.assert_frame_equal(train.iloc[[1]], single)
        predicted = severity(d, np.zeros(len(d)), np.ones(len(d)))
        original = features(d, "duration", predicted)
        d["close"] = 1 - d.close
        d["high"] = 1 - d.high
        pd.testing.assert_frame_equal(original, features(d, "duration", predicted))
        with self.assertRaises(ValueError):
            features(d, "duration")

    def test_validation_cutoff(self):
        self.assertAlmostEqual(
            choose_threshold([0, 0, 1, 1], np.array([0.1, 0.2, 0.45, 0.8])), 0.45
        )
        with self.assertRaises(ValueError):
            choose_threshold([1, 1], [0.1, 0.2])

    def test_small_groups_and_ambiguous_stations_are_private(self):
        d = sample().iloc[:8].copy()
        self.assertEqual(summarize_cells(d.iloc[:4]), [])
        d.loc[:3, "police_station"] = "Other"
        cell = summarize_cells(d)[0]
        self.assertIsNone(cell[2])
        self.assertIsInstance(cell[0], int)
        self.assertIsInstance(cell[1], int)

    def test_training_export_and_test_label_isolation(self):
        raw = sample()
        models, meta, report = train_models(raw, rounds=3)
        raw.loc[240:, "requires_road_closure"] = "False"
        raw.loc[240:, "priority"] = "High"
        raw.loc[240:, "police_station"] = "Forbidden"
        raw.loc[240:, "corridor"] = "Withheld"
        other, other_meta, other_report = train_models(raw, rounds=3)
        self.assertEqual(meta, other_meta)
        self.assertEqual(report["selection"], other_report["selection"])
        self.assertNotEqual(
            report["closure"]["positive_rate"], other_report["closure"]["positive_rate"]
        )
        self.assertIsNone(other_report["closure"]["roc_auc"])
        for task in models:
            self.assertEqual(
                models[task].get_booster().save_raw(),
                other[task].get_booster().save_raw(),
            )
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "model"
            export(directory, models, meta, report)
            with self.assertRaises(FileExistsError):
                export(directory, models, meta, report)
            self.assertEqual(
                json.loads((directory / "metrics.json").read_text()), report
            )
            event = {
                "event_cause": "accident",
                "event_type": "planned",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "hour": 10,
                "day_of_week": 3,
                "month_num": 1,
            }
            self.assertGreaterEqual(
                recommend_resources(event, load_bundle(directory))[
                    "predicted_duration_hours"
                ],
                0,
            )
