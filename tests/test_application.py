import json
import math
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest

from app.engine import ROOT, allocate, choices, load_bundle, recommend_resources
from app.features import HOTSPOTS, STAFF
from app.geography import read_stations

EVENT = {
    "event_type": "unplanned",
    "event_cause": "vehicle_breakdown",
    "latitude": 12.9716,
    "longitude": 77.5946,
    "hour": 9,
    "day_of_week": 1,
    "month_num": 3,
}


class ResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()

    def predict(self, **fields):
        return recommend_resources({**EVENT, **fields}, self.bundle)

    def test_release_integrity(self):
        b = self.bundle
        self.assertNotIn("station_coords", b)
        self.assertNotIn("corridor_coords", b)
        self.assertTrue(
            all(
                len(cell) == 4 and all(isinstance(n, int) for n in cell[:2])
                for cell in b["cells"]
            )
        )
        report = json.loads((ROOT / "models/metrics.json").read_text())
        self.assertEqual(report["closure"]["threshold"], b["closure_threshold"])
        self.assertEqual(report["selection"]["duration_method"], b["duration_method"])
        self.assertEqual(report["split"], "time")
        for path in ["models/metrics.json", "models/spatial_metrics.json"]:
            report = json.loads((ROOT / path).read_text())
            for task in ["priority", "closure"]:
                metric = report[task]
                tn_fp, fn_tp = metric["confusion_matrix"]
                self.assertEqual(
                    sum(tn_fp) + sum(fn_tp), report["counts"]["test_supported"]
                )
                self.assertAlmostEqual(fn_tp[1] / sum(fn_tp), metric["recall"])
        self.assertFalse((ROOT / "models/recommendation_engine_bundle_v2.pkl").exists())
        self.assertFalse((ROOT / "assets/bengaluru_hotspot_map.html").exists())

    def test_validation(self):
        for name, value in [
            ("latitude", 0),
            ("latitude", float("nan")),
            ("longitude", float("inf")),
            ("longitude", 0),
            ("hour", 24),
            ("hour", 9.5),
            ("day_of_week", -1),
            ("month_num", 13),
            ("veh_type", "unsupported"),
            ("event_cause", "test_demo"),
            ("zone", "unlisted"),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.predict(**{name: value})
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.predict(latitude=13.26, longitude=77.31)

    def test_hotspots_and_model_outputs(self):
        for cause, kind, (lat, lon) in product(
            choices(self.bundle, "event_cause"),
            ("planned", "unplanned"),
            HOTSPOTS.values(),
        ):
            with self.subTest(cause=cause, kind=kind, lat=lat):
                r = self.predict(
                    event_cause=cause, event_type=kind, latitude=lat, longitude=lon
                )
                self.assertIn(r["predicted_priority"], ["High", "Low"])
                self.assertTrue(0 <= r["closure_score"] <= 1)
                self.assertTrue(0 <= r["priority_score"] <= 1)
                self.assertGreaterEqual(r["predicted_duration_hours"], 0)
                self.assertEqual(
                    r["recommend_barricading"],
                    r["closure_score"] >= self.bundle["closure_threshold"],
                )
                self.assertEqual(
                    r["recommended_officers"], STAFF[r["estimated_severity_score"]]
                )
                self.assertNotIn("nearest", r["station_assignment_method"].lower())
                self.assertIsNone(r["station_distance_km"])

    def test_station_directory_and_explanations(self):
        with TemporaryDirectory() as temp:
            f = Path(temp) / "stations.csv"
            self.assertIsNone(read_stations(f))
            f.write_text(
                "police_station,latitude,longitude\nA,13.01,77.61\nB,12.9716,77.5946\n"
            )
            r = recommend_resources(
                EVENT, self.bundle, sites=read_stations(f), explanations=True
            )
            self.assertEqual(r["recommended_police_station"], "B")
            self.assertEqual(r["station_distance_km"], 0)
            self.assertIn("Location", r["contributions"]["Priority"])
            f.write_text("police_station,latitude,longitude\nInvalid,0,0\n")
            with self.assertRaises(ValueError):
                read_stations(f)

    def test_allocator(self):
        rows = [
            {"recommended_officers": n, "estimated_severity_score": s}
            for n, s in [(3, 5), (6, 7), (2, 3)]
        ]
        choices_by_row = [range(1 + r["recommended_officers"]) for r in rows]

        def utility(counts):
            return sum(
                r["estimated_severity_score"] * math.log1p(n)
                for r, n in zip(rows, counts, strict=True)
            )

        for cap in range(14):
            result = allocate(rows, cap)
            self.assertEqual(sum(result), min(cap, 11))
            optimum = max(
                utility(option)
                for option in product(*choices_by_row)
                if sum(option) <= cap
            )
            self.assertAlmostEqual(utility(result), optimum)
        self.assertEqual(allocate([], 10), [])
        with self.assertRaises(ValueError):
            allocate(rows, -1)

    def test_streamlit_interactions(self):
        app = AppTest.from_file(str(ROOT / "app/app_v2.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.selectbox(key="vehicle").select("truck").run()
        app.button(key="add").click().run()
        self.assertEqual(app.session_state["queue"][0]["event"]["veh_type"], "truck")
        self.assertTrue(app.button(key="add").disabled)
        app.selectbox(key="cause").select("construction").run()
        app.button(key="add").click().run()
        app.number_input(key="available").set_value(1).run()
        self.assertEqual(len(app.session_state["queue"]), 2)
        self.assertEqual(app.metric[1].value, str(int(app.metric[0].value) - 1))
        app.button[-1].click().run()
        self.assertEqual(len(app.session_state["queue"]), 1)
        app.selectbox(key="place").select("Custom coordinates").run()
        app.number_input(key="lat").set_value(0.0).run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)
        self.assertFalse(any(b.key == "add" for b in app.button))
