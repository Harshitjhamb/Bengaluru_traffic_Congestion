"""Model inference, explanations and a constrained staffing simulator."""

import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from app.features import CAUSE, STAFF, features, severity
from app.geography import lookup, station_hint

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
TASKS = ("priority", "closure", "duration")


def load_bundle(directory=MODEL_DIR):
    directory = Path(directory)
    b = json.loads((directory / "manifest.json").read_text())
    if b["version"] != 1 or not b["cells"] or not 0 <= b["closure_threshold"] <= 1:
        raise ValueError("Missing coverage or incompatible model configuration.")
    for task in TASKS:
        model = xgb.XGBRegressor() if task == "duration" else xgb.XGBClassifier()
        model.load_model(directory / f"{task}.ubj")
        model.set_params(n_jobs=1)
        b[task] = model
    return b


def choices(bundle, field):
    prefix = field + "_"
    return sorted(
        {
            c[len(prefix) :]
            for task in TASKS
            for c in bundle[task].get_booster().feature_names
            if c.startswith(prefix)
        }
    )


def validate(event, bundle):
    row = dict(event)
    for key, default in [("zone", "Unknown"), ("veh_type", "unknown")]:
        row.setdefault(key, default)
        if row[key] != default and row[key] not in choices(bundle, key):
            raise ValueError(f"Unsupported {key}.")
    for key, options in [
        ("event_cause", CAUSE),
        ("event_type", ("planned", "unplanned")),
    ]:
        if (
            not isinstance(row.get(key), str)
            or row[key] not in options
            or row[key] == "test_demo"
        ):
            raise ValueError(f"Select a valid {key}.")
    for key, low, high in [
        ("hour", 0, 23),
        ("day_of_week", 0, 6),
        ("month_num", 1, 12),
    ]:
        value = row.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be an integer from {low} through {high}.")
    for key in ("latitude", "longitude"):
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Enter numeric latitude and longitude.") from exc
        if not math.isfinite(value):
            raise ValueError("Coordinates must be finite.")
        row[key] = value
    return row


def risk_bucket(score):
    if score <= 4:
        return "Low"
    if score <= 7:
        return "Medium"
    return "High" if score <= 9 else "Critical"


def explain(model, x):
    """Group TreeSHAP contributions to the positive class on the log-odds scale."""
    contrib = model.get_booster().predict(
        xgb.DMatrix(x, nthread=1), pred_contribs=True
    )[0]
    groups = {}
    for col, value in zip(x.columns, contrib[:-1], strict=True):
        if col.startswith("dist_") or col in ("latitude", "longitude"):
            group = "Location"
        elif col.startswith(("event_cause_", "cause_", "peak_x_", "weekend_x_")):
            group = "Cause and timing interactions"
        elif col.startswith("event_type_"):
            group = "Event type"
        elif col.startswith("veh_type_"):
            group = "Vehicle type"
        elif col.startswith(("corridor_", "zone_")):
            group = "Zone and corridor"
        else:
            group = "Time and calendar"
        groups[group] = groups.get(group, 0) + float(value)
    return dict(sorted(groups.items(), key=lambda item: -abs(item[1])))


def recommend_resources(event, bundle=None, *, sites=None, explanations=False):
    b = load_bundle() if bundle is None else bundle
    row = validate(event, b)
    lat, lon = row["latitude"], row["longitude"]
    history, corridor = lookup(b["cells"], lat, lon)
    row["corridor"] = corridor or "Unknown"
    frame = pd.DataFrame([row])

    def inputs(task, scores=None):
        return features(
            frame, task, scores, columns=b[task].get_booster().feature_names
        )

    xp, xc = inputs("priority"), inputs("closure")
    p = float(b["priority"].predict_proba(xp)[0, 1])
    c = float(b["closure"].predict_proba(xc)[0, 1])
    high, close = p >= 0.5, c >= b["closure_threshold"]
    score = int(severity(frame, [high], [close])[0])
    if b["duration_method"] == "training median":
        hrs = float(b["duration_median_hours"])
    else:
        hrs = float(np.expm1(b["duration"].predict(inputs("duration", [score]))[0]))
    if not (0 <= p <= 1 and 0 <= c <= 1 and math.isfinite(hrs)):
        raise ValueError(
            "The model returned invalid estimates. Review the event manually."
        )
    station, method, dist = station_hint(lat, lon, history, sites)
    result = {
        "predicted_priority": "High" if high else "Low",
        "priority_confidence": round(p if high else 1 - p, 3),
        "priority_score": p,
        "predicted_road_closure": close,
        "closure_probability": round(c, 3),
        "closure_score": c,
        "closure_threshold": b["closure_threshold"],
        "predicted_duration_hours": round(max(0, hrs), 2),
        "estimated_severity_score": score,
        "risk_level": risk_bucket(score),
        "recommended_officers": STAFF[score],
        "recommend_barricading": close,
        "recommended_police_station": station,
        "station_assignment_method": method,
        "station_distance_km": dist,
        "detected_corridor": row["corridor"],
    }
    if explanations:
        result["contributions"] = {
            "Priority": explain(b["priority"], xp),
            "Closure": explain(b["closure"], xc),
        }
    return result


def allocate(incidents, available):
    """Maximize sum(severity * log(1 + assigned)) under integer staffing caps.

    Each extra officer has diminishing marginal value. Taking the largest
    remaining increment is optimal for this separable objective. Ties use queue order.
    """
    if (
        not isinstance(available, Integral)
        or isinstance(available, bool)
        or available < 0
    ):
        raise ValueError("Available staffing must be a nonnegative integer.")
    counts = [0] * len(incidents)
    for _ in range(min(available, sum(r["recommended_officers"] for r in incidents))):
        candidates = (
            i for i, r in enumerate(incidents) if counts[i] < r["recommended_officers"]
        )
        next_index = max(
            candidates,
            key=lambda i: (
                incidents[i]["estimated_severity_score"]
                * math.log1p(1 / (1 + counts[i]))
            ),
        )
        counts[next_index] += 1
    return counts
