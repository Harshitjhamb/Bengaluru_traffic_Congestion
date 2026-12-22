"""One feature transformation for model fitting, evaluation and single events."""

import numpy as np
import pandas as pd

from app.geography import haversine_km

HOTSPOTS = {
    "mg_road": (12.9766, 77.6075),
    "silk_board": (12.9174, 77.6228),
    "hebbal": (13.0358, 77.5970),
    "marathahalli": (12.9563, 77.7010),
    "whitefield": (12.9698, 77.7500),
    "electronic_city": (12.8399, 77.6770),
}
CAUSE = {
    "vip_movement": 5,
    "public_event": 4,
    "protest": 4,
    "procession": 3,
    "construction": 3,
    "tree_fall": 3,
    "water_logging": 3,
    "debris": 3,
    "road_conditions": 2,
    "congestion": 2,
    "accident": 2,
    "others": 2,
    "vehicle_breakdown": 1,
    "pot_holes": 1,
    "fog / low visibility": 1,
    "test_demo": 0,
}
STAFF = {2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 6, 8: 8, 9: 10, 10: 12, 11: 15}
CATEGORIES = ["event_type", "event_cause", "zone", "veh_type"]


def severity(frame, high, closure):
    return (
        frame.event_cause.map(CAUSE).to_numpy()
        + 2
        + (frame.event_type == "planned").to_numpy(dtype=int)
        + np.asarray(high, dtype=int)
        + 2 * np.asarray(closure, dtype=int)
    )


def features(frame, task, scores=None, columns=None):
    # Explicit allowlist. No labels, timestamps after the event or incident IDs.
    cats = CATEGORIES + ([] if task == "priority" else ["corridor"])
    x = frame[["latitude", "longitude"]].round(3).copy()
    x["is_weekend"] = (frame.day_of_week >= 5).astype(int)
    x["is_peak_hour"] = frame.hour.isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    x["is_night"] = ((frame.hour >= 22) | (frame.hour < 6)).astype(int)
    x["cause_score"] = frame.event_cause.map(CAUSE)
    for name, (lat, lon) in HOTSPOTS.items():
        x[f"dist_{name}_km"] = haversine_km(x.latitude, x.longitude, lat, lon)
    for name, values, period in [
        ("hour", frame.hour, 24),
        ("month", frame.month_num, 12),
        ("dow", frame.day_of_week, 7),
    ]:
        x[name + "_sin"] = np.sin(2 * np.pi * values / period)
        x[name + "_cos"] = np.cos(2 * np.pi * values / period)
    x["peak_x_cause"] = x.is_peak_hour * x.cause_score
    x["weekend_x_cause"] = x.is_weekend * x.cause_score
    if task == "duration":
        if scores is None:
            raise ValueError("Duration needs predicted severity.")
        x["severity_index"] = scores
    x = pd.concat([x, pd.get_dummies(frame[cats], columns=cats, dtype=int)], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x.astype("float32")
