"""Train on a private CSV. Test labels are never used for threshold selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from app.features import CAUSE, features, severity
from app.geography import XY, in_bounds, lookup, summarize_cells

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = {"priority": "high", "closure": "close"}
REQUIRED = {
    "start_datetime",
    "closed_datetime",
    "requires_road_closure",
    "event_type",
    "event_cause",
    "priority",
    "latitude",
    "longitude",
    "corridor",
    "police_station",
}


def local_time(series):
    # Unzoned timestamps are already local. Convert explicit offsets to IST.
    def parse(value):
        try:
            t = pd.Timestamp(value)
            if pd.isna(t):
                return pd.NaT
            return t.tz_convert("Asia/Kolkata").tz_localize(None) if t.tzinfo else t
        except (TypeError, ValueError, OverflowError):
            return pd.NaT

    return pd.to_datetime(series.map(parse), errors="coerce")


def clean(raw):
    if missing := REQUIRED.difference(raw.columns):
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = raw.drop_duplicates().copy()
    for name in ("start_datetime", "closed_datetime", "end_datetime"):
        if name in df:
            df[name] = local_time(df[name])
    df[XY] = df[XY].apply(pd.to_numeric, errors="coerce")
    for name in ("event_cause", "event_type", "priority", "requires_road_closure"):
        df[name] = df[name].astype("string").str.strip().str.lower()
    for name, default in (("zone", "Unknown"), ("veh_type", "unknown")):
        if name not in df:
            df[name] = default
        df[name] = (
            df[name].astype("string").str.strip().replace("", default).fillna(default)
        )
    df["veh_type"] = df["veh_type"].str.lower()
    df["high"] = df.priority.map({"high": 1, "low": 0})
    df["close"] = df.requires_road_closure.map(
        {"true": 1, "yes": 1, "1": 1, "1.0": 1, "false": 0, "no": 0, "0": 0, "0.0": 0}
    )
    df = df.dropna(subset=["start_datetime", "event_cause", "high", "close"])
    df = df[
        in_bounds(df.latitude, df.longitude)
        & df.event_type.isin(["planned", "unplanned"])
    ].copy()
    if "end_datetime" in df:
        df = df[df.end_datetime.isna() | (df.end_datetime >= df.start_datetime)].copy()
    df["event_cause"] = df.event_cause.where(df.event_cause.isin(CAUSE), "others")
    df = df[df.event_cause != "test_demo"].copy()
    df["duration"] = (df.closed_datetime - df.start_datetime).dt.total_seconds() / 3600
    df = df[df.duration.isna() | (df.duration >= 0)].copy()
    df["hour"] = df.start_datetime.dt.hour
    df["day_of_week"] = df.start_datetime.dt.dayofweek
    df["month_num"] = df.start_datetime.dt.month
    df[["high", "close"]] = df[["high", "close"]].astype(int)
    return df.sort_values("start_datetime").reset_index(drop=True)


def split_rows(df, method):
    """Reserve test first, then validation. Never split tied times or spatial groups."""
    if len(df) < 30:
        raise ValueError("Too few usable incidents to evaluate.")
    if method == "time":
        times = df.start_datetime
        first, second = times.iloc[int(len(df) * 0.6)], times.iloc[int(len(df) * 0.8)]
        parts = [
            df[times < first],
            df[(times >= first) & (times < second)],
            df[times >= second],
        ]
    elif method == "spatial":
        groups = (df[XY] * 50).round().astype(int).astype(str).agg("/".join, axis=1)
        if groups.nunique() < 5:
            raise ValueError(
                "Spatial evaluation requires at least five distinct areas."
            )

        def partition(indices, fraction):
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=fraction, random_state=SEED
            )
            a, b = next(splitter.split(indices, groups=groups.iloc[indices]))
            return indices[a], indices[b]

        dev, test = partition(np.arange(len(df)), 0.2)
        train, val = partition(dev, 0.25)
        parts = [df.iloc[i] for i in (train, val, test)]
    else:
        raise ValueError("Use time or spatial.")
    if any(part.empty for part in parts):
        raise ValueError(
            "Insufficient distinct timestamps or areas for three evaluation sets."
        )
    return tuple(part.reset_index(drop=True) for part in parts)


def attach_geography(rows, cells, *, require_coverage):
    """Recreate the app's inferred corridor without consulting held-out labels."""
    out = rows.copy()
    names, supported = [], []
    for lat, lon in rows[XY].itertuples(index=False, name=None):
        try:
            _, corridor = lookup(cells, lat, lon)
            supported.append(True)
        except ValueError:
            corridor = None
            supported.append(False)
        names.append(corridor or "Unknown")
    out["corridor"] = names
    if require_coverage:
        out = out.loc[supported]
        if out.empty:
            raise ValueError(
                "No held-out events have sufficient training-area coverage."
            )
    return out.reset_index(drop=True)


CANDIDATES = [
    (1, 2, 140),
    (1, 3, 200),
    (1, 5, 160),
    (4, 3, 200),
    (4, 4, 120),
    (7, 5, 160),
]


def fit_closure(train, config, rounds):
    weight, depth, trees = config
    model = xgb.XGBClassifier(
        n_estimators=rounds or trees,
        max_depth=depth,
        learning_rate=0.05,
        min_child_weight=3,
        reg_lambda=5,
        scale_pos_weight=weight,
        random_state=SEED,
        n_jobs=2,
        eval_metric="logloss",
    )
    return model.fit(features(train, "closure"), train.close)


def tune_closure(train, val, rounds):
    if train.close.nunique() != 2 or val.close.nunique() != 2:
        raise ValueError(
            "Training and validation both need actual closures and non-closures."
        )
    best = None
    for config in CANDIDATES:
        model = fit_closure(train, config, rounds)
        x = features(val, "closure", columns=model.get_booster().feature_names)
        scores = model.predict_proba(x)[:, 1]
        cutoff = choose_threshold(val.close, scores)
        value = fbeta_score(val.close, scores >= cutoff, beta=2, zero_division=0)
        if best is None or value > best[0]:
            best = (float(value), config, cutoff)
    return best


def fit_pair(train, rounds, config):
    if train.high.nunique() != 2 or train.close.nunique() != 2:
        raise ValueError("Both classes are required in every training fold.")
    y = train.high
    model = xgb.XGBClassifier(
        n_estimators=rounds or 150,
        max_depth=3,
        learning_rate=0.1,
        min_child_weight=3,
        colsample_bytree=0.6,
        colsample_bylevel=0.6,
        scale_pos_weight=(len(y) - y.sum()) / y.sum(),
        random_state=SEED,
        n_jobs=2,
        eval_metric="logloss",
    )
    return {
        "priority": model.fit(features(train, "priority"), y),
        "closure": fit_closure(train, config, rounds),
    }


def predict_pair(models, rows):
    return {
        task: models[task].predict_proba(
            features(rows, task, columns=models[task].get_booster().feature_names)
        )[:, 1]
        for task in LABELS
    }


def out_of_fold(train, rounds, config):
    """Predict each training incident with models and area summaries excluding its GPS group."""
    groups = train.groupby(XY).ngroup()
    k = min(
        5, groups.nunique(), *(train[y].value_counts().min() for y in LABELS.values())
    )
    if k < 2:
        raise ValueError(
            "Insufficient classes or unique locations for out-of-fold predictions."
        )
    splitter = StratifiedGroupKFold(n_splits=int(k), shuffle=True, random_state=SEED)
    scores = {task: np.full(len(train), np.nan) for task in LABELS}
    for i, j in splitter.split(train, train.close, groups=groups):
        sub = train.iloc[i]
        cells = summarize_cells(sub)
        fit = attach_geography(sub, cells, require_coverage=False)
        unseen = attach_geography(train.iloc[j], cells, require_coverage=False)
        pair = predict_pair(fit_pair(fit, rounds, config), unseen)
        for task in LABELS:
            scores[task][j] = pair[task]
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Incomplete out-of-fold predictions.")
    return scores


def choose_threshold(labels, scores):
    if np.unique(labels).size != 2:
        raise ValueError("Both closure classes are needed in the validation split.")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # F2 favours recall. Resolve equal optima in favour of the higher cutoff.
    values = (5 * precision * recall / np.maximum(4 * precision + recall, 1e-12))[:-1]
    return float(thresholds[np.flatnonzero(values == values.max())[-1]])


def classification(y, p, threshold):
    pred = p >= threshold
    both = np.unique(y).size == 2
    return {
        "rows": len(y),
        "positive_rate": float(np.mean(y)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def projected_severity(rows, p, threshold):
    return severity(rows, p["priority"] >= 0.5, p["closure"] >= threshold)


def choose_duration(train, val, oof, models, threshold, rounds):
    fit_mask = train.duration.between(0, 24)
    if fit_mask.sum() < 2:
        raise ValueError(
            "Insufficient closed incidents of 0–24 hours for duration fitting."
        )
    estimates = projected_severity(train, oof, threshold)
    x = features(train[fit_mask], "duration", estimates[fit_mask])
    y = np.log1p(train.duration[fit_mask])
    median = float(train.duration[fit_mask].median())
    valid = val.duration.between(0, 24)
    projected = projected_severity(val, predict_pair(models, val), threshold)
    vx = features(val[valid], "duration", projected[valid], x.columns)
    actual = val.duration[valid]
    if len(actual) < 2:
        raise ValueError("Validation needs at least two eligible duration records.")
    errors = {"training median": float((actual - median).abs().mean())}
    candidates = {}
    for loss, depth, trees in [
        ("squarederror", 3, 100),
        ("absoluteerror", 2, 100),
        ("absoluteerror", 3, 180),
    ]:
        reg = xgb.XGBRegressor(
            objective="reg:" + loss,
            n_estimators=rounds or trees,
            max_depth=depth,
            learning_rate=0.03,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=2,
        )
        reg.fit(x, y)
        label = f"{loss}, depth {depth}"
        candidates[label] = reg
        errors[label] = float(
            mean_absolute_error(actual, np.expm1(np.maximum(reg.predict(vx), 0)))
        )
    winner = min(errors, key=errors.get)
    # Keep the strongest fitted tree for inspection even if the median wins.
    reg = candidates[min(candidates, key=errors.get)]
    return reg, winner, median, errors


def train_models(raw, method="time", rounds=None):
    data = clean(raw)
    train, val, test = split_rows(data, method)
    sizes = {
        "raw": len(raw),
        "clean": len(data),
        "training": len(train),
        "validation": len(val),
        "test": len(test),
    }
    if method == "time":
        train.loc[train.closed_datetime >= val.start_datetime.min(), "duration"] = (
            np.nan
        )
        val.loc[val.closed_datetime >= test.start_datetime.min(), "duration"] = np.nan
    cells = summarize_cells(train)
    if not cells:
        raise ValueError("No training cells with five incidents. Use a larger dataset.")
    source = train
    train = attach_geography(train, cells, require_coverage=False)
    val = attach_geography(val, cells, require_coverage=True)
    val_f2, config, threshold = tune_closure(train, val, rounds)
    oof = out_of_fold(source, rounds, config)
    models = fit_pair(train, rounds, config)
    reg, winner, median, errors = choose_duration(
        train, val, oof, models, threshold, rounds
    )
    models["duration"] = reg
    # Evaluate only after all models and cutoffs are frozen.
    test = attach_geography(test, cells, require_coverage=True)
    pred = predict_pair(models, test)
    sizes.update(validation_supported=len(val), test_supported=len(test))
    metrics = {
        "split": method,
        "counts": sizes,
        "threshold_selection": "validation F2",
        "priority": classification(test.high, pred["priority"], 0.5),
        "closure": classification(test.close, pred["closure"], threshold),
        "closure_at_half": classification(test.close, pred["closure"], 0.5),
    }
    mask = test.duration.between(0, 24)
    actual = test.duration[mask]
    duration = {
        "rows": len(actual),
        "mae_hours": None,
        "r2_log": None,
        "median_baseline_mae_hours": None,
    }
    if len(actual):
        projected = projected_severity(test, pred, threshold)
        x = features(
            test[mask], "duration", projected[mask], reg.get_booster().feature_names
        )
        log_hat = np.maximum(reg.predict(x), 0)
        duration["tree_mae_hours"] = float(
            mean_absolute_error(actual, np.expm1(log_hat))
        )
        if winner == "training median":
            log_hat = np.full(len(actual), np.log1p(median))
        duration["mae_hours"] = float(mean_absolute_error(actual, np.expm1(log_hat)))
        duration["median_baseline_mae_hours"] = float((actual - median).abs().mean())
        if len(actual) > 1 and actual.nunique() > 1:
            duration["r2_log"] = float(r2_score(np.log1p(actual), log_hat))
    metrics["duration"] = duration
    metrics["selection"] = {
        "validation_f2": val_f2,
        "closure_weight_depth_trees": list(config),
    }
    metrics["selection"].update(duration_method=winner, validation_mae_hours=errors)
    metrics["counts"]["duration_training"] = int(train.duration.between(0, 24).sum())
    if method == "time":
        metrics["validation_start_ist"] = str(val.start_datetime.min().date())
        metrics["test_start_ist"] = str(test.start_datetime.min().date())
        metrics["test_end_ist"] = str(test.start_datetime.max().date())
    manifest = {
        "version": 1,
        "source": f"Retrained · {method} split",
        "fit_months": [int(m) for m in train.month_num.unique()],
        "closure_threshold": threshold,
        "cells": cells,
    }
    manifest.update(duration_method=winner, duration_median_hours=median)
    return models, manifest, metrics


def export(directory, models, manifest, metrics):
    directory.mkdir(parents=True, exist_ok=False)
    for task, model in models.items():
        model.save_model(directory / f"{task}.ubj")
    for name, payload in (("manifest", manifest), ("metrics", metrics)):
        (directory / f"{name}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "Dataset" / "Hack_dataset.csv"
    )
    parser.add_argument("--split", choices=["time", "spatial"], default="time")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = args.output or ROOT / "private" / args.split
    if not args.data.is_file():
        parser.error("Provide the authorized ASTRAM dataset with --data PATH.")
    if directory.exists():
        parser.error("Output already exists. Choose a fresh --output directory.")
    try:
        result = train_models(pd.read_csv(args.data), args.split)
        export(directory, *result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result[-1], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
