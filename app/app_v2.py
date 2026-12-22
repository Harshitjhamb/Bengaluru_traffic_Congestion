"""Run with streamlit run app/app_v2.py from the project root."""

import calendar
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from xgboost.core import XGBoostError

from app.engine import (
    MODEL_DIR,
    ROOT,
    allocate,
    choices,
    load_bundle,
    recommend_resources,
)
from app.features import CAUSE, HOTSPOTS
from app.geography import haversine_km, read_stations
from app.visuals import embed_svg, footprint, label, summary

st.set_page_config(
    page_title="Bengaluru | Traffic response", layout="wide", page_icon="🚦"
)
st.html(Path(__file__).with_name("style.css"))
model_dir = Path(os.environ.get("INCIDENT_MODEL_DIR", MODEL_DIR)).resolve()


@st.cache_resource
def resources(directory):
    bundle = load_bundle(directory)
    return bundle, json.loads((directory / "metrics.json").read_text())


def editor(bundle):
    st.html('<div class="titleline">Incident details</div>')
    kind = st.segmented_control(
        "Event type",
        ["unplanned", "planned"],
        default="unplanned",
        format_func=label,
        required=True,
        width="stretch",
        key="kind",
    )
    causes = choices(bundle, "event_cause")
    cause = st.selectbox(
        "Cause",
        causes,
        index=causes.index("vehicle_breakdown") if "vehicle_breakdown" in causes else 0,
        format_func=label,
        key="cause",
    )
    vehicle = st.selectbox(
        "Vehicle type",
        ["unknown"] + [v for v in choices(bundle, "veh_type") if v != "unknown"],
        format_func=label,
        key="vehicle",
    )
    locations = {
        "City centre": (12.9716, 77.5946),
        **{label(k): v for k, v in HOTSPOTS.items()},
    }
    place = st.selectbox("Location", [*locations, "Custom coordinates"], key="place")
    if place == "Custom coordinates":
        left, right = st.columns(2)
        lat = left.number_input(
            "Latitude", value=12.9716, step=0.001, format="%.6f", key="lat"
        )
        lon = right.number_input(
            "Longitude", value=77.5946, step=0.001, format="%.6f", key="lon"
        )
    else:
        lat, lon = locations[place]
    zone = st.selectbox(
        "Traffic zone",
        ["Unknown"] + [z for z in choices(bundle, "zone") if z != "Unknown"],
        key="zone",
        help="Optional model input. This does not set the station or override the incident location.",
    )
    a, b, c = st.columns([1.1, 1, 1])
    hour = a.selectbox(
        "Hour · IST",
        range(24),
        index=9,
        format_func=lambda h: f"{h:02d}:00",
        key="hour",
    )
    day = b.selectbox(
        "Day",
        range(7),
        index=1,
        format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
        key="day",
    )
    month = c.selectbox(
        "Month",
        range(1, 13),
        index=min(bundle["fit_months"]) - 1,
        format_func=lambda m: [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ][m - 1],
        key="month",
    )
    months = ", ".join(calendar.month_abbr[i] for i in bundle["fit_months"])
    st.caption(
        f"Estimates update as you edit. Months represented in training include {months}."
    )
    return {
        "event_type": kind,
        "event_cause": cause,
        "latitude": lat,
        "longitude": lon,
        "veh_type": vehicle,
        "hour": hour,
        "day_of_week": day,
        "month_num": month,
        "zone": zone,
    }, place


def explanation(r, event):
    with st.expander("How this estimate was calculated"):
        st.write(
            "Priority is an XGBoost prediction. Risk and staffing follow a separate rule."
        )
        st.write(
            f"Cause {CAUSE[event['event_cause']]} + event type {1 + int(event['event_type'] == 'planned')} + "
            f"priority {1 + int(r['predicted_priority'] == 'High')} + closure {2 * int(r['predicted_road_closure'])} "
            f"= **{r['estimated_severity_score']} points**."
        )
        st.caption(
            "The table groups TreeSHAP contributions to each model score in log-odds. Positive values raise the score relative to its baseline. They do not establish causation."
        )
        df = pd.DataFrame(r["contributions"])
        st.dataframe(df.round(3), width="stretch")


def planning(queue):
    with st.container(key="plan"):
        st.html('<div class="titleline">Staffing plan</div>')
        st.caption(
            "This simulation uses the incidents you add during this session. Nothing is dispatched or saved to a database."
        )
        if not queue:
            st.info("Add an incident from the Incident tab to compare staffing needs.")
            return
        a, b, c = st.columns(3)
        available = a.number_input(
            "Officers available",
            min_value=0,
            max_value=10000,
            value=15,
            step=1,
            key="available",
        )
        total = sum(item["result"]["recommended_officers"] for item in queue)
        b.metric("Requested", total)
        c.metric("Shortfall", max(0, total - available))
        assigned = allocate([x["result"] for x in queue], available)
        records = []
        for item, n in zip(queue, assigned, strict=True):
            r = item["result"]
            records.append(
                {
                    "Incident": item["name"],
                    "Station": r["recommended_police_station"],
                    "Risk": r["risk_level"],
                    "Requested": r["recommended_officers"],
                    "Assigned": n,
                    "Shortfall": r["recommended_officers"] - n,
                }
            )
        st.dataframe(records, width="stretch", hide_index=True)
        st.caption(
            "Each additional officer has a smaller marginal benefit. The planner weights that benefit by severity, caps assignments at each request and breaks ties in queue order. It does not model travel times, shifts or jurisdiction."
        )
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        index = left.selectbox(
            "Select incident to remove",
            range(len(queue)),
            format_func=lambda i: f"{i + 1} · {queue[i]['name']}",
        )
        if right.button("Remove incident", width="stretch"):
            queue.pop(index)
            st.rerun()


def performance(metrics):
    with st.container(key="notes"):
        st.html('<div class="titleline">Model evaluation</div>')
        tables = [metrics]
        if model_dir == MODEL_DIR and (model_dir / "spatial_metrics.json").is_file():
            tables.append(json.loads((model_dir / "spatial_metrics.json").read_text()))
        st.caption(
            "Later events measure performance over time. The area test trains a separate model with entire geographic cells held out. Both report only events within supported coverage."
        )
        results = []
        for m in tables:
            group = "Later events" if m["split"] == "time" else "Unseen areas"
            for task in ("priority", "closure"):
                v = m[task]
                results.append(
                    {
                        "Holdout": group,
                        "Task": task.capitalize(),
                        "Scored": f"{v['rows']} / {m['counts']['test']}",
                        "Accuracy": f"{v['accuracy']:.1%}",
                        "Precision": f"{v['precision']:.1%}",
                        "Recall": f"{v['recall']:.1%}",
                        "F1": round(v["f1"], 3),
                        "ROC AUC": round(v["roc_auc"], 3)
                        if v["roc_auc"] is not None
                        else None,
                    }
                )
        st.dataframe(results, hide_index=True, width="stretch")
        _, fp = metrics["closure"]["confusion_matrix"][0]
        fn, tp = metrics["closure"]["confusion_matrix"][1]
        st.write(
            f"**Closure checks** · {tp} actual closures flagged, {fn} missed and {fp} false alarms. A low score cannot rule out a closure."
        )
        if "closure_at_half" in metrics:
            baseline = metrics["closure_at_half"]["confusion_matrix"]
            st.caption(
                f"At a fixed 50% threshold the same classifier flagged {baseline[1][1]} actual closures and raised {baseline[0][1]} false alarms. The chosen threshold prioritizes recall using validation F2."
            )
        duration = metrics["duration"]
        if duration["mae_hours"] is not None:
            st.write(
                f"**Duration** · Mean absolute error was {duration['mae_hours'] * 60:.0f} minutes on {duration['rows']} closed events lasting at most 24 hours. The training median gave {duration['median_baseline_mae_hours'] * 60:.0f} minutes of error."
            )
        st.caption(
            "Only historical data is used. Scores are uncalibrated. Staffing rules have not been validated against dispatch outcomes."
        )


def main():
    try:
        bundle, metrics = resources(model_dir)
    except (OSError, ValueError, KeyError, XGBoostError):
        st.error(
            "Unable to load the model files. Check the model directory and its manifest."
        )
        return
    try:
        sites = read_stations(ROOT / "private" / "stations.csv")
    except (ValueError, OSError):
        st.warning(
            "Station directory rejected. Only historical area suggestions are available."
        )
        sites = None
    st.html(
        embed_svg("""
        <div class="topline"><div class="brand">
        <div class="mark"><svg width="35" height="35" viewBox="0 0 36 36" aria-hidden="true">
        <path d="M5 28V17Q5 10 12 10H25M30 8v11q0 7-7 7H11" fill="none" stroke="#65dec1" stroke-width="3.3" stroke-linecap="round"/>
        <circle cx="25" cy="10" r="4" fill="#ffbe5b"/><circle cx="11" cy="26" r="4" fill="#fff"/></svg></div>
        <div><div class="eyebrow">Bengaluru</div><div class="headline">Traffic incident response</div></div></div>
        <span class="badge">Planning simulator</span></div>""")
    )
    queue = st.session_state.setdefault("queue", [])
    entry, plan, report = st.tabs(
        ["Incident", f"Staffing plan ({len(queue)})", "Evaluation"]
    )
    with entry:
        left, right = st.columns([0.89, 1.4], gap="medium")
        with left, st.container(key="editor"):
            event, place = editor(bundle)
        r = None
        with right:
            try:
                r = recommend_resources(event, bundle, sites=sites, explanations=True)
            except ValueError as exc:
                st.error(str(exc))
            else:
                with st.container(key="prediction"):
                    st.html(summary(r, bundle["duration_method"] == "training median"))
                    st.html(
                        '<div class="callout">Review every closure and staffing decision manually. Scores are uncalibrated and performance drops in unfamiliar areas.</div>'
                    )
                    if event["month_num"] not in bundle["fit_months"]:
                        st.warning(
                            "This month was absent from training. Treat this estimate as exploratory."
                        )
                    error = metrics["duration"]["mae_hours"]
                    if error is not None:
                        st.caption(
                            f"Duration is uncertain. Historical median {bundle['duration_median_hours'] * 60:.0f} min · mean prediction error {error * 60:.0f} min."
                        )
                    duplicate = any(item["event"] == event for item in queue)
                    if st.button(
                        "Already in staffing plan"
                        if duplicate
                        else "Add to staffing plan",
                        key="add",
                        type="primary",
                        width="stretch",
                        disabled=duplicate,
                    ):
                        location = (
                            place
                            if place != "Custom coordinates"
                            else f"{event['latitude']:.4f}, {event['longitude']:.4f}"
                        )
                        name = f"{label(event['event_cause'])} · {location} · {calendar.day_abbr[event['day_of_week']]} {event['hour']:02d}:00 · {calendar.month_abbr[event['month_num']]} · {label(event['veh_type'])}"
                        queue.append({"name": name, "event": event, "result": r})
                        st.rerun()
                    explanation(r, event)
        if r is not None:
            with st.container(key="coverage"):
                st.html('<div class="titleline">Local coverage</div>')
                map_col, dist_col = st.columns([1.4, 1], gap="medium")
                map_col.html(
                    embed_svg(
                        footprint(
                            bundle["cells"], event["latitude"], event["longitude"]
                        )
                    )
                )
                with dist_col:
                    st.write("**Distance to reference points**")
                    st.caption(
                        f"{event['latitude']:.5f}° N, {event['longitude']:.5f}° E · Straight-line distance"
                    )
                    distances = [
                        (
                            haversine_km(event["latitude"], event["longitude"], y, x),
                            label(k),
                        )
                        for k, (y, x) in HOTSPOTS.items()
                    ]
                    for km, name in sorted(distances):
                        st.html(
                            f'<div class="spaced"><span class="quiet">{name}</span><span class="detailtext">{km:.1f} km</span></div>'
                        )
                if st.toggle(
                    "Show street map",
                    help="May request map tiles for this area from a third party.",
                ):
                    st.map(
                        pd.DataFrame(
                            [{"lat": event["latitude"], "lon": event["longitude"]}]
                        ),
                        zoom=12,
                        height=290,
                    )
    with plan:
        planning(queue)
    with report:
        performance(metrics)


if __name__ == "__main__":
    main()
