"""Small offline graphics. Map coordinates are projected locally, with north up."""

import re
from base64 import b64encode
from html import escape

from app.features import HOTSPOTS
from app.geography import GRID

NAMES = {
    "mg_road": "MG Road",
    "bmtc_bus": "BMTC bus",
    "ksrtc_bus": "KSRTC bus",
    "lcv": "Light commercial vehicle",
    "vip_movement": "VIP movement",
    "pot_holes": "Potholes",
    "water_logging": "Waterlogging",
    "fog / low visibility": "Fog or low visibility",
}


def label(name):
    return NAMES.get(name, name.replace("_", " ").capitalize())


def footprint(cells, lat, lon):
    # Use a local equirectangular projection at Bengaluru's latitude.
    y0, x0 = (12.969, 77.625)
    y0 = min(lat + 0.068, max(lat - 0.068, y0))
    x0 = min(lon + 0.152, max(lon - 0.152, x0))

    def point(y, x):
        return round(320 + 1645 * (x - x0), 2), round(163 - 1688 * (y - y0), 2)

    marks = []
    for y, x, _, _ in cells:
        u, v = point(y / GRID, x / GRID)
        if 0 <= u <= 640 and 0 <= v <= 326:
            marks.append(f'<circle cx="{u}" cy="{v}" r="3.1" fill="#537c8b"/>')
    offsets = {
        "mg_road": (13, -15),
        "silk_board": (12, 21),
        "hebbal": (12, -9),
        "marathahalli": (12, 18),
        "whitefield": (10, -11),
        "electronic_city": (10, 16),
    }
    for name, (y, x) in HOTSPOTS.items():
        u, v = point(y, x)
        if not (12 < u < 625 and 16 < v < 306):
            continue
        dx, dy = offsets[name]
        if u > 520:
            dx = -10
        anchor = "end" if dx < 0 else "start"
        marks.append(
            f'<circle cx="{u}" cy="{v}" r="5" fill="#63dbc0" stroke="#103849" stroke-width="2"/>'
            f'<text x="{u + dx}" y="{v + dy}" text-anchor="{anchor}" font-size="14" font-weight="550" stroke="#0e3040" stroke-width="4" paint-order="stroke" fill="#dcf0f2">{escape(label(name))}</text>'
        )
    a, b = point(lat, lon)
    return f"""<div class="geo"><svg viewBox="0 0 640 326" role="img" aria-label="Coverage grid, north up. Event at {lat:.5f}, {lon:.5f}">
        <defs><pattern id="grid" width="42" height="42" patternUnits="userSpaceOnUse"><path d="M 42 0 L 0 0 0 42" fill="none" stroke="#204452" stroke-width="1"/></pattern></defs>
        <rect width="640" height="326" fill="url(#grid)"/>
        {"".join(marks)}
        <circle cx="{a}" cy="{b}" r="19" fill="#ffb554" opacity=".25"/>
        <circle cx="{a}" cy="{b}" r="8" stroke="#fff" stroke-width="3" fill="#ffae49"/>
        <path d="M608 41 L614 22 L620 41 L614 37 Z" fill="#aac5ce"/>
        <text x="614" y="57" text-anchor="middle" font-size="13" fill="#c6dee6">N</text>
        <path d="M20 298 v6 h76 v-6" stroke="#bcd2dc" stroke-width="2" fill="none"/>
        <text x="58" y="292" text-anchor="middle" font-size="13" fill="#bcd2dc">5 km</text>
        </svg></div>
        <div class="legend"><span><i style="background:#ed9630"></i>Incident</span><span><i style="background:#008877"></i>Hotspot</span><span><i style="background:#537c8b"></i>Coverage cells</span></div>"""


def summary(r, baseline):
    score = r["estimated_severity_score"]
    c = r["closure_score"]
    t = r["closure_threshold"]
    flagged = r["predicted_road_closure"]
    risk_style = " review" if score > 7 else ""
    duration = round(60 * r["predicted_duration_hours"])
    time_text = (
        f"{duration // 60}h {duration % 60:02d}m"
        if duration >= 60
        else f"{duration} min"
    )
    return f"""
    <div class="spaced"><div class="titleline">Response estimate</div><span class="badge{risk_style}">{r["risk_level"]} risk · {score}/11</span></div>
    <div class="facts">
      <div class="fact"><div class="quiet">Officers</div><div class="value">{r["recommended_officers"]}</div><div class="quiet">Rule estimate</div></div>
      <div class="fact"><div class="quiet">Priority</div><div class="value">{r["predicted_priority"]}</div><div class="quiet">Score for high {r["priority_score"]:.0%}</div></div>
      <div class="fact"><div class="quiet">Duration</div><div class="value">{time_text}</div><div class="quiet">{"Historical median" if baseline else "Model estimate"}</div></div>
    </div>
    <div style="margin-top:17px" class="spaced"><div class="detailtext">Road closure review</div>
    <span class="badge{" review" if flagged else ""}">{"Flagged" if flagged else "Below threshold"}</span></div>
    <div class="bar"><div class="score" style="width:{100 * c:.3f}%"></div><div class="tick" style="left:{100 * t:.3f}%"></div></div>
    <div class="spaced"><div class="quiet">Model score {c:.1%}</div><div class="quiet">Threshold {t:.1%}</div></div>
    <div class="details"><div class="quiet">Barricading</div><div class="detailtext">{"Review with dispatcher" if flagged else "No automatic flag"}</div></div>
    <div class="details"><div><div class="quiet">Station suggestion</div><div class="detailtext">{escape(r["recommended_police_station"])}</div><div class="quiet">{escape(r["station_assignment_method"])}</div></div>
    <div style="text-align:right"><div class="quiet">Inferred corridor</div><div class="detailtext">{escape(r["detected_corridor"])}</div></div></div>
    """


def embed_svg(html):
    """Streamlit sanitizes inline SVG elements. Keep the graphic as a static image."""

    def to_img(match):
        payload = match.group().replace(
            "<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1
        )
        encoded = b64encode(payload.encode()).decode()
        alt = "Bengaluru incident coverage" if "640 326" in payload else ""
        return f'<img alt="{alt}" src="data:image/svg+xml;base64,{encoded}">'

    return re.sub(r"<svg .*?</svg>", to_img, html, flags=re.DOTALL)
