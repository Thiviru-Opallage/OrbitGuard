# OrbitGuard mission archive console. Direction key 670e9e7d.
# The main trace pairs telemetry with error evidence, and keeps playback within reach.
import base64
import json
import os
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from dashboard.charts import telemetry
from orbitguard.alerts import severity
from orbitguard.data import catalog
from orbitguard.replay import Replay

HOME = Path(__file__).resolve().parent
DATA = Path(os.getenv("ORBITGUARD_DATA", "data/telemanom"))
ARTIFACTS = Path(os.getenv("ORBITGUARD_ARTIFACTS", "artifacts"))
if not ARTIFACTS.exists() and not os.getenv("ORBITGUARD_ARTIFACTS"):
    ARTIFACTS = HOME.parent / "checkpoints"
MISSIONS = {"SMAP": "SMAP satellite", "MSL": "Curiosity rover"}
METHODS = {"forecast": "LSTM forecaster", "autoencoder": "LSTM autoencoder"}

st.set_page_config(
    page_title="OrbitGuard | Mission Monitor", layout="wide", initial_sidebar_state="auto"
)
st.html(f"<style>{(HOME / 'console.css').read_text(encoding='utf-8')}</style>")


@st.cache_data
def mission_art():
    image = HOME / "mission.webp"
    return base64.b64encode(image.read_bytes()).decode() if image.is_file() else ""


@st.cache_resource(max_entries=6, show_spinner=False)
def load_replay(channel, method, model_modified, telemetry_modified):
    torch.set_num_threads(int(os.getenv("ORBITGUARD_TORCH_THREADS", "2")))
    return Replay.from_files(DATA, ARTIFACTS, channel, method)


def banner():
    art = mission_art()
    image = f'<img alt="" class="og-hero-art" src="data:image/webp;base64,{art}">' if art else ""
    st.html(f"""
    <header class="og-hero">{image}
      <div class="og-hero-copy"><h1>Mission Monitor</h1>
        <p>Spacecraft telemetry and anomaly detection</p>
        <p class="og-source">NASA Telemanom · Historical archive</p>
      </div>
    </header>
    """)


with st.sidebar:
    st.html(
        '<div class="og-brand"><span class="og-brand-mark" aria-hidden="true"></span>'
        "<strong>OrbitGuard</strong></div>"
    )
    st.caption("Experimental health monitoring")
    st.divider()

banner()
try:
    channels = catalog(DATA)
except (FileNotFoundError, ValueError):
    channels = {}
available = {
    name: item
    for name, item in channels.items()
    if (ARTIFACTS / name / "detector.pt").is_file() and (DATA / "test" / f"{name}.npy").is_file()
}
if not available:
    st.subheader("Load mission telemetry")
    st.write("Download two NASA channels to use the bundled OrbitGuard checkpoints.")
    st.code("python -m orbitguard.cli fetch --channels P-1 M-1", language="bash")
    st.caption("Experimental spacecraft health-monitoring software. Not flight-certified.")
    st.stop()

with st.sidebar:
    source = st.selectbox(
        "Mission",
        [key for key in MISSIONS if any(c.mission == key for c in available.values())],
        format_func=MISSIONS.get,
    )
    channel = st.selectbox(
        "Telemetry channel",
        [name for name, item in available.items() if item.mission == source],
    )
    method = st.selectbox("Alert model", list(METHODS), format_func=METHODS.get)
    st.divider()
    view = st.radio("Workspace", ["Telemetry replay", "Model evaluation"])

if view == "Model evaluation":
    st.sidebar.caption("Not flight-certified mission control software.")
    st.subheader("Held-out benchmark")
    report_path = ARTIFACTS / channel / "evaluation.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        scores = pd.DataFrame(report["metrics"]).T.rename_axis("Method")
        st.caption(
            f"{channel} · {report['test_samples']:,} test samples ·"
            f" checkpoint {report['model_version'][:8]}"
        )
        st.dataframe(scores.round(4), width="stretch")
        st.download_button("Download evaluation JSON", report_path.read_bytes(), "evaluation.json")
        st.caption("PR-AUC uses average precision. Confirmation latency is measured in samples.")
    else:
        st.info("Run training with evaluation to generate this channel’s benchmark.")
    st.stop()

try:
    replay = load_replay(
        channel,
        method,
        (ARTIFACTS / channel / "detector.pt").stat().st_mtime_ns,
        (DATA / "test" / f"{channel}.npy").stat().st_mtime_ns,
    )
except (OSError, ValueError, RuntimeError) as error:
    st.error(f"OrbitGuard could not load this channel. Check the data and checkpoint. {error}")
    st.stop()

total = len(replay.samples)
identity = (channel, method, replay.detector.version)
if st.session_state.get("replay_identity") != identity:
    st.session_state.replay_identity = identity
    st.session_state.cursor = min(total, 480)
    st.session_state.playing = False
if st.session_state.pop("replay_finished", False):
    st.session_state.playing = False

with st.sidebar:
    st.divider()
    st.subheader("Playback")
    playing = st.toggle("Play replay", key="playing")
    speed = st.select_slider("Samples per second", options=[16, 32, 64, 128, 256], value=64)
    span = st.selectbox("Visible samples", [240, 480, 960, 1920], index=1)
    show_labels = st.checkbox("Show expert annotations")
    st.button(
        "Step +32 samples",
        width="stretch",
        disabled=playing,
        on_click=lambda: st.session_state.update(cursor=min(total, st.session_state.cursor + 32)),
    )
    st.button(
        "Restart replay",
        width="stretch",
        on_click=lambda: st.session_state.update(cursor=1, playing=False),
    )
    with st.form("seek"):
        target = st.number_input("Go to sample", min_value=0, max_value=total - 1, value=0)
        if st.form_submit_button("Go", width="stretch"):
            st.session_state.cursor = target + 1
    st.caption("Sample indices represent anonymized archive time.")
    st.caption("Not flight-certified mission control software.")


def visible_events(cursor):
    events = []
    for event in replay.events:
        if event.detected_at >= cursor:
            break
        observed = replay.samples.iloc[event.start : min(event.end + 1, cursor)]
        flags = observed.index[observed.alert]
        end = int(flags[-1])
        ratio = float(observed.loc[:end, "ratio"].max())
        events.append({"start": event.start, "end": end, "severity": severity(ratio)})
    return events


@st.fragment(run_every=1.0 if playing else None)
def monitor():
    if playing:
        st.session_state.cursor = min(total, st.session_state.cursor + speed)
        if st.session_state.cursor == total:
            st.session_state.replay_finished = True
            st.rerun()
    cursor = st.session_state.cursor
    frame = replay.samples.iloc[max(0, cursor - span) : cursor]
    row = frame.iloc[-1]
    events = visible_events(cursor)
    ratio = f"{row.ratio:.2f}×" if np.isfinite(row.ratio) else "—"
    status = row.severity
    state = "Complete" if cursor == total else "Playing" if playing else "Paused"
    readouts = [
        ("Replay position", f"{cursor:,} / {total:,}", ""),
        ("Grouped alerts", f"{len(events):,}", ""),
        ("Score / threshold", ratio, ""),
        ("Current severity", status, f"og-{status.lower()}"),
    ]
    tiles = "".join(
        f'<div class="og-readout"><span class="og-label">{label}</span>'
        f'<strong class="og-value og-mono {color}">{value}</strong></div>'
        for label, value, color in readouts
    )
    st.html(f'<section class="og-rail" aria-label="Current telemetry status">{tiles}</section>')
    st.progress(cursor / total, text=f"{MISSIONS[source]} · {channel} · Replay {state.lower()}")
    left, right = st.columns([3, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("Telemetry trace")
        labels = available[channel].intervals if show_labels else ()
        st.plotly_chart(
            telemetry(frame, events, labels),
            width="stretch",
            theme=None,
            config={"displaylogo": False, "scrollZoom": False},
            key="telemetry_trace",
        )
        st.caption("Shaded bands mark grouped alerts above and expert annotations below.")
        with st.expander("View plotted samples"):
            st.dataframe(frame, width="stretch")
    with right, st.container(border=True):
        st.subheader("Recent alerts")
        if events:
            items = "".join(
                f'<div class="og-event"><span>{event["start"]:,}–{event["end"]:,}</span>'
                f'<strong class="og-{event["severity"].lower()}">{escape(event["severity"])}</strong></div>'
                for event in reversed(events[-4:])
            )
        else:
            items = "<p>No confirmed alerts in the released samples.</p>"
        st.html(f'<div class="og-events">{items}</div>')
        with st.expander("All released alerts"):
            st.dataframe(
                pd.DataFrame(events, columns=["start", "end", "severity"]), width="stretch"
            )
        st.divider()
        st.subheader("Score evidence")
        st.caption(f"Sample {cursor - 1:,} · {METHODS[method]}")
        contributors = replay.contributions(cursor - 1)
        if contributors:
            for item in contributors[:3]:
                st.progress(item["share"], text=f"{item['feature']} · {item['share']:.0%}")
        else:
            st.caption("Evidence appears after a scored observation.")
        st.caption(
            "Residual contributions describe model error. They do not identify a failure cause."
        )


monitor()
