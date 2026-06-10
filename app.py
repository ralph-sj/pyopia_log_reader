"""Streamlit app for exploring PyOPIA realtime processing logs.

Run with::

    streamlit run app.py

The headline view answers the question "how long does processing take per
image as a function of the number of particles found?", with several
supporting views (throughput, distributions, queue backlog).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from log_parser import parse

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "realtime_sample.log"

st.set_page_config(page_title="PyOPIA log analyser", page_icon="🔬", layout="wide")


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_from_text(text: str):
    parsed = parse(text)
    return parsed.images, parsed.file_events, parsed.meta


def get_log_text() -> tuple[str, str] | tuple[None, None]:
    """Return (label, text) for the chosen log, or (None, None)."""
    st.sidebar.header("Log source")
    uploaded = st.sidebar.file_uploader("Upload a PyOPIA log", type=["log", "txt"])
    use_sample = st.sidebar.checkbox(
        "Use bundled sample log", value=uploaded is None
    )

    if uploaded is not None and not use_sample:
        return uploaded.name, uploaded.getvalue().decode("utf-8", errors="replace")
    if use_sample and SAMPLE_PATH.exists():
        return SAMPLE_PATH.name, SAMPLE_PATH.read_text()
    if uploaded is not None:
        return uploaded.name, uploaded.getvalue().decode("utf-8", errors="replace")
    return None, None


def fit_line(x: np.ndarray, y: np.ndarray):
    """Return slope, intercept, Pearson r and R² for a least-squares fit."""
    if len(x) < 2 or np.all(x == x[0]):
        return None
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return slope, intercept, r, r ** 2


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
st.title("🔬 PyOPIA realtime log analyser")
st.caption(
    "Parse a PyOPIA realtime processing log and explore how processing time "
    "relates to the number of particles found per image."
)

label, text = get_log_text()
if text is None:
    st.info("Upload a log file or tick **Use bundled sample log** in the sidebar to begin.")
    st.stop()

images, events, meta = load_from_text(text)

if images.empty:
    st.error(
        "No completed images were found in this log. Make sure it contains "
        "`Completed ... in Xs` lines from the PyOPIA realtime pipeline."
    )
    st.stop()

# Sidebar filters
st.sidebar.header("Filters")
include_skipped = st.sidebar.checkbox(
    "Include skipped images (no particle measurement)",
    value=False,
    help="Early frames are skipped while the background model is still being "
    "built. They have a very short duration and no particle count.",
)

measured = images[~images["skipped"]].copy()
view = images if include_skipped else measured

st.success(f"Loaded **{label}** — {len(images)} completed images "
           f"({len(measured)} with a particle measurement).")

# --- headline metrics -----------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Images completed", len(images))
c2.metric("Median time / image", f"{view['duration_s'].median():.1f} s")
if not measured.empty:
    c3.metric("Median particles", f"{measured['particles'].median():.0f}")
    fit = fit_line(measured["particles"].to_numpy(float),
                   measured["duration_s"].to_numpy(float))
    c4.metric("Time–particles correlation r",
              f"{fit[2]:.2f}" if fit else "n/a")

tab_main, tab_through, tab_dist, tab_backlog, tab_data = st.tabs(
    ["⏱️ Time vs particles", "📈 Throughput", "📊 Distributions",
     "📦 Queue backlog", "🗂️ Data"]
)

# --------------------------------------------------------------------------
# Tab 1 — the headline relationship
# --------------------------------------------------------------------------
with tab_main:
    st.subheader("Processing time as a function of particle count")
    if measured.empty:
        st.warning("No images with a particle measurement in this log.")
    else:
        x = measured["particles"].to_numpy(float)
        y = measured["duration_s"].to_numpy(float)
        fig = px.scatter(
            measured,
            x="particles",
            y="duration_s",
            color="saturation_pct",
            color_continuous_scale="Viridis",
            hover_data=["filename", "lag_s", "queue_backlog"],
            labels={
                "particles": "Particles found",
                "duration_s": "Processing time (s)",
                "saturation_pct": "Saturation %",
            },
        )
        fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))

        fit = fit_line(x, y)
        if fit:
            slope, intercept, r, r2 = fit
            xs = np.linspace(x.min(), x.max(), 50)
            fig.add_trace(
                go.Scatter(
                    x=xs, y=slope * xs + intercept, mode="lines",
                    name="Least-squares fit",
                    line=dict(color="crimson", dash="dash"),
                )
            )
            st.markdown(
                f"**Fit:** time ≈ {slope:.3f} s/particle × particles "
                f"+ {intercept:.1f} s &nbsp;•&nbsp; "
                f"Pearson r = {r:.2f}, R² = {r2:.2f}"
            )
        fig.update_layout(height=520, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Each point is one image. Colour shows image saturation. "
            "Hover for filename, real-time lag and queue backlog."
        )

# --------------------------------------------------------------------------
# Tab 2 — throughput over time
# --------------------------------------------------------------------------
with tab_through:
    st.subheader("Processing time over the course of the run")
    fig = px.bar(
        view, x="completed_time", y="duration_s",
        hover_data=["filename", "particles"],
        labels={"completed_time": "Completed at", "duration_s": "Processing time (s)"},
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Throughput (images completed per minute)")
    per_min = (
        view.set_index("completed_time")
        .resample("1min")
        .size()
        .rename("images_completed")
        .reset_index()
    )
    fig2 = px.line(
        per_min, x="completed_time", y="images_completed", markers=True,
        labels={"completed_time": "Time", "images_completed": "Images / min"},
    )
    fig2.update_layout(height=320)
    st.plotly_chart(fig2, use_container_width=True)
    cumulative_dt = (meta["end"] - meta["start"]).total_seconds() / 60 if meta["start"] else 0
    if cumulative_dt:
        st.caption(
            f"Run spanned {cumulative_dt:.1f} min; mean throughput "
            f"{len(view) / cumulative_dt:.1f} images/min."
        )

# --------------------------------------------------------------------------
# Tab 3 — distributions
# --------------------------------------------------------------------------
with tab_dist:
    d1, d2 = st.columns(2)
    with d1:
        st.subheader("Processing time")
        fig = px.histogram(view, x="duration_s", nbins=20,
                           labels={"duration_s": "Processing time (s)"})
        fig.update_layout(height=360, bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)
    with d2:
        st.subheader("Particles per image")
        if measured.empty:
            st.info("No particle measurements to plot.")
        else:
            fig = px.histogram(measured, x="particles", nbins=20,
                               labels={"particles": "Particles found"})
            fig.update_layout(height=360, bargap=0.05)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cumulative distribution of particles per image")
    if measured.empty:
        st.info("No particle measurements to plot.")
    else:
        fig = px.ecdf(
            measured, x="particles", ecdfnorm="percent", markers=True,
            labels={"particles": "Particles found",
                    "percent": "% of images at or below"},
        )
        fig.update_traces(line=dict(width=2))
        fig.update_layout(
            height=380,
            yaxis_title="% of images at or below",
            yaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Read off any particle count to see the percentage of images with "
            "that many particles or fewer (the empirical cumulative distribution)."
        )

    st.subheader("Cumulative share of total particles")
    if measured.empty:
        st.info("No particle measurements to plot.")
    else:
        # For each particle count, what fraction of ALL particles live in
        # images with that many particles or fewer (a particle-weighted CDF).
        grouped = (
            measured.groupby("particles")["particles"]
            .sum()
            .sort_index()
        )
        cum_pct = grouped.cumsum() / grouped.sum() * 100
        weighted = pd.DataFrame(
            {"particles": cum_pct.index, "cum_particle_pct": cum_pct.values}
        )
        fig = px.line(
            weighted, x="particles", y="cum_particle_pct", markers=True,
            labels={"particles": "Particles found",
                    "cum_particle_pct": "% of all particles at or below"},
        )
        fig.update_traces(line=dict(width=2))
        fig.update_layout(
            height=380,
            yaxis_title="% of all particles at or below",
            yaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Particle-weighted cumulative distribution: read off a particle "
            "count to see what percentage of the total particle population is "
            "contained in images with that many particles or fewer. Compared "
            "with the chart above, this is pulled towards the high-count images "
            "because they hold disproportionately many particles."
        )

    st.subheader("Summary statistics")
    cols = ["duration_s", "particles", "saturation_pct", "lag_s", "queue_backlog"]
    summary = view[cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    summary = summary.rename(columns={"50%": "median"}).round(2)
    st.dataframe(summary, use_container_width=True)

# --------------------------------------------------------------------------
# Tab 4 — queue backlog / real-time lag
# --------------------------------------------------------------------------
with tab_backlog:
    st.subheader("Queue backlog and real-time lag")
    st.caption(
        "Backlog = images that have arrived but not yet been processed at the "
        "moment each image completes. Lag = time between an image being "
        "captured and finishing processing."
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=view["completed_time"], y=view["queue_backlog"],
        name="Queue backlog (images)", mode="lines+markers",
    ))
    fig.add_trace(go.Scatter(
        x=view["completed_time"], y=view["lag_s"],
        name="Real-time lag (s)", mode="lines+markers", yaxis="y2",
    ))
    fig.update_layout(
        height=440,
        xaxis_title="Completed at",
        yaxis=dict(title="Queue backlog (images)"),
        yaxis2=dict(title="Lag (s)", overlaying="y", side="right"),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    if len(events):
        st.subheader("Cumulative files arrived vs processed")
        arrived = (
            events[events["event"].isin(["queued", "detected", "started"])]
            .drop_duplicates("filename")
            .sort_values("time")
        )
        arrived_cum = pd.DataFrame({
            "time": arrived["time"], "count": range(1, len(arrived) + 1),
            "series": "Arrived",
        })
        done = events[events["event"] == "completed"].sort_values("time")
        done_cum = pd.DataFrame({
            "time": done["time"], "count": range(1, len(done) + 1),
            "series": "Processed",
        })
        cum = pd.concat([arrived_cum, done_cum], ignore_index=True)
        fig2 = px.line(cum, x="time", y="count", color="series", markers=False,
                       labels={"time": "Time", "count": "Cumulative images"})
        fig2.update_layout(height=360)
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "A widening gap between the two lines means the pipeline is falling "
            "behind the rate at which images arrive."
        )

# --------------------------------------------------------------------------
# Tab 5 — data table + download
# --------------------------------------------------------------------------
with tab_data:
    st.subheader("Per-image table")
    show_cols = [
        "image_index", "filename", "capture_time", "completed_time",
        "duration_s", "particles", "saturation_pct", "lag_s",
        "queue_backlog", "skipped",
    ]
    st.dataframe(images[show_cols], use_container_width=True, hide_index=True)

    csv = images[show_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download as CSV", data=csv,
        file_name="pyopia_image_timings.csv", mime="text/csv",
    )
