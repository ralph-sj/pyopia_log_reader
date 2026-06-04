"""Parser for PyOPIA realtime processing logs.

The realtime pipeline writes one line per event, e.g.::

    2026-06-03 11:25:37 INFO MainProcess [realtime._worker_loop] Starting processing: D20260603T112533.006026.silc
    2026-06-03 11:25:40 INFO MainProcess [process.measure_particles]   169 particles found
    2026-06-03 11:26:05 INFO MainProcess [realtime._worker_loop] Completed D20260603T112533.006026.silc in 27.4s

This module turns that stream into tidy tables:

* ``parse_images``  -> one row per *completed* image, with the processing
  duration, the number of particles found, saturation, and queue backlog.
* ``parse_file_events`` -> the raw timeline of queued / detected / started /
  completed events, used for throughput and backlog views.

The parser is deliberately tolerant: lines it does not recognise are ignored,
so it also copes with partially-written logs from a run still in progress.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import pandas as pd

# --- regular expressions -------------------------------------------------

# Leading "2026-06-03 11:25:37" timestamp on (almost) every line.
_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+"
    r"(?P<level>\w+)\s+\S+\s+\[(?P<source>[^\]]+)\]\s+(?P<msg>.*)$"
)

# A silc capture filename, e.g. D20260603T112533.006026.silc
_SILC_RE = re.compile(r"(D(?P<stamp>\d{8}T\d{6}\.\d+))\.silc")

_STARTING_RE = re.compile(r"Starting processing:\s+(?P<name>\S+)")
_COMPLETED_RE = re.compile(r"Completed\s+(?P<name>\S+)\s+in\s+(?P<dur>[\d.]+)s")
_PARTICLES_RE = re.compile(r"(?P<n>\d+)\s+particles found")
_SATURATION_RE = re.compile(r"(?P<pct>[\d.]+)%\s+saturation")
_DETECTED_RE = re.compile(r"New file detected:\s+(?P<name>\S+)")
_QUEUED_RE = re.compile(r"Existing file queued:\s+(?P<name>\S+)")

_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _parse_capture_time(filename: str) -> datetime | None:
    """Recover the acquisition timestamp embedded in a .silc filename."""
    m = _SILC_RE.search(filename)
    if not m:
        return None
    try:
        return datetime.strptime(m.group("stamp"), "%Y%m%dT%H%M%S.%f")
    except ValueError:
        return None


def _basename(name: str) -> str:
    """Strip any directory prefix (``images/D...silc`` -> ``D...silc``)."""
    return name.rsplit("/", 1)[-1]


@dataclass
class _Record:
    filename: str
    start_time: datetime | None = None
    completed_time: datetime | None = None
    duration_s: float | None = None
    particles: int | None = None
    saturation_pct: float | None = None


@dataclass
class ParsedLog:
    """Container for the two tidy tables extracted from a log."""

    images: pd.DataFrame
    file_events: pd.DataFrame
    meta: dict = field(default_factory=dict)


def _iter_lines(source) -> Iterable[str]:
    if isinstance(source, str):
        yield from source.splitlines()
    else:  # file-like / list of lines
        for line in source:
            yield line.rstrip("\n")


def parse(source) -> ParsedLog:
    """Parse a log given as a string, list of lines, or file-like object."""
    records: list[_Record] = []
    current: _Record | None = None

    # first time each distinct capture file is *seen* in the log (queued or
    # detected) — used to estimate how many files were waiting in the queue.
    first_seen: dict[str, datetime] = {}
    events: list[dict] = []

    for raw in _iter_lines(source):
        m = _LINE_RE.match(raw)
        if not m:
            continue
        ts = datetime.strptime(m.group("ts"), _TS_FMT)
        msg = m.group("msg")

        # --- queue / detection events ------------------------------------
        q = _QUEUED_RE.search(msg)
        d = _DETECTED_RE.search(msg)
        if q or d:
            name = _basename((q or d).group("name"))
            events.append(
                {"time": ts, "filename": name,
                 "event": "queued" if q else "detected"}
            )
            first_seen.setdefault(name, ts)
            continue

        # --- start of an image -------------------------------------------
        s = _STARTING_RE.search(msg)
        if s:
            name = _basename(s.group("name"))
            current = _Record(filename=name, start_time=ts)
            records.append(current)
            events.append({"time": ts, "filename": name, "event": "started"})
            first_seen.setdefault(name, ts)
            continue

        # --- particles / saturation belong to the in-flight image --------
        if current is not None:
            p = _PARTICLES_RE.search(msg)
            if p and "particles found" in msg:
                current.particles = int(p.group("n"))
                continue
            sat = _SATURATION_RE.search(msg)
            if sat:
                current.saturation_pct = float(sat.group("pct"))
                continue

        # --- completion ---------------------------------------------------
        c = _COMPLETED_RE.search(msg)
        if c:
            name = _basename(c.group("name"))
            dur = float(c.group("dur"))
            rec = current if (current and current.filename == name) else None
            if rec is None:
                rec = _Record(filename=name)
                records.append(rec)
            rec.completed_time = ts
            rec.duration_s = dur
            events.append({"time": ts, "filename": name, "event": "completed"})
            current = None
            continue

    images = _build_images_frame(records, first_seen)
    file_events = pd.DataFrame(events)
    if not file_events.empty:
        file_events = file_events.sort_values("time").reset_index(drop=True)

    meta = {
        "n_completed": int(images["completed_time"].notna().sum()) if not images.empty else 0,
        "n_records": len(records),
        "n_files_seen": len(first_seen),
        "start": images["start_time"].min() if not images.empty else None,
        "end": images["completed_time"].max() if not images.empty else None,
    }
    return ParsedLog(images=images, file_events=file_events, meta=meta)


def _build_images_frame(records, first_seen) -> pd.DataFrame:
    rows = []
    # ordered list of (capture-file -> first seen) for backlog counting
    seen_times = sorted(first_seen.values())
    completed_times = sorted(
        r.completed_time for r in records if r.completed_time is not None
    )

    import bisect

    for r in records:
        capture = _parse_capture_time(r.filename)
        lag = None
        if r.completed_time is not None and capture is not None:
            lag = (r.completed_time - capture).total_seconds()

        backlog = None
        if r.completed_time is not None:
            seen_by_now = bisect.bisect_right(seen_times, r.completed_time)
            done_by_now = bisect.bisect_right(completed_times, r.completed_time)
            backlog = max(seen_by_now - done_by_now, 0)

        rows.append(
            {
                "filename": r.filename,
                "capture_time": capture,
                "start_time": r.start_time,
                "completed_time": r.completed_time,
                "duration_s": r.duration_s,
                "particles": r.particles,
                "saturation_pct": r.saturation_pct,
                "skipped": r.particles is None,
                "lag_s": lag,
                "queue_backlog": backlog,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # keep only rows that actually completed; order by completion
    df = df[df["completed_time"].notna()].copy()
    df = df.sort_values("completed_time").reset_index(drop=True)
    df["image_index"] = range(1, len(df) + 1)
    return df


if __name__ == "__main__":  # pragma: no cover - simple CLI smoke test
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/realtime_sample.log"
    with open(path) as fh:
        parsed = parse(fh)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(parsed.images[
        ["filename", "duration_s", "particles", "saturation_pct",
         "lag_s", "queue_backlog", "skipped"]
    ].to_string(index=False))
    print("\nMeta:", parsed.meta)
