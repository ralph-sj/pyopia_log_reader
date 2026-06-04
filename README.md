# PyOPIA log analyser

A small [Streamlit](https://streamlit.io) app for making sense of **PyOPIA
realtime processing logs**. Its headline view shows **how long processing
takes per image as a function of the number of particles found**, with
supporting views for throughput, distributions and queue backlog.

![tabs: Time vs particles · Throughput · Distributions · Queue backlog · Data]

## What it does

The PyOPIA realtime pipeline logs one line per event. This tool parses that
stream and reconstructs a tidy, per-image table by matching up three kinds of
line:

| Log line | What it gives us |
| --- | --- |
| `Starting processing: D…silc` | start of an image |
| `  169 particles found` | particle count for that image |
| `1.7% saturation` | image saturation |
| `Completed D…silc in 27.4s` | processing duration |

From that it derives, per completed image:

- **`duration_s`** — processing time (from the `Completed … in Xs` line)
- **`particles`** — number of particles found (blank for frames skipped while
  the background model is still being built)
- **`saturation_pct`** — image saturation
- **`lag_s`** — gap between the image being *captured* (from the timestamp in
  the `.silc` filename) and finishing processing
- **`queue_backlog`** — how many images had arrived but not yet been processed
  at the moment each image completed

### Views

1. **Time vs particles** — scatter of processing time against particle count,
   coloured by saturation, with a least-squares fit, Pearson *r* and *R²*.
2. **Throughput** — processing time per image over the run, and images
   completed per minute.
3. **Distributions** — histograms of processing time and particle counts, plus
   a summary-statistics table.
4. **Queue backlog** — backlog and real-time lag over the run, and cumulative
   images arrived vs processed (a widening gap means the pipeline is falling
   behind).
5. **Data** — the full per-image table, downloadable as CSV.

## Project layout

```
pyopia_tools/
├── app.py                 # Streamlit UI
├── log_parser.py          # log → tidy tables (importable & unit-testable)
├── requirements.txt
├── .gitignore
├── README.md
└── sample_data/
    └── realtime_sample.log
```

## Setup

Requires Python 3.9+.

```bash
# from the project folder
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Streamlit opens a browser tab (usually <http://localhost:8501>). The app loads
the **bundled sample log** by default — untick *Use bundled sample log* and use
the uploader in the sidebar to analyse your own `*.log` file.

## Use the parser on its own

`log_parser.py` works standalone, which is handy for scripting or notebooks:

```bash
python3 log_parser.py path/to/your.log
```

```python
from log_parser import parse

parsed = parse(open("path/to/your.log").read())
parsed.images.to_csv("timings.csv", index=False)   # tidy per-image table
print(parsed.meta)                                  # run summary
```

## Notes

- Lines the parser doesn't recognise are ignored, so a log from a run that is
  still in progress parses fine (the final, not-yet-completed image is simply
  left out until its `Completed …` line appears).
- The first few frames of a run are usually **skipped** while PyOPIA builds its
  background model. These have a sub-second duration and no particle count;
  they're hidden by default and can be shown with the sidebar toggle.
