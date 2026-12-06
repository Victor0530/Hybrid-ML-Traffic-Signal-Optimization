# Adaptive Signal Lab

The Streamlit demonstration app. It has four views:

- **Overview** — the project question and headline comparison.
- **Live run** — run fixed, actuated, RL-only or hybrid on a fresh demo seed and
  watch the intersection update from SUMO lane geometry.
- **Forecast** — inspect a frozen XGBoost/F4 300 s-ahead prediction and the exact
  feature row the hybrid controller receives.
- **Results** — the official held-out table, paired bootstrap intervals and the
  negative hybrid result.

The 3D traffic signal is the primary navigation: green → Live run, amber →
Forecast, red → Results, pole → Overview. A native segmented control is always
available as the keyboard/accessibility fallback.

## Run locally

From the repository root:

```powershell
.venv\Scripts\Activate.ps1
pip install -r demo/requirements-demo.txt
streamlit run demo/app.py
```

Eclipse SUMO must be installed for live runs. The app still opens without SUMO:
Forecast, Results and recorded replays are self-contained.

## Frozen assets

`demo/assets/` contains only the small demo files needed by a cloud clone:

```text
demo/assets/
  MANIFEST.json
  results/          # final_summary.csv, final_paired.csv
  forecast/         # test predictions, feature sample, model card
  replays/          # gzipped 300 s / 600 s recordings
  checkpoints/      # selected RL-only, hybrid and XGBoost artifacts (~1.2 MB)
```

`models/`, `results/` and `data/` remain gitignored. `demo/assets/` is generated
from the frozen final artifacts with:

```powershell
python -m demo.build_assets
```

This copies the official tables and selected checkpoints and derives the
forecast page's test predictions. It does not retrain or reselect a model.

## Recorded replays

Replays let the app demonstrate a run where SUMO or checkpoints are unavailable:

```powershell
python -m demo.record_replays
```

The default command records all four controllers on the four demo seeds at 300 s. Add
`--durations 600` or limit `--controllers`/`--seeds` for a smaller bundle. The
recordings are gzipped JSON and are regenerated only from the selected agents.

## Demo seed policy

Live and replay episodes use **9001–9004** only. The reserved held-out seeds
**6000–6003** are rejected in code and are never used by the demo. Demo episodes
are illustrative and are never pooled with the official held-out table.

## Tests

```powershell
python -m pytest demo/tests -q
```

The tests cover frozen asset loading, seed guards, session-state comparison,
and the Streamlit views. They do not need SUMO.

## Cloud notes

Streamlit Community Cloud installs the repository-root `requirements.txt`,
which includes Streamlit, Plotly and the Linux `eclipse-sumo` wheel. The root
requirements file is therefore the deployment source; `demo/requirements-demo.txt`
is a local convenience wrapper. The committed `dist/` for the 3D component means
the cloud does not need Node. Live mode is available when the SUMO wheel and
checkpoints are present; replays remain the guaranteed path.
