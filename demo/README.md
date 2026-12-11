# Adaptive Signal Lab

The Streamlit demonstration app. It has six views, all reached from the 3D
signal: four demo destinations plus the Method and Data reference signs on the
pole.

- **Overview** — the project question and headline comparison.
- **Live run** — run fixed, actuated, RL-only or hybrid on a fresh demo seed and
  watch the intersection update from SUMO lane geometry.
- **Forecast** — inspect a frozen XGBoost/F4 300 s-ahead prediction and the exact
  feature row the hybrid controller receives. In-page tabs separate the
  Diagnostic, the Feature row and the validation-only Model selection table.
- **Results** — the official held-out table, paired bootstrap intervals, the
  S0P DQN hybrid's nominal-but-not-robust lead over RL-only, and best-value
  highlighting. In-page tabs separate Held-out results, Paired comparisons,
  Validation & selection (shortlist plus the full RL grid) and Downloads.
- **Method** — the S0/S1/S0P/S1P state definitions and the F0–F4 feature sets,
  reached from the Method sign on the pole.
- **Data** — the canonical 20-run dataset, its chronological split, the
  held-out evaluation scope and the saved artifacts behind the results.

The 3D traffic signal is the primary navigation: green → Live run, amber →
Forecast, red → Results, and the pole signs → Home, Method and Data. It is
centred under the title at the same height on every view. Keyboard shortcuts
`0` home, `1` live, `2` forecast, `3` results, `4` method and `5` data mirror
the signs. If the component cannot load, small text links appear in its
place. Home, Method and Data are the three signs mounted on the pole; they are
reference destinations, not extra lenses.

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
  results/          # final_summary.csv, final_paired.csv, archived pre-redesign snapshot
  forecast/         # test predictions, feature sample, model card
  model_selection/  # frozen SL/RL validation comparison snapshots
  replays/          # gzipped 300 s / 600 s recordings
  checkpoints/      # selected RL-only, hybrid DQN and XGBoost artifacts (~1.9 MB)
```

`models/`, `results/` and `data/` are tracked for inspection; the 141 MB Random
Forest binary is the only excluded model. `demo/assets/` is generated from the
frozen final artifacts with:

```powershell
python -m demo.build_assets
```

The final hybrid is the **S0P DQN hybrid** — shown in the app as **S0P DQN hybrid
(S0 + predictions)**, where S0P means S0 plus four 300 s-ahead predictions. It uses
`hybrid_dqn_s0_predictions` and the serialized state key `S0P`. Its checkpoint and predictor are copied to
`checkpoints/hybrid_s0_predictions/`; the previous `checkpoints/hybrid/` folder is
retained alongside it. The official tables come from `results/final/` (held-out
seeds 7000–7003), while the earlier 6000–6003 snapshot is kept under
`results/before_state_redesign/` as pre-redesign evidence.

This copies the official tables and selected checkpoints, derives the forecast
page's test predictions, and snapshots the validation-only model-selection
tables. It does not retrain or reselect a model. Use
`python -m demo.build_assets --selection-only` to refresh only the
`model_selection/` snapshots and the manifest while leaving every other frozen
asset byte-identical.

## Recorded replays

Replays let the app demonstrate a run where SUMO or checkpoints are unavailable:

```powershell
python -m demo.record_replays
```

The default command records all four controllers on the four demo seeds at 300 s.
Add `--durations 600` or limit `--controllers`/`--seeds` for a smaller bundle.
The current committed coverage is the `medium` scenario only: 300 s for all four
controllers on seeds 9001–9004, plus 600 s on seed 9001. “Replay selected”
therefore needs an exact recorded combination; “Replay last” always replays the
most recently finished episode (live or recorded). The button help and caption
name the coverage rather than disabling silently. The recordings are gzipped
JSON and are regenerated only from the selected agents.

## Demo seed policy

Live and replay episodes use **9001–9004** only. Both held-out sets are in
`RESERVED_SEEDS` and are rejected in code:

- **7000–7003** — the current official held-out evaluation.
- **6000–6003** — the archived pre-redesign snapshot seeds.

The 6000–6003 S1P/S2 result is archived under
`demo/assets/results/before_state_redesign/` as pre-redesign evidence and is not
part of the current official table. Demo episodes are illustrative and are never
pooled with the official held-out table.

## Tests

```powershell
python -m pytest demo/tests -q
```

67 demo tests cover frozen asset loading/checksums, seed guards, session-state
comparison, the shared live/replay completion path, replay availability copy,
the equal-height signal and navigation fallback, the intersection player frame
helpers, and the four Streamlit views. They do not need SUMO. `pytest -q` from
the repository root collects 320 hermetic tests and deselects 9 integration
tests.

## Cloud notes

Streamlit Community Cloud installs the repository-root `requirements.txt`,
which includes Streamlit, Plotly and the Linux `eclipse-sumo` wheel. The root
requirements file is therefore the deployment source; `demo/requirements-demo.txt`
is a local convenience wrapper. The committed `dist/` for the 3D component means
the cloud does not need Node. Live mode is available when the SUMO wheel and
checkpoints are present; replays remain the guaranteed path.
