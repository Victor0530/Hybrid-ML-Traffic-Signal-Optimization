"""Reference page for the dataset, evaluation scope and saved artifacts."""

from __future__ import annotations

import streamlit as st

from demo.theme import badge, html_table


def _scope_table() -> str:
    rows = [
        [
            "Network",
            "One four-way intersection with north, east, south and west approaches; "
            "90 s fixed-time reference cycle.",
        ],
        [
            "Runs",
            "20 runs: five scenarios × four seeds (42–45), with independent "
            "per-seed Poisson arrivals and a 70/15/15 straight/left/right split.",
        ],
        [
            "Episode",
            "3,600 simulated seconds per run, sampled every 5 s; the supervised "
            "target is 300 s ahead.",
        ],
        [
            "Raw data",
            "57,600 observation rows (2,880 per run), no duplicate keys and no "
            "unmapped arrivals.",
        ],
        [
            "Modelling data",
            "38,400 rows after removing 4,800 warm-up rows and 4,800 rows without "
            "a defined 300 s-ahead target.",
        ],
        [
            "Split",
            "Train 24,000 · validation 9,600 · test 4,800. Chronological, with a "
            "300 s embargo between segments.",
        ],
        [
            "Target",
            "Vehicle count 300 s ahead, one value per direction.",
        ],
        [
            "Missing data",
            "465 empty-approach raw samples (0.81%) and 231 modelling rows. They "
            "are kept, flagged, and median-imputed inside each train-fitted "
            "pipeline rather than dropped as outliers.",
        ],
    ]
    return html_table(
        ["Item", "Value"],
        rows,
        numeric_from=2,
        text_columns=(0, 1),
    )


def _scenario_table() -> str:
    rows = [
        ["low", "300", "Under-saturated sanity check."],
        ["medium", "600", "Normal demand and the main training regime."],
        ["high", "700", "Near-capacity stress; 93–98% of demand served."],
        ["uneven", "N 800 · W 600 · S/E 250", "Asymmetric stress test."],
        ["changing", "400 → 800 → 400", "Step at 1,800 s; recovery at 2,700 s."],
    ]
    return html_table(
        ["Scenario", "Demand (veh/h/approach)", "Purpose"],
        rows,
        numeric_from=3,
        text_columns=(0, 1, 2),
    )


def _evaluation_table() -> str:
    rows = [
        [
            "Held-out seeds",
            "7000–7003, five scenarios, 20 controller cells.",
        ],
        [
            "Controllers",
            "Fixed, actuated, S0 DQN RL-only and S0P DQN hybrid.",
        ],
        [
            "Selected models",
            "XGBoost/F4 (test MAE 4.2972); DQN S0 seed 1042; S0P hybrid "
            "seed 1042.",
        ],
        [
            "Statistics",
            "Paired bootstrap with 10,000 resamples, Wilcoxon tests, and a "
            "six-pair Bonferroni threshold of 0.00833.",
        ],
        [
            "Demo seeds",
            "9001–9004 only. Demo runs are illustrative and never pooled with "
            "the official results.",
        ],
    ]
    return html_table(
        ["Item", "Value"],
        rows,
        numeric_from=2,
        text_columns=(0, 1),
    )


def render() -> None:
    st.markdown(
        f"{badge('reference', 'replay')} "
        '<span class="small">The canonical dataset and saved outputs behind every '
        "number in the demo. Nothing on this page is recomputed at runtime.</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="note"><strong>One dataset, one evaluation.</strong> The '
        "supervised models were trained and selected on a chronological split; "
        "the final controllers were then evaluated once on the reserved "
        "7000–7003 seeds. The demo reads those saved tables and checkpoints "
        "rather than regenerating them.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Simulation scope")
    st.markdown(_scope_table(), unsafe_allow_html=True)
    st.caption(
        "Five scenarios cover under-saturated, normal, near-capacity, asymmetric "
        "and step-change demand. Four seeds per scenario give 20 runs."
    )

    st.markdown("### Scenarios")
    st.markdown(_scenario_table(), unsafe_allow_html=True)

    st.markdown("### Final evaluation")
    st.markdown(_evaluation_table(), unsafe_allow_html=True)
    st.caption(
        "All four controllers used the same network, demand files, duration and "
        "seeds. The final seeds were never used for model selection or tuning."
    )

    st.markdown("### Saved artifacts")
    st.markdown(
        "\n".join(
            [
                "- **Processed dataset** — `data/processed/sl_dataset.csv`",
                "- **Chronological splits** — `data/processed/splits/`",
                "- **Selected SL predictor** — `models/sl/F4/xgboost/predictor.joblib`",
                "- **RL-only checkpoint** — `models/rl/final_rl_only/checkpoint.pt`",
                "- **S0P hybrid checkpoint** — "
                "`models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042/checkpoint.pt`",
                "- **Final controller means** — `results/final/final_summary.csv`",
                "- **Paired statistics** — `results/final/final_paired.csv`",
                "- **Per-scenario results** — `results/final/final_by_scenario.csv`",
                "- **Per-cell results** — `results/final/final_cells.csv`",
                "- **Final configuration** — `configs/final.yaml`",
                "- **Reproduction guide** — `docs/reproduction.md`",
            ]
        )
    )

    st.markdown("### Reproduce")
    st.code(
        "python -m experiments.full_pipeline --dry-run\n"
        "python -m experiments.full_pipeline --skip-training",
        language="powershell",
    )
    st.caption(
        "The wrapper is resumable, reuses valid outputs by default, and refuses to "
        "rerun the one-shot test split. Full commands, prerequisites and runtime "
        "notes: `docs/reproduction.md`."
    )

    st.markdown(
        '<div class="note"><strong>What the demo does not do.</strong> It does not '
        "retrain a model, refit the imputer, or rerun the reserved 7000–7003 "
        "evaluation. Live and replay episodes use demo seeds 9001–9004 only."
        "</div>",
        unsafe_allow_html=True,
    )
