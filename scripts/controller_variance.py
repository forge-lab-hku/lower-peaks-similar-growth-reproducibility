#!/usr/bin/env python3
"""Reproduce the predictor-strategy/climate/horizon variance decomposition.

The calculation uses NumPy least squares with explicit one-hot design matrices
to compute nested-model partial R2 values.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY = Path(__file__).resolve().parents[1]
DATA_PATH = REPOSITORY / "data" / "five_city" / "grid_aggregation_metrics_corrected.csv"
OUT_DIR = REPOSITORY / "build" / "controller_variance"

PERIOD_ORDER = ["Historical", "Midterm", "Longterm"]
MODE_ORDER = ["reference", "pmv", "pv", "lightgbm"]
MODE_LABELS = {
    "reference": "Fixed setpoint",
    "pmv": "PMV",
    "pv": "PINN-VAE",
    "lightgbm": "LightGBM",
}


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["horizon"] = pd.Categorical(df["scenario_period"], categories=PERIOD_ORDER, ordered=True)
    df["controller"] = pd.Categorical(df["mode"], categories=MODE_ORDER, ordered=True)
    df["climate"] = df["city"].astype(str)
    df["climate_zone_label"] = df["city"].astype(str) + " (" + df["climate_zone"].astype(str) + ")"

    # Controller benefit relative to fixed-setpoint reference in the same city/horizon.
    ref = (
        df[df["mode"] == "reference"][
            ["city", "scenario_period", "CP95_per_10k_m2", "CP95_kW"]
        ]
        .rename(
            columns={
                "CP95_per_10k_m2": "reference_CP95_per_10k_m2",
                "CP95_kW": "reference_CP95_kW",
            }
        )
        .copy()
    )
    df = df.merge(ref, on=["city", "scenario_period"], how="left")
    df["delta_CP95_vs_reference_per_10k_m2"] = (
        df["reference_CP95_per_10k_m2"] - df["CP95_per_10k_m2"]
    )
    df["delta_CP95_vs_reference_kW"] = df["reference_CP95_kW"] - df["CP95_kW"]
    df["pct_delta_CP95_vs_reference"] = (
        100.0 * df["delta_CP95_vs_reference_per_10k_m2"] / df["reference_CP95_per_10k_m2"]
    )

    # Amplification is zero by construction for historical rows. Keep a future-only
    # version for variance decomposition to avoid horizon dominating only because of
    # the historical zeros.
    df["peak_amp_abs_pct"] = df["Peak_amplification_pct"].abs()
    return df


def one_hot(df: pd.DataFrame, factor: str, drop_first: bool = True) -> tuple[np.ndarray, list[str]]:
    dummies = pd.get_dummies(df[factor], prefix=factor, drop_first=drop_first, dtype=float)
    if dummies.shape[1] == 0:
        return np.zeros((len(df), 0)), []
    return dummies.to_numpy(dtype=float), list(dummies.columns)


def interaction(df: pd.DataFrame, left: str, right: str) -> tuple[np.ndarray, list[str]]:
    combined = df[left].astype(str) + ":" + df[right].astype(str)
    dummies = pd.get_dummies(combined, prefix=f"{left}_x_{right}", drop_first=True, dtype=float)
    if dummies.shape[1] == 0:
        return np.zeros((len(df), 0)), []
    return dummies.to_numpy(dtype=float), list(dummies.columns)


def design_matrix(df: pd.DataFrame, terms: list[str]) -> tuple[np.ndarray, list[str]]:
    columns = [np.ones((len(df), 1), dtype=float)]
    names = ["Intercept"]

    for term in terms:
        if ":" in term:
            left, right = term.split(":", 1)
            arr, term_names = interaction(df, left, right)
        else:
            arr, term_names = one_hot(df, term)
        if arr.shape[1]:
            columns.append(arr)
            names.extend(term_names)

    return np.column_stack(columns), names


def ols_fit(y: np.ndarray, x: np.ndarray) -> dict[str, object]:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    pred = x @ beta
    residual = y - pred
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = np.nan if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return {
        "r2": r2,
        "ss_res": ss_res,
        "ss_tot": ss_tot,
        "rank": int(np.linalg.matrix_rank(x)),
        "n_params": int(x.shape[1]),
        "df_resid": int(len(y) - np.linalg.matrix_rank(x)),
    }


def nested_partial_r2(
    df: pd.DataFrame,
    response: str,
    terms: list[str],
    label: str,
) -> pd.DataFrame:
    clean = df.dropna(subset=[response] + [t for term in terms for t in term.split(":")]).copy()
    y = clean[response].to_numpy(dtype=float)
    full_x, _ = design_matrix(clean, terms)
    full = ols_fit(y, full_x)

    rows: list[dict[str, object]] = []
    for term in terms:
        reduced_terms = [candidate for candidate in terms if candidate != term]
        reduced_x, _ = design_matrix(clean, reduced_terms)
        reduced = ols_fit(y, reduced_x)
        partial = float(full["r2"] - reduced["r2"])
        rows.append(
            {
                "analysis": label,
                "response": response,
                "term": term,
                "n": len(clean),
                "full_r2": full["r2"],
                "reduced_r2": reduced["r2"],
                "partial_r2": partial,
                "pct_of_full_r2": 100.0 * partial / full["r2"] if full["r2"] else np.nan,
                "full_rank": full["rank"],
                "full_df_resid": full["df_resid"],
            }
        )
    return pd.DataFrame(rows)


def interaction_gain(
    df: pd.DataFrame,
    response: str,
    main_terms: list[str],
    interaction_terms: list[str],
    label: str,
) -> pd.DataFrame:
    clean = df.dropna(
        subset=[response] + sorted({part for term in main_terms + interaction_terms for part in term.split(":")})
    ).copy()
    y = clean[response].to_numpy(dtype=float)
    main = ols_fit(y, design_matrix(clean, main_terms)[0])
    full = ols_fit(y, design_matrix(clean, main_terms + interaction_terms)[0])

    rows = [
        {
            "analysis": label,
            "response": response,
            "term": "all_two_way_interactions",
            "n": len(clean),
            "main_effects_r2": main["r2"],
            "full_interaction_r2": full["r2"],
            "incremental_r2": full["r2"] - main["r2"],
            "pct_of_interaction_model_r2": 100.0 * (full["r2"] - main["r2"]) / full["r2"]
            if full["r2"]
            else np.nan,
            "full_rank": full["rank"],
            "full_df_resid": full["df_resid"],
        }
    ]

    for term in interaction_terms:
        reduced_terms = main_terms + [candidate for candidate in interaction_terms if candidate != term]
        reduced = ols_fit(y, design_matrix(clean, reduced_terms)[0])
        rows.append(
            {
                "analysis": label,
                "response": response,
                "term": term,
                "n": len(clean),
                "main_effects_r2": main["r2"],
                "full_interaction_r2": full["r2"],
                "incremental_r2": full["r2"] - reduced["r2"],
                "pct_of_interaction_model_r2": 100.0 * (full["r2"] - reduced["r2"]) / full["r2"]
                if full["r2"]
                else np.nan,
                "full_rank": full["rank"],
                "full_df_resid": full["df_resid"],
            }
        )

    return pd.DataFrame(rows)


def summarize_controller_effects(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (city, horizon), group in df.groupby(["city", "scenario_period"], observed=True):
        ref = group[group["mode"] == "reference"]
        if ref.empty:
            continue
        ref_cp95 = float(ref["CP95_per_10k_m2"].iloc[0])
        for _, row in group[group["mode"] != "reference"].iterrows():
            rows.append(
                {
                    "city": city,
                    "climate_zone": row["climate_zone"],
                    "scenario_period": horizon,
                    "controller": row["mode"],
                    "controller_label": MODE_LABELS.get(row["mode"], row["mode"]),
                    "reference_CP95_per_10k_m2": ref_cp95,
                    "controller_CP95_per_10k_m2": row["CP95_per_10k_m2"],
                    "delta_CP95_vs_reference_per_10k_m2": row["delta_CP95_vs_reference_per_10k_m2"],
                    "pct_delta_CP95_vs_reference": row["pct_delta_CP95_vs_reference"],
                }
            )
    return pd.DataFrame(rows)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_methodology(
    main_decomp: pd.DataFrame,
    interaction_decomp: pd.DataFrame,
    controller_summary: pd.DataFrame,
) -> None:
    def lookup(table: pd.DataFrame, analysis: str, response: str, term: str, col: str) -> float:
        row = table[
            (table["analysis"] == analysis)
            & (table["response"] == response)
            & (table["term"] == term)
        ]
        return float(row[col].iloc[0]) if not row.empty else float("nan")

    abs_city = lookup(main_decomp, "main_effects_all_rows", "CP95_per_10k_m2", "climate", "pct_of_full_r2")
    abs_controller = lookup(
        main_decomp, "main_effects_all_rows", "CP95_per_10k_m2", "controller", "pct_of_full_r2"
    )
    amp_city = lookup(main_decomp, "main_effects_future_only", "peak_amp_abs_pct", "climate", "pct_of_full_r2")
    amp_controller = lookup(
        main_decomp, "main_effects_future_only", "peak_amp_abs_pct", "controller", "pct_of_full_r2"
    )
    delta_city = lookup(
        main_decomp,
        "controller_delta_nonreference",
        "delta_CP95_vs_reference_per_10k_m2",
        "climate",
        "pct_of_full_r2",
    )
    delta_controller = lookup(
        main_decomp,
        "controller_delta_nonreference",
        "delta_CP95_vs_reference_per_10k_m2",
        "controller",
        "pct_of_full_r2",
    )
    abs_inter = lookup(
        interaction_decomp,
        "two_way_interactions_all_rows",
        "CP95_per_10k_m2",
        "all_two_way_interactions",
        "incremental_r2",
    )

    best = (
        controller_summary.groupby("controller")["delta_CP95_vs_reference_per_10k_m2"]
        .mean()
        .sort_values(ascending=False)
    )
    best_text = ", ".join(f"{MODE_LABELS.get(k, k)}={v:.1f}" for k, v in best.items())

    md = f"""# Controller Variance Decomposition

Generated by `scripts/controller_variance.py`.

## Purpose

This analysis tests the title-level claim that location/climate explains more
variance in peak-demand outcomes than the thermal-sensation predictor
(fixed setpoint, PMV, PINN-VAE, LightGBM). It uses the five-city
controller matrix:

- 5 cities / ASHRAE climate archetypes.
- 3 horizons: Historical, Midterm, Longterm.
- 4 predictor strategies: fixed-setpoint reference, PMV, PINN-VAE, LightGBM.
- 60 rows total.

## Method

The decomposition uses NumPy least squares with explicit one-hot categorical
design matrices. The reported values are nested-model partial R2 values:

`full R2 - reduced R2 after removing one factor`.

Main-effect models use:

`response ~ climate + controller + horizon`.

Interaction screens additionally fit:

`response ~ climate + controller + horizon + climate:controller + climate:horizon + controller:horizon`.

## Responses

1. `CP95_per_10k_m2`: absolute tariff-window CP95, all 60 rows.
2. `peak_amp_abs_pct`: absolute future amplification percentage, future rows
   only because historical amplification is zero by construction.
3. `delta_CP95_vs_reference_per_10k_m2`: controller benefit relative to the
   fixed-setpoint reference in the same city and horizon, non-reference
   controllers only.

## Key Results

- Absolute CP95: climate/city explains {abs_city:.1f}% of fitted R2; controller
  explains {abs_controller:.1f}%.
- Future amplification: climate/city explains {amp_city:.1f}% of fitted R2;
  controller explains {amp_controller:.1f}%.
- Predictor-strategy benefit relative to fixed setpoint: climate/city explains
  {delta_city:.1f}% of fitted R2; strategy identity explains
  {delta_controller:.1f}%.
- Two-way interactions add {abs_inter:.3f} R2 to the absolute-CP95 model.
- Mean CP95 reduction relative to fixed setpoint, kW per 10,000 m2:
  {best_text}.

## Interpretation

The decomposition supports the revised, defensible claim: climate/location is
the largest driver of absolute CP95 and future amplification in the controlled
five-city matrix. Predictor identity still matters for near-term peak
reduction relative to the fixed-setpoint reference, but it does not overturn
the dominant climate/location effect on absolute peak trajectories.

## Outputs

- `main_effect_partial_r2.csv`
- `interaction_incremental_r2.csv`
- `controller_delta_summary.csv`
- `controller_delta_by_city_horizon.csv`
- `methodology_controller_variance_decomposition.md`
- `methodology_segment_controller_variance.tex`
"""
    (OUT_DIR / "methodology_controller_variance_decomposition.md").write_text(md, encoding="utf-8")

    tex = rf"""\paragraph{{Controller variance decomposition.}}
To test whether the title-level claim is supported by the controller matrix, we
decomposed variance in tariff-window CP95 across climate/location, predictor strategy,
and horizon. The analysis used the complete five-city matrix
(5 cities $\times$ 3 horizons $\times$ 4 controllers; $n=60$) and fitted
categorical least-squares models of the form
\[
    y \sim \mathrm{{climate}} + \mathrm{{controller}} + \mathrm{{horizon}},
\]
with nested-model partial $R^2$ computed as the drop in fitted $R^2$ after
removing each factor. The decomposition was implemented with explicit one-hot
design matrices and NumPy least squares. We also screened two-way
interactions
\[
    \mathrm{{climate}}\times\mathrm{{controller}},
    \mathrm{{climate}}\times\mathrm{{horizon}}, \quad
    \mathrm{{controller}}\times\mathrm{{horizon}} .
\]

For absolute CP95 per 10,000~m$^2$, climate/location explained
{abs_city:.1f}\% of the fitted $R^2$, while predictor-strategy identity explained
{abs_controller:.1f}\%. For future peak amplification (future horizons only,
since historical amplification is zero by construction), climate/location
explained {amp_city:.1f}\% of fitted $R^2$, while predictor-strategy identity explained
{amp_controller:.1f}\%. When the response was instead controller benefit
relative to the fixed-setpoint reference in the same city and horizon,
climate/location explained {delta_city:.1f}\% and predictor-strategy identity explained
{delta_controller:.1f}\% of fitted $R^2$. Thus, controller choice remains
important for relative peak reduction, but the absolute peak trajectory and
future amplification are primarily climate/location-driven in the controlled
five-city experiment.
"""
    (OUT_DIR / "methodology_segment_controller_variance.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    global DATA_PATH, OUT_DIR
    parser = argparse.ArgumentParser(
        description="Reproduce the controller/climate/horizon variance tables."
    )
    parser.add_argument("--input", type=Path, default=DATA_PATH, help="60-row grid table")
    parser.add_argument("--output", type=Path, default=OUT_DIR, help="output directory")
    args = parser.parse_args()
    DATA_PATH = args.input.resolve()
    OUT_DIR = args.output.resolve()

    ensure_dirs()
    df = load_data()

    main_terms = ["climate", "controller", "horizon"]
    interaction_terms = ["climate:controller", "climate:horizon", "controller:horizon"]

    all_rows = df.copy()
    future = df[df["scenario_period"] != "Historical"].copy()
    nonreference = df[df["mode"] != "reference"].copy()

    main_frames = [
        nested_partial_r2(all_rows, "CP95_per_10k_m2", main_terms, "main_effects_all_rows"),
        nested_partial_r2(all_rows, "CP95_kW", main_terms, "main_effects_all_rows"),
        nested_partial_r2(future, "peak_amp_abs_pct", main_terms, "main_effects_future_only"),
        nested_partial_r2(
            nonreference,
            "delta_CP95_vs_reference_per_10k_m2",
            main_terms,
            "controller_delta_nonreference",
        ),
        nested_partial_r2(
            nonreference,
            "pct_delta_CP95_vs_reference",
            main_terms,
            "controller_delta_nonreference",
        ),
    ]
    main_decomp = pd.concat(main_frames, ignore_index=True)
    main_decomp.to_csv(OUT_DIR / "main_effect_partial_r2.csv", index=False)

    interaction_frames = [
        interaction_gain(
            all_rows,
            "CP95_per_10k_m2",
            main_terms,
            interaction_terms,
            "two_way_interactions_all_rows",
        ),
        interaction_gain(
            future,
            "peak_amp_abs_pct",
            main_terms,
            interaction_terms,
            "two_way_interactions_future_only",
        ),
        interaction_gain(
            nonreference,
            "delta_CP95_vs_reference_per_10k_m2",
            main_terms,
            interaction_terms,
            "two_way_interactions_controller_delta",
        ),
    ]
    interaction_decomp = pd.concat(interaction_frames, ignore_index=True)
    interaction_decomp.to_csv(OUT_DIR / "interaction_incremental_r2.csv", index=False)

    controller_delta = summarize_controller_effects(df)
    controller_delta.to_csv(OUT_DIR / "controller_delta_by_city_horizon.csv", index=False)
    controller_delta_summary = (
        controller_delta.groupby("controller")
        .agg(
            controller_label=("controller_label", "first"),
            n=("delta_CP95_vs_reference_per_10k_m2", "count"),
            mean_delta_cp95_per_10k=("delta_CP95_vs_reference_per_10k_m2", "mean"),
            median_delta_cp95_per_10k=("delta_CP95_vs_reference_per_10k_m2", "median"),
            min_delta_cp95_per_10k=("delta_CP95_vs_reference_per_10k_m2", "min"),
            max_delta_cp95_per_10k=("delta_CP95_vs_reference_per_10k_m2", "max"),
            mean_pct_delta=("pct_delta_CP95_vs_reference", "mean"),
        )
        .reset_index()
        .sort_values("mean_delta_cp95_per_10k", ascending=False)
    )
    controller_delta_summary.to_csv(OUT_DIR / "controller_delta_summary.csv", index=False)

    write_methodology(main_decomp, interaction_decomp, controller_delta)

    print("Controller variance decomposition complete.")
    print(f"Output directory: {OUT_DIR}")
    print(main_decomp.to_string(index=False))
    print()
    print(interaction_decomp.to_string(index=False))


if __name__ == "__main__":
    main()
