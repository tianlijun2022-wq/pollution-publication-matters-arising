# -*- coding: utf-8 -*-
"""Reproduce Fig. 2 from the processed HIT author panel and campus exposure data.

Inputs
------
1. data/author_panel.csv
   One row per author-campus-year. The panel contains full and fractional
   publication counts and their log1p transformations.
2. data/campus_exposure.csv
   One row per campus-year, with CHAP campus exposure, official citywide annual
   PM2.5 and five standardized weather controls for 2015-2022. City official
   PM2.5 is plotted for comparison but is not used in the regressions.

The script aggregates author output, estimates two pooled fixed-effect models,
and writes the coefficient table, model diagnostics, annual source data, and
Fig. 2 as PNG and PDF files. It does not download or rebuild the author panel
from OpenAlex records.

Run:
    python reproduce_Fig2.py

Optional arguments:
    --panel PATH       Author panel CSV
    --exposure PATH    Campus-year exposure CSV
    --outdir PATH      Output directory

Required packages:
    numpy, pandas, matplotlib, scipy, pyhdfe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyhdfe
from matplotlib.lines import Line2D
from scipy import linalg, stats


ROOT = Path(__file__).resolve().parent
DEFAULT_PANEL = ROOT / "data" / "author_panel.csv"
DEFAULT_EXPOSURE = ROOT / "data" / "campus_exposure.csv"
DEFAULT_OUTDIR = ROOT / "Fig2_reproduction"

YEARS = list(range(2015, 2023))
CAMPUSES = ["Harbin", "Weihai", "Shenzhen"]
OUTCOMES = {
    "log1p_full": "Full-count publications",
    "log1p_fractional": "Fractional publications",
}
WEATHER = [
    "temperature_k_z",
    "relative_humidity_pct_z",
    "precipitation_mm_day_z",
    "surface_pressure_kpa_z",
    "wind_speed_m_s_z",
]
FIGURE_STEM = "Figure2_HIT_campuses_trends_and_coefficients_2015_2022"


@dataclass
class Absorbed:
    data: pd.DataFrame
    values: np.ndarray
    names: list[str]
    degrees: int
    dropped_singletons: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{source.name} is missing columns: {missing}")


def load_panel(path: Path) -> pd.DataFrame:
    panel = pd.read_csv(path)
    required = {
        "author_id",
        "author_campus_id",
        "campus",
        "year",
        "full_publications",
        "fractional_publications",
        *OUTCOMES,
    }
    require_columns(panel, required, path)

    panel = panel.loc[
        panel["campus"].isin(CAMPUSES) & panel["year"].isin(YEARS)
    ].copy()
    if panel.empty:
        raise ValueError("The panel has no observations for the requested campuses and years.")
    if panel.duplicated(["author_campus_id", "year"]).any():
        raise ValueError("Duplicate author-campus-year rows in the author panel.")
    if panel[list(required)].isna().any().any():
        raise ValueError("Missing values in required author-panel fields.")
    if (panel[["full_publications", "fractional_publications"]] < 0).any().any():
        raise ValueError("Publication counts must be non-negative.")

    # Check the stored transformations before using them in the regressions.
    full_error = np.max(
        np.abs(panel["log1p_full"] - np.log1p(panel["full_publications"]))
    )
    fractional_error = np.max(
        np.abs(panel["log1p_fractional"] - np.log1p(panel["fractional_publications"]))
    )
    if max(full_error, fractional_error) > 1e-8:
        raise ValueError("The stored log1p outcomes do not match the publication counts.")

    return panel.sort_values(["author_campus_id", "year"]).reset_index(drop=True)


def load_exposure(path: Path) -> pd.DataFrame:
    exposure = pd.read_csv(path)
    required = {"campus", "year", "pm25", "pm25_city_official", *WEATHER}
    require_columns(exposure, required, path)

    exposure = exposure.loc[
        exposure["campus"].isin(CAMPUSES) & exposure["year"].isin(YEARS)
    ].copy()
    if len(exposure) != 24:
        raise ValueError("Exposure data must contain 24 campus-year rows.")
    if exposure.duplicated(["campus", "year"]).any():
        raise ValueError("Duplicate campus-year rows in the exposure data.")
    if exposure[list(required)].isna().any().any():
        raise ValueError("Missing PM2.5 or weather inputs.")
    if set(exposure["campus"]) != set(CAMPUSES):
        raise ValueError("The exposure data do not cover all three campuses.")
    if set(exposure["year"]) != set(YEARS):
        raise ValueError("The exposure data must cover 2015-2022.")

    return exposure.sort_values(["campus", "year"]).reset_index(drop=True)


def aggregate_author_output(panel: pd.DataFrame) -> pd.DataFrame:
    annual = panel.groupby(["campus", "year"], as_index=False).agg(
        active_author_campus_count=("author_campus_id", "nunique"),
        mean_full_per_active_author=("full_publications", "mean"),
        mean_fractional_per_active_author=("fractional_publications", "mean"),
    )
    if len(annual) != 24:
        raise ValueError("The annual author-output table must contain 24 rows.")
    return annual.sort_values(["campus", "year"]).reset_index(drop=True)


def prepare_model_data(panel: pd.DataFrame, exposure: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = panel.merge(
        exposure,
        on=["campus", "year"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if not (data["_merge"] == "both").all():
        raise ValueError("Some author rows have no matching campus-year exposure.")
    data = data.drop(columns="_merge")

    pm_terms = []
    for campus in CAMPUSES:
        term = f"pm25_{campus.casefold()}"
        data[term] = data["pm25"] * (data["campus"] == campus).astype(int)
        pm_terms.append(term)
    return data, pm_terms


def absorb(
    data: pd.DataFrame,
    columns: list[str],
    fe_cols: list[str],
) -> Absorbed:
    if data[columns + fe_cols].isna().any().any():
        raise ValueError("Missing values in model inputs.")

    ids = data[fe_cols].astype(str).to_numpy()
    algorithm = pyhdfe.create(ids, drop_singletons=True, compute_degrees=True)
    matrix = data[columns].to_numpy(dtype=float)
    residualized = algorithm.residualize(matrix)

    # pyhdfe removes singleton rows when it residualizes the matrix.
    keep = np.asarray(~algorithm.singleton_indices)
    filtered = data.loc[keep].copy().reset_index(drop=True)
    if len(residualized) != len(filtered):
        raise RuntimeError("Residualized values do not align with the filtered data.")

    return Absorbed(
        data=filtered,
        values=residualized,
        names=columns,
        degrees=int(algorithm.degrees),
        dropped_singletons=int(algorithm.singletons),
    )


def independent_columns(
    matrix: np.ndarray,
    names: list[str],
    required: list[str],
    tolerance: float = 1e-9,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Remove collinear columns after absorbing the fixed effects."""
    if matrix.ndim != 2:
        raise ValueError("The regressor matrix must be two-dimensional.")

    norms = np.linalg.norm(matrix, axis=0)
    scale = max(float(norms.max(initial=0)), 1.0)
    active = [idx for idx, norm in enumerate(norms) if norm > tolerance * scale]
    dropped = [names[idx] for idx in range(len(names)) if idx not in active]
    if not active:
        raise ValueError("No identifying variation remains after fixed-effect absorption.")

    reduced = matrix[:, active]
    active_names = [names[idx] for idx in active]
    _, _, pivots = linalg.qr(reduced, mode="economic", pivoting=True)
    rank = int(np.linalg.matrix_rank(reduced, tol=tolerance * max(reduced.shape)))
    selected_local = sorted(pivots[:rank])
    selected = [active[idx] for idx in selected_local]
    dropped.extend(
        active_names[idx] for idx in range(len(active)) if idx not in selected_local
    )
    selected_names = [names[idx] for idx in selected]

    missing = [name for name in required if name not in selected_names]
    if missing:
        raise ValueError(f"PM2.5 terms were absorbed or collinear: {missing}")
    return matrix[:, selected], selected_names, dropped


def cluster_meat(scores: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, int]:
    unique = np.unique(clusters)
    meat = np.zeros((scores.shape[1], scores.shape[1]))
    for group in unique:
        score = scores[clusters == group].sum(axis=0)
        meat += np.outer(score, score)
    return meat, len(unique)


def cr1_correction(nobs: int, rank: int, clusters: int) -> float:
    if clusters < 2 or nobs <= rank:
        raise ValueError("CR1 standard errors are not defined for this model.")
    return (clusters / (clusters - 1)) * ((nobs - 1) / (nobs - rank))


def fit_ols_fe(
    data: pd.DataFrame,
    outcome: str,
    regressors: list[str],
    required: list[str],
) -> dict:
    absorbed = absorb(data, [outcome] + regressors, ["author_campus_id", "year"])
    y = absorbed.values[:, 0]
    x, names, dropped = independent_columns(
        absorbed.values[:, 1:], regressors, required
    )

    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    scores = x * residual[:, None]
    meat, groups = cluster_meat(scores, absorbed.data["campus"].to_numpy())
    correction = cr1_correction(len(y), absorbed.degrees + len(names), groups)
    covariance = bread @ meat @ bread * correction

    result = {
        "outcome": outcome,
        "nobs": len(y),
        "fe_degrees": absorbed.degrees,
        "dropped_singletons": absorbed.dropped_singletons,
        "dropped_collinear": dropped,
        "regressors": names,
        "clusters": int(absorbed.data["campus"].nunique()),
        "residual_df": int(len(y) - absorbed.degrees - len(names)),
        "cr1_correction": float(correction),
    }

    # With three campus clusters, inference uses the t distribution with df = 2.
    critical = stats.t.ppf(0.975, groups - 1)
    for idx, name in enumerate(names):
        se = math.sqrt(max(float(covariance[idx, idx]), 0.0))
        t_stat = beta[idx] / se if se > 0 else np.nan
        p_value = 2 * stats.t.sf(abs(t_stat), groups - 1)
        result[name] = {
            "coef": float(beta[idx]),
            "se_cr1": float(se),
            "t": float(t_stat),
            "p_cluster_t": float(p_value),
            "ci_low": float(beta[idx] - critical * se),
            "ci_high": float(beta[idx] + critical * se),
            "df": groups - 1,
        }
    return result


def estimate_models(data: pd.DataFrame, pm_terms: list[str]) -> tuple[pd.DataFrame, dict]:
    rows = []
    raw_models = {}

    for outcome, outcome_label in OUTCOMES.items():
        result = fit_ols_fe(data, outcome, pm_terms + WEATHER, pm_terms)
        raw_models[outcome] = result
        if result["clusters"] != 3:
            raise ValueError("Each model must retain three campus clusters.")

        for campus, term in zip(CAMPUSES, pm_terms):
            estimate = result[term]
            rows.append(
                {
                    "campus": campus,
                    "outcome": outcome,
                    "outcome_label": outcome_label,
                    "coefficient_term": term,
                    "coef": estimate["coef"],
                    "se_cr1": estimate["se_cr1"],
                    "t": estimate["t"],
                    "p_cluster_t": estimate["p_cluster_t"],
                    "ci_low": estimate["ci_low"],
                    "ci_high": estimate["ci_high"],
                    "cluster_df": estimate["df"],
                    "nobs": result["nobs"],
                    "clusters": result["clusters"],
                    "residual_df": result["residual_df"],
                    "dropped_singletons": result["dropped_singletons"],
                    "dropped_collinear": ";".join(result["dropped_collinear"]),
                    "fixed_effects": "author_campus_id+year",
                    "weather_controls": "+".join(WEATHER),
                    "sample": "active_unbalanced_openalex_id_exclude_over20",
                    "exposure": "CHAP 1 km bilinear annual PM2.5 (modelled, not station observations)",
                    "exposure_window": "same calendar year",
                    "cluster": "campus",
                    "approx_pct_change_per_10ug": 100
                    * math.expm1(10 * estimate["coef"]),
                }
            )

    estimates = pd.DataFrame(rows)
    if len(estimates) != 6 or estimates["nobs"].nunique() != 1:
        raise ValueError("The two outcome models must produce six estimates on one sample.")
    return estimates, raw_models


def configure_figure_style() -> tuple[dict, dict]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    styles = {
        "CHAP campus PM$_{2.5}$": {"ls": "-", "marker": "o", "lw": 1.9, "ms": 4.0},
        "City official PM$_{2.5}$": {"ls": "-.", "marker": "D", "lw": 1.5, "ms": 3.5},
        "Full count": {"ls": "--", "marker": "s", "lw": 1.5, "ms": 3.7},
        "Fractional": {"ls": "-", "marker": "^", "lw": 1.7, "ms": 4.0},
    }
    colors = {
        "CHAP campus PM$_{2.5}$": "#4C78A8",
        "City official PM$_{2.5}$": "#7A5195",
        "Full count": "#D55E00",
        "Fractional": "#009E73",
    }
    return styles, colors


def index_from_2015(values: pd.Series, label: str) -> pd.Series:
    baseline = float(values.iloc[0])
    if not np.isfinite(baseline) or baseline == 0:
        raise ValueError(f"The 2015 baseline for {label} is zero or missing.")
    return 100 * values / baseline


def draw_top_panel(
    axis,
    campus: str,
    index: int,
    exposure: pd.DataFrame,
    annual: pd.DataFrame,
    styles: dict,
    colors: dict,
) -> None:
    p = exposure.loc[exposure["campus"] == campus].sort_values("year")
    o = annual.loc[annual["campus"] == campus].sort_values("year")
    if p["year"].tolist() != YEARS or o["year"].tolist() != YEARS:
        raise ValueError(f"{campus} does not have a complete 2015-2022 series.")

    series = {
        "CHAP campus PM$_{2.5}$": (
            p["year"], index_from_2015(p["pm25"], f"{campus} CHAP PM2.5")
        ),
        "City official PM$_{2.5}$": (
            p["year"],
            index_from_2015(p["pm25_city_official"], f"{campus} city official PM2.5"),
        ),
        "Full count": (
            o["year"],
            index_from_2015(o["mean_full_per_active_author"], f"{campus} full count"),
        ),
        "Fractional": (
            o["year"],
            index_from_2015(
                o["mean_fractional_per_active_author"], f"{campus} fractional count"
            ),
        ),
    }
    for metric, (years, values) in series.items():
        axis.plot(years, values, color=colors[metric], alpha=0.92, **styles[metric])

    axis.set_title(f"{'abc'[index]}  {campus}", loc="left", fontweight="bold")
    axis.set_ylim(42, 130)
    axis.set_xticks(YEARS)
    axis.tick_params(axis="x", rotation=45, labelsize=8)
    axis.axhline(100, color="0.55", lw=0.8, ls=":")
    if index == 0:
        axis.set_ylabel("Index (2015 = 100)")
    axis.set_xlabel("Year", fontsize=9)


def draw_bottom_panel(
    axis,
    campus: str,
    index: int,
    estimates: pd.DataFrame,
    styles: dict,
    colors: dict,
) -> None:
    mapping = [
        ("log1p_full", "Full count", 1),
        ("log1p_fractional", "Fractional", 0),
    ]
    for outcome, metric, ypos in mapping:
        selected = estimates.loc[
            (estimates["campus"] == campus) & (estimates["outcome"] == outcome)
        ]
        if len(selected) != 1:
            raise ValueError(f"Expected one coefficient for {campus} / {outcome}.")
        row = selected.iloc[0]
        estimate = float(row["coef"])
        lower = float(row["ci_low"])
        upper = float(row["ci_high"])
        if not lower <= estimate <= upper:
            raise ValueError(f"Invalid confidence interval for {campus} / {outcome}.")

        axis.errorbar(
            estimate,
            ypos,
            xerr=[[estimate - lower], [upper - estimate]],
            fmt=styles[metric]["marker"],
            color=colors[metric],
            ecolor=colors[metric],
            elinewidth=1.5,
            capsize=3.5,
            ms=5.4,
        )

    axis.axvline(0, color="0.25", lw=0.9, ls="--")
    axis.set_xlim(-0.052, 0.012)
    axis.set_ylim(-0.65, 1.65)
    axis.set_yticks(
        [1, 0], ["Full count", "Fractional"] if index == 0 else ["", ""]
    )
    axis.set_title(f"{'def'[index]}  {campus}", loc="left", fontweight="bold")
    axis.set_xlabel("Coefficient per 1 μg m$^{-3}$", fontsize=8.5)
    axis.tick_params(axis="both", labelsize=8)


def make_figure(
    exposure: pd.DataFrame,
    annual: pd.DataFrame,
    estimates: pd.DataFrame,
):
    styles, colors = configure_figure_style()
    fig = plt.figure(figsize=(10.2, 7.0))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.05, 0.82],
        hspace=0.52,
        wspace=0.30,
        left=0.07,
        right=0.99,
        top=0.90,
        bottom=0.10,
    )

    labels = {
        "CHAP campus PM$_{2.5}$": "CHAP campus PM$_{2.5}$",
        "City official PM$_{2.5}$": "City official PM$_{2.5}$",
        "Full count": "Full-count publications",
        "Fractional": "Fractional publications",
    }
    handles = [
        Line2D([0], [0], color=colors[m], label=labels[m], **styles[m])
        for m in styles
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=4,
        fontsize=8.2,
        handlelength=2.2,
        columnspacing=1.0,
    )

    for index, campus in enumerate(CAMPUSES):
        top = fig.add_subplot(grid[0, index])
        bottom = fig.add_subplot(grid[1, index])
        draw_top_panel(top, campus, index, exposure, annual, styles, colors)
        draw_bottom_panel(bottom, campus, index, estimates, styles, colors)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Fig. 2 from the HIT author panel and campus exposure data."
    )
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--exposure", type=Path, default=DEFAULT_EXPOSURE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    panel_path = args.panel.resolve()
    exposure_path = args.exposure.resolve()
    outdir = args.outdir.resolve()
    for path in (panel_path, exposure_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    outdir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(panel_path)
    exposure = load_exposure(exposure_path)
    annual = aggregate_author_output(panel)
    model_data, pm_terms = prepare_model_data(panel, exposure)
    estimates, raw_models = estimate_models(model_data, pm_terms)

    annual_path = outdir / "author_campus_annual.csv"
    coefficient_path = outdir / "campus_pm25_coefficients.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig")
    estimates.to_csv(coefficient_path, index=False, encoding="utf-8-sig")

    city_sources = exposure[["campus", "year", "source_url"]].rename(
        columns={"source_url": "city_official_source_url"}
    )
    source_data = annual.merge(
        exposure[["campus", "year", "pm25", "pm25_city_official"]].merge(
            city_sources, on=["campus", "year"], validate="one_to_one"
        ),
        on=["campus", "year"],
        validate="one_to_one",
    )
    source_data_path = outdir / "Figure2_source_data.csv"
    source_data.to_csv(source_data_path, index=False, encoding="utf-8-sig")

    with (outdir / "model_results.json").open("w", encoding="utf-8") as handle:
        json.dump(raw_models, handle, ensure_ascii=False, indent=2, allow_nan=True)

    fig = make_figure(exposure, annual, estimates)
    png_path = outdir / f"{FIGURE_STEM}.png"
    pdf_path = outdir / f"{FIGURE_STEM}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    manifest = {
        "status": "complete",
        "inputs": {
            "panel": {"path": str(panel_path), "sha256": sha256(panel_path)},
            "exposure": {"path": str(exposure_path), "sha256": sha256(exposure_path)},
        },
        "sample": {
            "panel_rows": int(len(panel)),
            "unique_authors": int(panel["author_id"].nunique()),
            "author_campus_ids": int(panel["author_campus_id"].nunique()),
            "estimation_rows_per_model": int(estimates["nobs"].iloc[0]),
            "dropped_singletons_per_model": int(estimates["dropped_singletons"].iloc[0]),
        },
        "model": {
            "outcomes": list(OUTCOMES),
            "fixed_effects": ["author_campus_id", "year"],
            "weather_controls": WEATHER,
            "exposure_window": "same calendar year",
            "cluster": "campus",
            "clusters": 3,
            "cluster_df": 2,
        },
        "outputs": {},
        "caveats": [
            "City official PM2.5 is plotted for descriptive comparison and is not used in the regressions.",
            "The exposure series is modelled CHAP grid data, not a complete station series.",
            "The estimates are observational within-author associations, not causal effects.",
            "Cluster-t inference with three campuses is fragile.",
            "The percentage column refers to 1 + publications, not raw publication counts.",
        ],
    }
    output_files = [
        annual_path,
        coefficient_path,
        source_data_path,
        outdir / "model_results.json",
        png_path,
        pdf_path,
    ]
    for path in output_files:
        manifest["outputs"][path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    with (outdir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    columns = [
        "campus",
        "outcome",
        "coef",
        "se_cr1",
        "ci_low",
        "ci_high",
        "p_cluster_t",
        "nobs",
        "cluster_df",
    ]
    print(estimates[columns].to_string(index=False))
    print(f"\nPNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print(f"Coefficients: {coefficient_path}")
    print(f"Source data: {source_data_path}")
    print(f"Manifest: {outdir / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
