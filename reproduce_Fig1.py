# -*- coding: utf-8 -*-
"""Reproduce Fig. 1 from national publication and CHAP PM2.5 series.

The script reads data/national_trends.csv, checks the stored 2015=100 indices
against the annual means, and writes the figure and its numerical source data.

Run:
    python reproduce_Fig1.py

Optional arguments:
    --input PATH       National trends CSV
    --outdir PATH      Output directory
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "national_trends.csv"
DEFAULT_OUTDIR = ROOT / "Fig1_reproduction"
REFERENCE_FIGURE = ROOT / "figures" / "Figure_1.png"
YEARS = list(range(2015, 2023))
FIGURE_STEM = "Figure1_national_publications_PM25_2015_2022"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {
        "year",
        "national_publications_approx",
        "national_publications_index_2015_100",
        "national_chap_area_weighted_mean_pm25",
        "national_chap_pm25_index_2015_100",
        "valid_grid_cells",
        "national_chap_source_url",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    data = data.loc[data["year"].isin(YEARS)].copy().sort_values("year")
    if data["year"].tolist() != YEARS:
        raise ValueError("The input must contain one row for each year from 2015 to 2022.")
    if data[list(required)].isna().any().any():
        raise ValueError("The input contains missing values.")
    if (data[["national_publications_approx", "national_chap_area_weighted_mean_pm25"]] <= 0).any().any():
        raise ValueError("Annual publication and PM2.5 values must be positive.")

    index_pairs = [
        ("national_publications_approx", "national_publications_index_2015_100"),
        ("national_chap_area_weighted_mean_pm25", "national_chap_pm25_index_2015_100"),
    ]
    for raw_column, index_column in index_pairs:
        computed = 100 * data[raw_column] / data[raw_column].iloc[0]
        if not np.allclose(computed, data[index_column], rtol=1e-7, atol=1e-7):
            raise ValueError(f"The stored index does not match {raw_column}.")
        data[index_column] = computed
    return data.reset_index(drop=True)


def make_figure(data: pd.DataFrame):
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
        }
    )
    fig, axis = plt.subplots(figsize=(7.2, 3.7))
    axis.plot(
        data["year"],
        data["national_publications_index_2015_100"],
        color="#4C78A8",
        marker="o",
        lw=2.0,
        label="National publication total",
    )
    axis.plot(
        data["year"],
        data["national_chap_pm25_index_2015_100"],
        color="#B4464B",
        marker="s",
        lw=2.0,
        ls="--",
        label="National PM$_{2.5}$ (CHAP area-weighted mean)",
    )
    axis.axhline(100, color="0.55", lw=0.8, ls=":")
    axis.set_xticks(YEARS)
    axis.set_ylabel("Index (2015 = 100)")
    axis.set_xlabel("Year")
    axis.legend(frameon=False, loc="upper left")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce national co-trends in Fig. 1.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    input_path = args.input.resolve()
    outdir = args.outdir.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_data(input_path)
    source_path = outdir / "Figure1_source_data.csv"
    data.to_csv(source_path, index=False, encoding="utf-8-sig")

    fig = make_figure(data)
    png_path = outdir / f"{FIGURE_STEM}.png"
    pdf_path = outdir / f"{FIGURE_STEM}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    reference_hash = sha256(REFERENCE_FIGURE) if REFERENCE_FIGURE.is_file() else None
    output_hash = sha256(png_path)
    manifest = {
        "status": "complete",
        "input_sha256": sha256(input_path),
        "years": YEARS,
        "publication_total_status": "Approximate values digitized from Extended Data Fig. 2a of the commented paper.",
        "pm25_status": "National area-weighted mean of CHAP modelled grid values; not an author-exposure mean.",
        "reference_png_sha256": reference_hash,
        "output_png_sha256": output_hash,
        "matches_reference_png": output_hash == reference_hash if reference_hash else None,
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in (source_path, png_path, pdf_path)
        },
    }
    manifest_path = outdir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(data[["year", "national_publications_index_2015_100", "national_chap_pm25_index_2015_100"]].to_string(index=False))
    print(f"\nPNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print(f"Source data: {source_path}")
    print(f"Matches supplied Fig. 1: {manifest['matches_reference_png']}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
