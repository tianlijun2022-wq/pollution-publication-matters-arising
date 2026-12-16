# Co-trends, not causation: PM2.5 pollution and researcher productivity in China | Commented paper DOI: 10.1038/s41562-026-02576-4 | Purpose: reproduce national co-trends and identification-strategy checks | Runtime: Python 3.12.16; dependencies: numpy, pandas, matplotlib, scipy, pyhdfe

This repository contains the figures, source tables, processed data, and reproduction scripts accompanying the Matters Arising comment **“Co-trends, not causation: PM2.5 pollution and researcher productivity in China.”** The comment concerns [Impacts of PM2.5 air pollution on high-skilled worker productivity in China](https://doi.org/10.1038/s41562-026-02576-4).

## Repository contents

- `figures/Figure_1.png`: national publication totals and area-weighted CHAP PM2.5, indexed to 2015.
- `figures/Figure_2.png`: Harbin Institute of Technology campus trends and campus-specific estimates for Harbin, Weihai, and Shenzhen.
- `tables/Table_S1.xlsx`: numerical source data and source notes for Fig. 1.
- `tables/Table_S2.xlsx`: numerical source data, regression estimates, and source notes for Fig. 2.
- `data/national_trends.csv`: annual national series used by Fig. 1.
- `data/author_panel.csv`: processed author-campus-year publication panel used by Fig. 2.
- `data/campus_exposure.csv`: campus-year CHAP PM2.5, official citywide PM2.5, weather controls, and source fields.
- `reproduce_Fig1.py`: rebuilds Fig. 1 from `data/national_trends.csv`.
- `reproduce_Fig2.py`: aggregates the author panel, estimates the models, and rebuilds Fig. 2.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python reproduce_Fig1.py
python reproduce_Fig2.py
```

The scripts were checked with Python 3.12.16. Default outputs are written to `Fig1_reproduction/` and `Fig2_reproduction/`. Each run writes a manifest with input and output hashes. The Fig. 2 run also writes annual campus means, six coefficient estimates, model diagnostics, and numerical source data.

Optional input and output paths are available:

```bash
python reproduce_Fig1.py --input "path/to/national_trends.csv" --outdir "path/to/output"
python reproduce_Fig2.py --panel "path/to/author_panel.csv" --exposure "path/to/campus_exposure.csv" --outdir "path/to/output"
```

## Fig. 2 model

The script estimates one pooled model per outcome: log(1 + full-count publications) and log(1 + fractional publications). Each model includes three campus-by-PM2.5 terms, author-campus and year fixed effects, and five standardized weather controls: temperature, relative humidity, precipitation, surface pressure, and wind speed. Standard errors are clustered by campus with the CR1 small-sample correction. Confidence intervals and p-values use the t distribution with two degrees of freedom because there are three campus clusters.

Panels a-c index each series to its campus-specific 2015 value. Official citywide PM2.5 is shown for descriptive comparison; the regressions use CHAP campus exposure. The starting point is the processed author panel, not raw OpenAlex works, so the script does not repeat author matching or panel construction.

## Data provenance and interpretation

The national publication totals are approximate values digitized from Extended Data Fig. 2a of the commented paper. The national PM2.5 series is an area-weighted mean of CHAP modelled grid values, not the mean exposure of sampled authors. The CHAP campus series is also modelled grid exposure rather than a complete near-campus monitoring-station record. Original source URLs and notes are retained in the CSV and Excel source files.

The campus estimates are observational within-author associations, not standalone causal estimates. Inference based on three clusters is fragile. The repository is intended to make the descriptive co-trends and identification checks reproducible; it does not treat opposite national trends or campus examples as proof of an opposite causal effect.
