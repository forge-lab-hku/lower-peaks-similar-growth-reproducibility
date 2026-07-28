# Lower Peaks, Similar Growth: reproducibility audit

This repository accompanies the manuscript **“Lower Peaks, Similar Growth:
Isolating the Value and Limits of Artificial-Intelligence-Driven Thermal
Sensation Modeling for Building–Grid Resilience Under Future Climates.”**

It is a compact, derived-data audit packet. It reproduces the paper's central
controller/climate/horizon variance tables, three grid-facing figures, and the
separate climate-pathway sensitivity appendix from released summary tables.
It does **not** reproduce the EnergyPlus co-simulation or model-training stages
from raw inputs.

## What can be reproduced

- Nested-model partial-\(R^2\) tables for climate/location, thermal-sensation
  modeling strategy, and horizon.
- Two-way interaction screening.
- Same-horizon CP95 differences relative to the fixed-setpoint reference.
- Three grid-facing figures from the 60-row, five-city derived matrix.
- The separate Apartment Midrise climate-pathway sensitivity table and figure.

Run the complete audit:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_release.py
```

The verifier regenerates all supported tables and figures in a temporary
directory, checks numerical outputs against the released references with
tolerance, validates schemas and row counts, verifies the release manifest,
and scans text files for private absolute paths.

Individual analyses can also be run directly:

```bash
python scripts/controller_variance.py
python scripts/plot_grid_figures.py
python scripts/pathway_appendix.py
```

Outputs are written under `build/`, which is intentionally ignored by Git.

## Metric boundary

In the five-city matrix, **CP95** is the 95th percentile of 15-minute-timestep
heating, ventilation, and air-conditioning electric demand during the
standardized June–September, 14:00–21:00 tariff window. It is a direct
timestep quantile, not a rolling average and not the annual maximum
whole-facility demand.

The pathway screen is a separate boundary analysis using Apartment Midrise
summary outputs. Its annual electricity and annual maximum fields should not
be conflated with the five-city CP95 metric.

## Repository map

- `data/five_city/`: 60-row derived matrix (5 cities × 3 horizons × 4
  thermal-sensation strategies).
- `data/controller_variance_expected/`: reference outputs for the main
  variance audit.
- `data/pathway_screen/`: derived inputs and reference output for the separate
  climate-pathway screen.
- `data/winter_window/`: reported diagnostic summaries for alternative
  seasonal windows; these are included for inspection but are not regenerated
  here.
- `figures/reference/`: reference renderings corresponding to the three grid
  plots and pathway appendix plot.
- `scripts/`: portable audit and verification scripts.

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for schemas and units and
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for the exact reproducibility
boundary.

## Numerical interpretation

The reported percentages such as 90.6%, 90.8%, 5.0%, and 1.0% are shares of
the fitted main-effect model \(R^2\). They are not percentages of total
observed variance. The raw nested-model increments remain available in
`partial_r2`.

The names PMV, PINN–VAE, and LightGBM identify thermal-sensation predictors
embedded under the same supervisory logic; they are not independent
supervisory-control architectures.

## Environment

The released audit was validated with Python 3.9.6 and:

- NumPy 2.0.2
- pandas 2.2.2
- Matplotlib 3.8.4

Image pixels can differ across platforms because of font and renderer
differences. The verifier therefore tests that plots render successfully but
does not require byte-identical PNGs.

## Citation and licences

Citation metadata are in [CITATION.cff](CITATION.cff). Author-created code is
released under the [MIT License](LICENSE). Released derived tables and
reference figures are licensed separately under
[CC BY 4.0](DATA_LICENSE.md). Third-party exclusions and provenance boundaries
are described in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

