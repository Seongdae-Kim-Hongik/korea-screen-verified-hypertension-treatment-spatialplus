# Drug-treated hypertension among health-screening examinees in Korean districts, 2011-2024

Analysis code for an ecological panel of 229 districts. No raw data are redistributed; the aggregate
tables come from Korean national statistical portals.

| File | Purpose |
|---|---|
| `build_expected_counts.py` | Sex-age expected counts with estimated district examinee age composition (main and alternative) |
| `descriptive_statistics.py` | Moran's I, Kendall's W, P90/P10, concentration indices, Theil-T, excess counts |
| `run_inla_models.R` | BYM2 models M0-M6 including Spatial+, within-between and negative control (R-INLA) |
| `model_config.json` | Covariates, negative control and variance inflation factors |
| `make_figures.py` | Figures 1 and 2 |

Software: R 4.6.0 with R-INLA 25.10.19; Python 3 with numpy, pandas, scipy, geopandas and matplotlib.
