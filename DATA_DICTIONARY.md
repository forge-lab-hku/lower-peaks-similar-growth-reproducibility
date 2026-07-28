# Data dictionary

All comma-separated files are UTF-8 text with a header row. Blank values are
not expected in this release.

## `data/five_city/grid_aggregation_metrics_corrected.csv`

One row per city, horizon, and thermal-sensation strategy; 60 rows total.

| Field | Meaning |
|---|---|
| `city` | City/archetype label |
| `climate_zone` | ASHRAE climate-zone label |
| `scenario_period` | `Historical`, `Midterm`, or `Longterm` |
| `weather` | Source weather-file identifier; the file itself is not distributed |
| `mode` | `reference`, `pmv`, `pv` (PINN–VAE), or `lightgbm` |
| `CP95_kW` | Direct 95th percentile of 15-minute HVAC-electric demand in the standardized tariff window, kW |
| `CP95_per_10k_m2` | CP95 normalized to 10,000 m², kW per 10,000 m² |
| `CP95_portfolio_50k_m2` | CP95 scaled to a 50,000 m² illustrative portfolio, kW |
| `T99_*` | 99th-percentile tariff-window outdoor temperature for the named horizon, °C |
| `Tariff_steepness` | Fixed tariff component used in the exploratory stress index |
| `HVAC_capacity_kW` | Modeled HVAC capacity, kW |
| `Flexibility` | Controller/building flexibility term used in the stress index |
| `Comfort_slack` | Comfort-slack term used in the stress index |
| `HW_intensity` | Future-minus-historical heat-intensity term, °C |
| `Phi_stress` | Exploratory dimensionless stress index |
| `Peak_amplification_pct` | CP95 change relative to the same strategy's historical CP95, % |

The standardized tariff window is June–September, 14:00–21:00 local clock
time. CP95 is a timestep quantile and does not apply an additional rolling
window.

## `data/controller_variance_expected/`

- `main_effect_partial_r2.csv`: full- and reduced-model \(R^2\), raw
  nested-model increments (`partial_r2`), and each increment as a percentage of
  the fitted main-effect \(R^2\).
- `interaction_incremental_r2.csv`: incremental \(R^2\) from all screened
  two-way interactions and from individual interaction terms.
- `controller_delta_by_city_horizon.csv`: same-city, same-horizon CP95
  difference from the fixed-setpoint reference.
- `controller_delta_summary.csv`: predictor-level summary of those
  differences.

Positive `delta_CP95_vs_reference*` values indicate lower CP95 than the
fixed-setpoint reference.

## `data/pathway_screen/`

- `eplus_pathway_summary.csv`: 36 derived Apartment Midrise summaries across
  six city/proxy cases, two pathways, and three time slices.
- `eplus_late2080s_ssp_delta.csv`: late-century SSP585-minus-SSP245 contrasts.
- `pathway_variance_decomposition.csv`: reference nested-model variance audit.

Here, `annual_electricity_kwh` is annual whole-facility electricity and
`annual_peak_kw` is annual maximum whole-facility electric demand. These fields
belong to the separate pathway screen.

## `data/winter_window/`

These files summarize alternative seasonal-window diagnostics for Brussels and
Stockholm. `cp95_hvac_kw` is HVAC-electric CP95 in the named window. They are
released for inspection only because their raw time-series inputs are not part
of this packet.

