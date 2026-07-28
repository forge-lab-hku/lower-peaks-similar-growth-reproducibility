# Known limitations

This release is a **partial derived-data audit**, not an end-to-end replication
archive.

## Not included

- Raw EnergyPlus time-series logs.
- EnergyPlus model and Energy Management System input files.
- Weather files or climate-model source archives.
- Training records, deterministic-imputation source tables, model checkpoints,
  or trained LightGBM and PINN–VAE weights.
- The Python–EnergyPlus co-simulation interface and its complete run harness.
- Proprietary or redistribution-restricted source data.

Consequently, this repository can test the calculations made from the released
summary matrices, but it cannot independently verify model training,
physics-loss tuning, individual simulation runs, or the transformation from
raw weather and simulation outputs to the released five-city matrix.

## Study-design boundaries represented in the released data

- The five-city experiment holds the office archetype, building fabric,
  internal-load assumptions, and supervisory logic fixed to isolate the
  thermal-sensation predictor.
- The main experiment uses one future-climate realization under RCP8.5; the
  separate pathway screen is a limited sensitivity check rather than a
  multi-model uncertainty ensemble.
- A common June–September, 14:00–21:00 tariff window is used across all five
  cities. This window is a winter diagnostic for Buenos Aires and should not be
  interpreted as a locally optimized tariff.
- The illustrative demand charge is not a complete utility bill model and does
  not include ratchets, coincident-peak pricing, or utility-specific nonlinear
  rules.
- The winter-window tables are released summary diagnostics. Their raw logs are
  not in this repository, so they are inspectable but not replayable here.
- The stress index varies over a constrained design in which several tariff
  and building terms are fixed; its weak pooled relationship is
  design-conditional.

These boundaries are intentional disclosures. They delimit the claims that can
be audited with this release.

