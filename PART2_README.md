# Part 2 — positive damage magnitude

This experiment models **positive observed** NOAA property damage conditional on `DAMAGE_PROPERTY > 0` using `STATE`, `EVENT_TYPE`, `MONTH`. Missing outcomes and zero damage are not included in Part 2 fitting. It compares Ridge and Lasso on `log1p(damage_usd)` with zero, historical positive median, and historical positive mean baselines.

## Run from VS Code terminal

Place NOAA `StormEvents_details` CSVs for 2021–2025 in `data/` (not committed to Git). Install the project in your virtual environment:

```bash
python -m pip install -e .
python part2_amount.py --data data --out outputs/part2
```

Outputs: `positive_amount_metrics.csv`, `positive_damage_by_year.csv`, and `positive_amount_diagnostics.png`.

## Evaluation design

Train on positive observed outcomes in 2021–2024, evaluate once on positive observed outcomes in 2025. Fixed example alpha values, not tuned on the test year. Scores are **conditional on positive observed damage** and are not metrics for the full two-part model. `expm1` of a predicted log outcome is a typical-value proxy, **not** the conditional arithmetic mean of damage. In particular, multiplying it by the Part 1 probability does **not** yield a calibrated expected loss in USD. Do not claim actuarial accuracy or calibrated loss estimates from these results.

Next: tune parameters with episode-aware CV *within* 2021–2024, compare Gamma GLM / lognormal smearing or another method for the conditional **mean**, combine with Part 1 out-of-fold probabilities, and evaluate on all observed outcomes in the untouched 2025 holdout. Inspect year-by-year drift and sensitivity to missingness.
