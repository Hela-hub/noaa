# Part 1 — Logistic regression

Predicts `P(DAMAGE_PROPERTY > 0 | STATE, EVENT_TYPE, MONTH, DAMAGE_PROPERTY observed)`.

Missing damage is excluded from the binary target, **not** recoded to zero. Outputs include missingness by year/state/event type, ROC AUC, average precision, Brier, log loss, confusion matrix at a 0.5 cutoff, and probability calibration plots. Fixed C=1.0 avoids tuning on the 2025 temporal test. Group-aware random holdout is an additional retrospective diagnostic, not an estimate of future-year performance.

## Run

Place the five NOAA `StormEvents_details...csv` files (2021–2025) in `data/`.

```bash
python part1_logistic.py --data data --out outputs/part1
```

## Interpretation and limits

The logistic model estimates positive **recorded** property damage among events with a known outcome. Its ROC AUC describes ranking, not calibration; Brier score and the reliability diagram assess probabilities. A 0.5 cutoff is illustrative, not necessarily optimal. Missingness may be nonrandom, and the outcome may be revised after the initial report. Avoid causal interpretation of coefficients. The test year 2025 may have different reporting patterns from 2021–2024.
