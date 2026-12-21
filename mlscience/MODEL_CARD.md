# Model card — MLScience demand forecaster

## Summary

MLScience predicts the next hourly electricity demand in MW from timestamp features, temperature, humidity, holiday status and lagged demand. It is a portfolio reference implementation for demonstrating the complete ML lifecycle, not an operational grid model.

## Intended use

- Demonstrate leakage-safe time-series feature engineering.
- Provide a reproducible baseline for capacity-planning experiments.
- Exercise deployment, observability, drift detection and retraining workflows.

## Validation

The bundled fixture uses a chronological 70/15/15 split. The NumPy Ridge model achieved:

| Metric | Model | Train-mean baseline |
|---|---:|---:|
| Test MAE | 11.34 MW | 54.35 MW |
| Test RMSE | 13.48 MW | 61.15 MW |
| Test MAPE | 3.54% | 16.50% |

These values are reproducible with `python -m mlscience pipeline --out artifacts` and are valid only for the included synthetic fixture.

## Limitations and risks

- The default data is synthetic and cannot establish real-world accuracy.
- The model is a transparent Ridge baseline, not an LSTM or probabilistic forecaster.
- Lag features require reliable upstream demand measurements.
- PSI thresholds are heuristics and should be calibrated to business impact.
- No uncertainty interval, causal interpretation or grid-control decision should be inferred.
- Production use requires real data governance, access control, incident response and approval gates.

## Fairness, safety and monitoring

The target is infrastructure demand, not a person-level decision. Monitoring still checks missingness, finite values, performance and feature drift. A production implementation should add alert routing, data contracts, model approval, rollback and audit retention.
