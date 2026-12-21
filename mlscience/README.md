# MLScience — production-style time-series ML

[![CI](https://github.com/acarocacfd/ml-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/acarocacfd/ml-deploy/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![API](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

An end-to-end portfolio project for an AI/ML Engineer: **hourly electricity-demand forecasting** with reproducible data generation, leakage-safe features, chronological validation, a deployable API, monitoring, drift detection and threshold-based retraining.

The default dataset is deterministic and synthetic-but-realistic, so the full project runs offline without credentials. It contains daily/weekly seasonality, temperature sensitivity, holidays, noise and a small regime shift. Replace `mlscience.data.generate_dataset` with a real meter/weather source when moving beyond the demo.

## Architecture

```text
generate data -> time split -> feature engineering -> train Ridge model
                                      |                    |
                                      v                    v
                              validation report      model artifact + metadata
                                                           |
                                                    FastAPI prediction service
                                                           |
                                         request metrics + batch monitoring
                                                           |
                                       drift/performance gate -> retraining
```

## Run the complete pipeline

From this directory:

```powershell
cd MLScience
python -m pip install -e ".[dev]"
python -m mlscience pipeline --out artifacts
python -m mlscience monitor --data artifacts/data.csv --model artifacts/model --out artifacts/monitoring.json
python -m unittest discover -s tests -v
```

The pipeline creates a model, metrics, feature schema, reference distribution and a production-ready inference artifact under `artifacts/`. The split is chronological: train 70%, validation 15%, test 15%.

Example result from the reproducible fixture: **11.34 MW test MAE** versus **54.35 MW** for the train-mean baseline. This is a software demonstration, not a claim about a real utility or production load.

## Serve it

```powershell
uvicorn mlscience.api:app --host 0.0.0.0 --port 8000
```

Then, in another terminal:

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/metrics
curl.exe -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"timestamp":"2025-01-10T12:00:00","temperature_c":24.0,"humidity_pct":55,"holiday":0,"lag_1":260,"lag_24":235,"rolling_24":240}'
```

The API exposes Prometheus-compatible text metrics without requiring a separate metrics package. `docker compose up --build` starts the API and Prometheus with the included scrape configuration.

## Monitoring and retraining

```powershell
python -m mlscience monitor --data artifacts/data.csv --model artifacts/model --out artifacts/monitoring.json
python -m mlscience retrain --data artifacts/data.csv --model artifacts/model --out artifacts/retrain.json --force
```

Monitoring reports MAE/RMSE/MAPE, missingness and PSI drift for every feature. Retraining is gated by `--max-mae` and `--max-psi`; `--force` is available for a deliberate manual refresh. Every model artifact stores training window, feature schema, metrics, a quality gate and a SHA-256 data fingerprint.

See [`MODEL_CARD.md`](MODEL_CARD.md) for intended use, validation results, risks and limitations.

## Why this is portfolio-worthy

- Time-aware split and lag construction make leakage risks explicit.
- A transparent baseline and regression model are compared on held-out data.
- The artifact is versioned by metadata and reproducible from a seed.
- The service has health, prediction and observability endpoints.
- Batch monitoring separates data quality, drift and model performance.
- Retraining is an auditable decision, not an unconditional cron job.
- The design is intentionally simple enough to explain in an interview and strong enough to extend with LightGBM, an LSTM, feature store or a real cloud deployment.

## Suggested extensions

1. Replace the fixture with ISO/utility demand plus weather data.
2. Add a direct multi-step horizon and compare against an LSTM/Temporal Fusion Transformer.
3. Store artifacts in S3/MLflow and promote models through staging gates.
4. Add Grafana dashboards, scheduled monitoring and canary deployment.
5. Add conformal prediction intervals and cost-sensitive alerting.

## Project layout

```text
mlscience/       data, features, model, train, monitor, retrain and API
tests/           offline unit and integration tests
deploy/          Docker Compose and Prometheus configuration
artifacts/       generated locally; ignored by Git
```
