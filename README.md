# Telecom LTE & 5G NR — Event-Driven MLOps on AWS

[![CI](https://github.com/MahdiBenHalima/Telecom-LTE-5G-NR-MLOps-AWS/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiBenHalima/Telecom-LTE-5G-NR-MLOps-AWS/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-SageMaker-FF9900?logo=amazonwebservices&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-844FBA?logo=terraform&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

**Radio resource utilization forecasting 15 minutes ahead, with event-driven retraining and model governance on AWS.**

**Author:** Mahdi Ben Halima | Academic engineering project | ENET’Com — Cloud Computing

[Architecture](#system-architecture) · [Results](#experimental-results) · [Notebooks](#notebooks) · [Quick start](#quick-start) · [Validation](#testing-and-validation)

## Overview

This project forecasts LTE and 5G NR resource block utilization by cell and sector. Separate XGBoost models use lagged utilization, rolling statistics and time-of-day features. Training follows chronological splits. A separate collection is used to compare candidates with the active models.

The AWS simulation completed an end-to-end training and comparison run. **Both v1 champions were retained** after the challengers increased the error on the independent dataset. Separate preproduction tests exercised promotion and rollback with simulated passing metrics.

## System architecture

![AWS architecture showing the isolated MLOps workflow and the initial EC2 deployment](docs/aws-architecture.svg)

| Stage | Implementation |
|---|---|
| Ingestion | S3 manifest, EventBridge, Lambda validation, SHA-256 checks and DynamoDB reservation |
| Training | SageMaker preparation, XGBoost training and evaluation for LTE and NR |
| Independent evaluation | Terminal EventBridge event, comparison Lambda and DynamoDB decision record |
| Model governance | DynamoDB Streams, isolated promotion, versioned S3 registry, conditional pointer updates and rollback |
| Inference | Dockerized FastAPI on EC2 with ECR, plus a separate IAM-authenticated Lambda preproduction endpoint |
| Observability | CloudWatch metrics, logs and alarms, with drift analysis and actual-to-prediction matching |

## Experimental results

### Chronological validation

| Metric | LTE | 5G NR |
|---|---:|---:|
| Observations | 128,546 | 147,848 |
| MAE | 3.3112 | 1.6267 |
| RMSE | 4.9690 | 3.0349 |
| R² | 0.8528 | 0.8453 |

Sources: [LTE](reports/sagemaker/lte_evaluation.json) and [NR](reports/sagemaker/nr_evaluation.json). MAE and RMSE are expressed in utilization percentage points.

### Independent champion/challenger evaluation

| Metric | LTE | 5G NR |
|---|---:|---:|
| Matched observations | 95,225 | 83,362 |
| Champion MAE | 3.037 | 0.873 |
| Challenger MAE | 3.255 | 0.926 |
| Relative MAE increase | +7.17% | +6.11% |
| Complete-row coverage | 75.82% | 80.35% |

The independent challengers underperformed and coverage was below the configured 95% threshold. The comparison recorded `KEEP_CHAMPIONS`. The [Zenodo dataset](https://doi.org/10.5281/zenodo.17815388) is available separately.

## Notebooks

1. [Exploratory data analysis](notebooks/01_exploratory_data_analysis.ipynb)
2. [KPI preprocessing](notebooks/02_radio_kpi_preprocessing.ipynb)
3. [Model training](notebooks/03_machine_learning_training.ipynb)
4. [Feature selection](notebooks/04_advanced_feature_selection.ipynb)
5. [Evaluation and error analysis](notebooks/05_model_evaluation.ipynb)
6. [Inference pipeline](notebooks/06_inference_pipeline.ipynb)

The notebooks document the experiments and require external data or intermediate artifacts. Saved outputs were cleared for this portfolio edition.

## Quick start

Use Python 3.12. These commands run from the repository root in a shell with an activated virtual environment.

```bash
python -m pip install -r requirements-dev.txt
AWS_EC2_METADATA_DISABLED=true AWS_DEFAULT_REGION=us-east-1 python -m pytest -q -m 'not cloud'
AWS_EC2_METADATA_DISABLED=true AWS_DEFAULT_REGION=us-east-1 python -m uvicorn src.api.main:app
```

On PowerShell, set `$env:AWS_EC2_METADATA_DISABLED = 'true'` and `$env:AWS_DEFAULT_REGION = 'us-east-1'` before running the equivalent Python commands. FastAPI exposes `/docs`, `/health`, `/models/status`, `/predict`, `/predict/raw`, `/actuals` and `/monitoring`. Real forecasts require authorized access to a trusted S3 model registry and its artifacts.

## Testing and validation

- The default CI uses Python 3.12 and runs the offline tests and Docker liveness check without AWS credentials.
- Cloud inference tests are marked `cloud` and require explicit model registry configuration. Offline contract tests use synthetic predictions and verify feature order, the forecast horizon, output bounds and promotion gates.
- The original project demonstrated the training and comparison loop in AWS simulation and promotion and rollback on an isolated preproduction API. The new Terraform stack was validated locally in the original project. [Simulation deployment guide](terraform/simulation/README.md)

## Scope and limitations

The public snapshot contains source code, tests, selected notebooks, the architecture diagram and aggregate results. Raw radio data, model binaries, cloud logs and private Git history are kept separately. Cloud deployment requires a configured SageMaker pipeline, dedicated IAM roles and trusted artifacts. A new independently sourced batch with verified provenance is required before production activation.

**Mahdi Ben Halima** · [GitHub portfolio](https://github.com/MahdiBenHalima)
