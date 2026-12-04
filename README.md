# Telecom LTE & 5G NR — Event-Driven MLOps on AWS

[![CI](https://github.com/MahdiBenHalima/Telecom-LTE-5G-NR-MLOps-AWS/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiBenHalima/Telecom-LTE-5G-NR-MLOps-AWS/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-SageMaker-FF9900?logo=amazonwebservices&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Time_Series-176B87)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-844FBA?logo=terraform&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

**An end-to-end MLOps engineering project for LTE and 5G NR radio load forecasting, event-driven retraining, model governance and monitored cloud inference.**

**Author:** Mahdi Ben Halima | Academic engineering project | ENET’Com — Cloud Computing

[Architecture](#system-architecture) · [Forecasting](#machine-learning-and-time-series-forecasting) · [MLOps](#event-driven-mlops-engine) · [Model governance](#model-governance) · [Results](#experimental-results) · [Quick start](#quick-start) · [Validation](#testing-and-validation)

## Overview

This project forecasts LTE and 5G NR resource block utilization by cell and sector. Separate XGBoost models use lagged utilization, rolling statistics and time-of-day features. Training follows chronological splits. A separate collection is used to compare candidates with the active models.

The AWS simulation completed an end-to-end training and comparison run. **Both v1 champions were retained** after the challengers increased the error on the independent dataset. Separate preproduction tests exercised promotion and rollback with simulated passing metrics.

The central design principle is **retrain automatically, promote only with evidence**. A completed training job does not authorize a new model to replace an active champion. Dataset provenance, comparative performance, coverage and post-activation checks determine whether a model can be activated.

## Engineering highlights

| Area | Implementation |
|---|---|
| Telecom data engineering | LTE/NR performance counters, cell and sector identifiers, chronological preparation |
| Time series forecasting | 15-minute prediction horizon, lagged utilization, rolling statistics and temporal features |
| Machine learning | XGBoost, baseline comparisons, feature selection and error analysis |
| Event-driven orchestration | S3 manifests, EventBridge, Lambda and DynamoDB |
| Training automation | SageMaker preparation, training and evaluation pipelines |
| Data integrity | SHA-256 verification, provenance checks and execution reservation |
| Model governance | Independent champion/challenger evaluation, coverage gates and versioned S3 registry |
| Reliability | Idempotent execution, conditional activation, rollback and recovery |
| Backend engineering | FastAPI, Pydantic, dynamic model loading and SQLite |
| Observability | Data drift, performance drift, KPI replay and CloudWatch metrics |
| Infrastructure | Terraform, Docker, EC2, ECR and GitHub Actions |
| Quality | Offline regression tests, synthetic contract checks and cloud integration tests |

## System architecture

![AWS Architecture for the LTE / 5G NR MLOps Project](docs/architecture-mlops-aws-paysage-en.png)

This architecture combines an initial AWS deployment for inference with an isolated simulation and preproduction workflow for automated retraining, independent evaluation, conditional promotion and rollback validation.

| Stage | Implementation |
|---|---|
| Ingestion | S3 manifest, EventBridge, Lambda validation, SHA-256 checks and DynamoDB reservation |
| Training | SageMaker preparation, XGBoost training and evaluation for LTE and NR |
| Independent evaluation | Terminal EventBridge event, comparison Lambda and DynamoDB decision record |
| Model governance | DynamoDB Streams, isolated promotion, versioned S3 registry, conditional pointer updates and rollback |
| Inference | Dockerized FastAPI on EC2 with ECR, plus a separate IAM-authenticated Lambda preproduction endpoint |
| Observability | CloudWatch metrics, logs and alarms, with drift analysis and actual-to-prediction matching |

## Machine learning and time series forecasting

The prediction target is future resource block (RB) utilization at **t + 15 minutes**. LTE and NR are modeled separately because their KPI distributions and useful predictive features differ.

| Feature family | Technical purpose |
|---|---|
| Current radio KPIs | Describe the latest observed radio load |
| Lagged observations | Capture recent and historical utilization |
| Rolling statistics | Summarize short-term load trends and variability |
| Temporal features | Represent recurring time-of-day and calendar patterns |

Chronological splitting preserves the order of observations. The experimental workflow explores persistence baselines, tree-based models, feature selection and error analysis; the cloud training pipeline uses XGBoost. Model input ordering and compatibility are checked by the inference implementation.

## Event-driven MLOps engine

### 1. Dataset ingestion and provenance

The manifest arrives after both input CSV files. Validation checks file integrity and provenance before submitting a training request. DynamoDB records the reservation, while idempotent SageMaker requests help prevent duplicate training when events are delivered more than once or a response is interrupted.

### 2. SageMaker training and automated retraining

The pipeline prepares, trains and evaluates separate LTE and NR candidates. The recorded AWS simulation completed eight SageMaker stages and the subsequent independent comparison. Completion events initiate evaluation rather than automatically authorizing deployment.

### 3. Independent evaluation

Champions and challengers are compared on the same complete observations from a separate Zenodo collection. Coverage is recorded alongside prediction errors so that incomplete feature history cannot silently qualify a candidate.

## Model governance

| Component | Technical responsibility |
|---|---|
| Champion/challenger comparison | Compare candidate and active models using matched independent observations |
| Versioned model registry | Store model artifacts and active champion pointers in S3 |
| Promotion controller | Enforce quality criteria before conditional activation |
| Inference verification | Check the candidate through the preproduction prediction service |
| Rollback controller | Restore the previous active pointer after failed verification |
| Recovery | Recover existing execution and rollback state without repeating completed operations |

The registry is implemented using S3 rather than the managed SageMaker Model Registry service. The recorded independent evaluation retained both v1 champions. Separate tests using simulated passing metrics exercised v1-to-v2 activation and restoration of v1 through an IAM-authenticated preproduction endpoint.

## FastAPI inference and observability

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | /health | Service liveness |
| GET | /models/status | Active model status |
| POST | /predict | Forecast from prepared features |
| POST | /predict/raw | Forecast using raw KPI history |
| POST | /actuals | Record subsequent observed values |
| GET | /monitoring | Prediction monitoring |

The inference service loads active model versions dynamically, validates the input feature contract and produces forecasts at the 15-minute horizon. SQLite supports local KPI and prediction persistence. Historical replay and monitoring modules support data drift analysis, performance evaluation and CloudWatch metric publishing.

The initial Dockerized EC2 service and the isolated Lambda preproduction endpoint are separate deployment paths.

## Cloud infrastructure and automation

Terraform describes both the initial EC2/ECR infrastructure and the isolated simulation stack. The latter uses dedicated event routing, Lambda functions, DynamoDB state and S3 storage. Training activation is disabled by default in the isolated stack.

GitHub Actions provides a credential-independent offline CI configuration. The source-derived manual CD workflow is available as an inactive [configuration example](examples/cd.yml.example). The original EC2 deployment helpers, ECR publishing, SSM smoke checks and SQLite backup scripts are provided for authorized environments. The final event-driven implementation is in [Lambda v4](lambda_v4/README.md); earlier Lambda prototypes and intermediary training experiments are intentionally excluded. Cloud inference and deployment require authorized resources and trusted artifacts. The new Terraform stack was validated locally in the original project; this is not a claim that the new stack was applied to AWS.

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

## Technology stack

| Domain | Stack |
|---|---|
| Programming and data | Python, pandas, NumPy, Jupyter |
| Machine learning | XGBoost, scikit-learn, time series feature engineering |
| AWS orchestration | SageMaker, Lambda, EventBridge, DynamoDB, S3 |
| Cloud deployment | EC2, ECR, CloudWatch |
| Backend | FastAPI, Pydantic, Uvicorn, SQLite |
| Infrastructure | Terraform, Docker, Docker Compose |
| Quality | Pytest, GitHub Actions, Git |

## Repository structure

```text
Telecom-LTE-5G-NR-MLOps-AWS/
├── configs/               # LTE and NR feature contracts
├── notebooks/             # Six representative ML experiments
├── src/
│   ├── api/               # REST endpoints and champion loading
│   ├── monitoring/        # Drift detection and CloudWatch integration
│   ├── sagemaker/         # Training, evaluation and model governance
│   ├── streaming/         # Scheduled KPI replay and continuous simulation
│   ├── feature_engineering.py
│   ├── inference.py
│   └── prediction_store.py
├── lambda_v4/             # Final event-driven workflow handlers
├── examples/              # Manual CD template and inference smoke check
├── terraform/             # Initial and isolated simulation infrastructure
├── reports/sagemaker/     # Aggregated evaluation results
├── tests/                 # Regression and inference tests
├── docs/                  # Architecture documentation
├── .github/workflows/     # Continuous integration
├── Dockerfile
├── Dockerfile.simulator   # Historical replay container
├── compose.yaml
└── requirements*.txt
```

## Quick start

### 1. Run the offline regression suite

Use Python 3.12. No AWS credentials are needed for the offline regression suite. Create a virtual environment from the repository root:

```bash
git clone https://github.com/MahdiBenHalima/Telecom-LTE-5G-NR-MLOps-AWS.git
cd Telecom-LTE-5G-NR-MLOps-AWS
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
```

```bash
python -m pip install -r requirements-dev.txt
AWS_EC2_METADATA_DISABLED=true AWS_DEFAULT_REGION=us-east-1 python -m pytest -q -m 'not cloud'
```

### 2. Explore the inference API

```bash
AWS_EC2_METADATA_DISABLED=true AWS_DEFAULT_REGION=us-east-1 python -m uvicorn src.api.main:app
```

Explore the OpenAPI documentation at http://127.0.0.1:8000/docs. Liveness does not establish model readiness.

On PowerShell, set `$env:AWS_EC2_METADATA_DISABLED = 'true'` and `$env:AWS_DEFAULT_REGION = 'us-east-1'` before running the equivalent Python commands. FastAPI exposes `/docs`, `/health`, `/models/status`, `/predict`, `/predict/raw`, `/actuals` and `/monitoring`. Real forecasts require authorized access to a trusted S3 model registry and its artifacts.

## Testing and validation

- The default CI uses Python 3.12 and runs the offline tests and Docker liveness check without AWS credentials.
- Cloud inference tests are marked `cloud` and require explicit model registry configuration. Offline contract tests use synthetic predictions and verify feature order, the forecast horizon, output bounds and promotion gates.
- The original project demonstrated the training and comparison loop in AWS simulation and promotion and rollback on an isolated preproduction API. The new Terraform stack was validated locally in the original project. [Simulation deployment guide](terraform/simulation/README.md)

### Demonstrated implementation status

| Capability | Evidence and scope |
|---|---|
| End-to-end retraining and independent comparison | Recorded AWS simulation |
| Champion retention | Both LTE and NR v1 retained |
| Promotion and rollback | Tested on deployed preproduction with simulated evaluation metrics |
| Recovery after interruption | Tested against existing training execution and applied rollback |
| New isolated Terraform stack | Locally validated in the original project; not applied as a new stack |
| Public CI status | See linked GitHub Actions workflow |
| Unrestricted production automation | Not established |

## Security, traceability and limitations

The public repository applies defense-in-depth controls: sensitive local files are excluded from Git and Docker build contexts, the inference container runs as a non-root user, and the local Compose service binds to localhost with Linux capabilities dropped. The [security workflow](.github/workflows/security.yml) is configured to scan reachable Git history and current files with Gitleaks and audit Python dependencies with pip-audit. These checks require a successful workflow execution before their results can be considered verified.

For production, use dedicated least-privilege IAM roles, authenticated ingress and trusted model artifacts. Never commit credentials or mount a host Docker socket into the application. Existing SQLite volumes created by an older root-based image may need an explicit ownership migration before upgrading.

The public snapshot contains the final industrialization source code, tests, six selected notebooks, the architecture diagram and aggregate results. Earlier research notebooks and obsolete Lambda revisions are intentionally omitted. See [industrialization release notes](docs/SOURCE_RELEASE.md) for configuration and deployment boundaries. Raw radio data, model binaries, cloud logs and private Git history are kept separately. Cloud deployment requires a configured SageMaker pipeline, dedicated IAM roles and trusted artifacts. A new independently sourced batch with verified provenance is required before production activation.

## Engineering contributions

- Radio KPI processing and chronological machine learning experiments.
- Temporal feature engineering and feature selection for LTE and NR.
- Event-driven orchestration of the AWS model lifecycle.
- Dataset integrity, idempotency and model version governance.
- Conditional promotion, rollback and recovery mechanisms.
- FastAPI inference, persistence, scheduled replay and observability.
- Infrastructure as Code, containerization and automated regression testing.

## Roadmap

- Validate the public configuration against independently provisioned AWS resources.
- Obtain a fresh candidate batch with verified provenance and independent evaluation coverage.
- Provision least-privilege IAM roles and review operational promotion policies.
- Extend monitoring and reproducibility with additional authorized datasets.

---

**Mahdi Ben Halima** · [GitHub portfolio](https://github.com/MahdiBenHalima)

Machine Learning · MLOps Engineering · Cloud Computing · Telecommunications
