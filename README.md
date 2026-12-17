# Transaction Fraud Detection System

[![CI](https://github.com/farhansadaat/transaction-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/farhansadaat/transaction-fraud-detection/actions/workflows/ci.yml)

An end-to-end fraud detection system on real card transactions: chronological evaluation,
an imbalance-strategy comparison, probability calibration, a decision threshold chosen by
business cost, SHAP explanations, MLflow tracking and model registry, a FastAPI scoring
service, Docker, and CI.

**Headline (test set: the final 6 hours of data, never used for any decision):** LightGBM reaches
**PR-AUC 0.757** (95% CI 0.640–0.865) against a 0.12% fraud rate, catches **75% of fraud
with 50% precision while flagging 0.18% of transactions**, and cuts the modeled fraud
cost by **60.8%** compared with no model. The API serves a single prediction with SHAP reasons in
**2.1 ms p50** (2.5 ms p99).

---

## Problem

Card fraud is rare (here 0.17% of transactions) and expensive. A useful model must:
1. **rank** transactions so the riskiest are reviewed first (measured by PR-AUC, not accuracy:
   predicting "never fraud" is 99.83% accurate and useless);
2. output **trustworthy probabilities** (calibration), so a 0.8 really means ~80% fraud;
3. make a **decision** at a threshold that balances missed fraud against false alarms;
4. **explain** each decision to the analyst reviewing it;
5. be **evaluated honestly**, on transactions from *after* the training period.

## Data

[ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions by European cardholders over 48 hours in September 2013, of which 492 are fraud.
`V1`–`V28` are PCA components of confidential features, `Amount` is in EUR, and `Time` is seconds
since the first transaction. It is a public dataset: `make data` downloads it with no Kaggle
account. Raw data is never committed.

## Results

All numbers below come from one run of `make train` (also `make explain`, `make benchmark`) and are
copied from [`reports/results.md`](reports/results.md) / [`reports/metrics.json`](reports/metrics.json).
Training is deterministic (seed 42): re-running reproduces them.

Chronological split: **train** hours 0–36.9 (199,364 tx, 384 frauds) → **validation** hours
36.9–42.0 (42,722 tx, 56 frauds) → **test** hours 42.0–48.0 (42,721 tx, 52 frauds).

### Model comparison

Model selection uses **validation** PR-AUC only. Test intervals are bootstrap 95% CIs.

| Model | Valid PR-AUC | Test PR-AUC [95% CI] | Test ROC-AUC [95% CI] | Train (s) |
|---|---:|---:|---:|---:|
| Logistic regression (class-balanced) | 0.844 | 0.711 [0.579, 0.844] | 0.978 [0.961, 0.993] | 0.2 |
| LightGBM, no reweighting | 0.857 | 0.767 [0.653, 0.870] | 0.981 [0.966, 0.993] | 3.2 |
| LightGBM, class weights | 0.814 | 0.739 [0.621, 0.852] | 0.918 [0.859, 0.967] | 29.7 |
| **LightGBM, undersampled (selected)** | **0.866** | 0.757 [0.640, 0.865] | 0.987 [0.977, 0.995] | 1.5 |

How to read this: all three LightGBM variants beat the linear baseline on test PR-AUC, but
**with only 52 test frauds the confidence intervals overlap heavily**, so the data cannot
separate them with confidence. Undersampling won on validation while training on **2,304 rows instead of 199,364** (all
frauds + 5 legit per fraud). Class weighting was the weakest and slowest LightGBM variant (lowest
validation PR-AUC, test ROC-AUC 0.918) and needed 3,645 boosting rounds vs. 198–322 for the others.

### Decisions on the test set (selected model, calibrated)

Thresholds are fixed on validation, then applied once to test.

| Threshold rule | Threshold | Precision | Recall | Flagged | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Minimum business cost (on validation) | 0.064 | 0.500 | 0.750 | 0.183% | 39 | 39 | 13 |
| Default 0.5 | 0.500 | 0.864 | 0.731 | 0.103% | 38 | 6 | 14 |
| 80% recall on validation | 0.310 | 0.809 | 0.731 | 0.110% | 38 | 9 | 14 |

**Business cost** (assumptions below; EUR):

| Policy | Test-set cost |
|---|---:|
| Approve everything (no model) | 7,209 |
| Block everything | 213,345 |
| Model @ default 0.5 | 2,683 |
| Model @ cost-optimal threshold | 2,827 |

The model cuts cost by **EUR 4,381 (60.8%)** versus no model. An honest note: the threshold that minimized cost on
validation (0.064) did slightly *worse* on test than 0.5, and the "80% recall" threshold
achieved 73% recall on test. With ~50 frauds per split, thresholds tuned on one 5-hour window
transfer imperfectly to the next. That is a limitation of the data size, discussed below.

**Calibration** (test): Platt scaling cut expected calibration error from **0.0118 to 0.0003**
and the Brier score from 0.0031 to 0.0004. Undersampling inflates raw scores, so calibration matters here.

| | | |
|:---:|:---:|:---:|
| ![PR curves](reports/figures/pr_curves.png) | ![Cost curve](reports/figures/cost_curve.png) | ![Calibration](reports/figures/calibration.png) |
| ![Confusion matrix](reports/figures/confusion_matrix.png) | ![SHAP beeswarm](reports/figures/shap_beeswarm.png) | ![SHAP waterfall](reports/figures/shap_waterfall_example.png) |

### Explainability

Global importance (mean |SHAP|, test split): **V14** 0.84, **V4** 0.73, **V10** 0.45,
**V12** 0.42, **hour** 0.30. The top four match the features the EDA found most separating
(Kolmogorov–Smirnov 0.77–0.84), and the engineered `hour` feature ranks 5th. Each API
response includes the top-5 SHAP contributions for that transaction.

### Serving latency

`make benchmark`: 1,000 sequential requests with real test-period transactions against the
local API (Apple Silicon laptop, Python 3.12), including SHAP explanations:

| | p50 | p95 | p99 |
|---|---:|---:|---:|
| Single prediction, client round-trip | 2.1 ms | 2.2 ms | 2.5 ms |
| Single prediction, server time (`X-Process-Time-Ms`) | 1.8 ms | 1.9 ms | 2.0 ms |
| Batch of 50, client round-trip | 5.7 ms | 5.9 ms | 5.9 ms |

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (make data / train / explain)"]
        K[(Kaggle public dataset)] -->|make data| P[(Parquet cache)]
        P --> S[Chronological split<br/>70 / 15 / 15]
        S --> F[build_features]
        F --> M[LogReg + LightGBM x3<br/>imbalance strategies]
        M -->|best valid PR-AUC| C[Platt calibration<br/>+ cost-optimal threshold]
        C --> B[[Model bundle<br/>booster, calibrator, threshold]]
        M -.params, metrics, figures.-> ML[(MLflow tracking)]
        B -.pyfunc, alias champion.-> R[(MLflow model registry)]
        B --> X[SHAP report]
    end
    subgraph Online["Online (docker compose up)"]
        U[Client] -->|POST /predict, /predict/batch| A[FastAPI + Pydantic]
        A --> F2[build_features<br/>same code as training]
        F2 --> B2[[Model bundle]]
        B2 -->|probability, decision,<br/>top-5 SHAP reasons| U
        UI["MLflow UI (port 5001)"] --- ML
    end
    B -. mounted read-only .-> B2
```

## How to run

Requires Python 3.11+ and (for Docker) Docker or Colima. On macOS, LightGBM also needs
`brew install libomp`.

```bash
make setup          # create .venv and install everything
make data           # download dataset (public, no login) -> data/processed/transactions.parquet
make eda            # re-execute notebooks/01_eda.ipynb
make train          # train + evaluate + register; writes reports/ and artifacts/model/ (~90 s)
make explain        # SHAP report -> reports/figures, reports/shap_importance.csv
make check          # ruff + mypy --strict + pytest (what CI runs)

docker compose up --build   # API http://localhost:8000/docs  |  MLflow UI http://localhost:5001
make serve && make benchmark   # (alternative) local API + latency benchmark
```

Try it in the browser at http://localhost:8000/docs (the request body is pre-filled with a real
transaction from the dataset). Response shape: `{"transaction_id", "fraud_probability", "decision": "flag"|"approve", "threshold",
"top_features": [{"feature", "value", "contribution"}, ...]}`. `POST /predict/batch` takes
`{"transactions": [...]}` (1–1,000). `GET /health` returns 503 until a model is loaded.

## Project structure

```
src/fraud/
  config.py              typed, validated config (configs/config.yaml)
  data/                  download, Parquet loader, chronological split
  features/              schema + build_features (shared by training and serving)
  models/                baseline, LightGBM + imbalance strategies, train pipeline,
                         serving bundle, MLflow pyfunc registry
  evaluation/            metrics + bootstrap CIs, cost threshold, calibration, plots
  explain/               SHAP report
  api/                   FastAPI app, Pydantic schemas, latency benchmark
notebooks/01_eda.ipynb   exploratory analysis with written conclusions
tests/                   43 unit + API tests on synthetic data (CI never downloads data)
docs/LEARNING_NOTES.md   concepts, decisions, and interview Q&A per milestone
```

## Design decisions and tradeoffs

| Decision | Why | Tradeoff |
|---|---|---|
| **Chronological split** (not random) | The model will score future transactions; a random split trains on the future and inflates scores | Smaller, drifting test window (fraud rate 0.19% train → 0.12% test) |
| **PR-AUC** as the primary metric | Its baseline is the fraud rate; ROC-AUC is flattered by 280k easy negatives | Noisier with few positives, so reported with bootstrap CIs |
| **Compare imbalance strategies**, don't assume | Imbalance mostly affects calibration/thresholds, not ranking | Three models to train and compare |
| **Platt scaling** over isotonic | Only 56 validation frauds; 2 parameters don't overfit, isotonic would | Assumes a sigmoid-shaped miscalibration |
| **Threshold by business cost**, not F1 | Missed fraud costs the amount + fee; a false alarm costs a flat review fee | Cost figures are assumptions (below) |
| **Exclude raw `Time`** | It encodes position in this 48-hour window, which doesn't generalize | Uses only `hour` of day |
| **LightGBM `pred_contrib` for SHAP** | Exact TreeSHAP; offline report and API use the same computation; no `shap` at serving | Explanations are in log-odds (pre-calibration) |
| **Pyfunc in the registry** | The registered model includes features + calibration + threshold, not a bare booster | Larger artifact |
| **Model mounted into the container** | Ship new models without rebuilding the image; small runtime-only image | Requires a trained bundle before `docker compose up` |

**Cost assumptions** (`configs/config.yaml`): a missed fraud costs the transaction amount +
EUR 20 chargeback/handling fee; a false alarm costs EUR 5 (manual review and customer friction).
These are illustrative. In practice they'd come from finance/operations.

## Limitations

- **Small and short**: 48 hours, 492 frauds; only 52 in test. Model differences are within
  confidence intervals and tuned thresholds transfer imperfectly (see results).
- **Anonymized features**: V1–V28 are PCA components, so explanations name components, not
  business concepts, and there is **no card/customer ID**, so per-card behavioral features
  (velocity, spend vs. card history), usually the strongest fraud signals, are impossible.
- **Provider-side PCA**: the components were likely fitted on the whole dataset, including the
  test period, a leak that can't be removed here.
- **Label delay ignored**: in reality chargebacks arrive weeks later; here labels are instant.
- **No hyperparameter tuning**: LightGBM uses fixed, conservative defaults, to avoid overfitting a tiny
  validation set.

## Future work

- Data with card/customer IDs (e.g. IEEE-CIS) to add point-in-time per-card aggregates,
  served from an online feature store, with a batch/online parity test.
- Time-series cross-validation (rolling windows) for more stable model and threshold selection.
- Hyperparameter search (e.g. Optuna) scored by time-series CV PR-AUC.
- Drift monitoring (PSI on inputs, score distribution, alert rate) and scheduled retraining.
- Shadow/canary deployment of new registry versions; auth and rate limiting on the API.

## Learning notes

[`docs/LEARNING_NOTES.md`](docs/LEARNING_NOTES.md) explains each component, the reasoning behind
it, and likely interview questions with answers.
