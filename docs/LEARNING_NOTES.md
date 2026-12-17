# Learning Notes

My study guide for this project: the key concepts, the decisions I made, and interview
questions I should be able to answer. Every number here comes from `reports/metrics.json`,
`reports/latency.json`, or the executed EDA notebook.

---

## Milestone 0: Project scaffolding

### What was built
- `pyproject.toml`: dependencies and tool config (Ruff, mypy, pytest) in one file. Extras
  split by use: the base set is what the **API** needs; `train` adds MLflow/SHAP/plotting;
  `dev` adds test/lint tools. The serving image installs only the base set.
- `configs/config.yaml` + `src/fraud/config.py`: every assumption (split fractions, cost
  model, hyperparameters, paths) in one YAML file, validated by Pydantic at load time.
- `Makefile`: memorable commands; `make check` runs exactly what CI runs.
- GitHub Actions: Ruff lint/format, strict mypy, pytest on Python 3.11 and 3.12, plus a
  Docker image build.
- `src/` layout: an installable package, so notebooks, scripts, tests, and the API import
  the same code.

### Key decisions
| Decision | Why |
|---|---|
| Installable package, `src/` layout | Tests run against the package, not files that happen to be on the path; notebook and API share code |
| Pydantic config with `extra="forbid"` | A typo like `chargebak_fee` fails loudly instead of silently using a default |
| Strict mypy | Catches type bugs (e.g. Series vs DataFrame) before runtime |
| Data and model artifacts git-ignored | Data is large and third-party; artifacts are reproducible from code + config |

### Interview questions
**Q: Why not just do everything in a notebook?**
A: Notebooks are good for exploration but hard to test, review, and reuse. The model must
compute features identically in training and serving; if feature code lives in a notebook,
the API needs a copy, and copies drift ("training/serving skew"). One package, unit-tested,
imported everywhere.

**Q: What does CI check?** Lint, types, tests, and that the Docker image builds, on every
PR. Tests use synthetic data, so CI needs no dataset download.

---

## Milestone 1: Data and EDA

### Dataset choice (a real-world constraint worth talking about)
I first built the pipeline for the IEEE-CIS dataset, which has card identifiers, but its data
sits behind a Kaggle *competition* rules gate. I switched to the ULB credit-card dataset: a
plain public dataset that anyone can download with `make data`, which makes the project fully
reproducible. The tradeoff: ULB has **no card/customer ID** and its features are
**anonymized PCA components (V1–V28)**, so per-card behavioral features are impossible and
explanations name components rather than business concepts. The IEEE version is in the git
history (it was removed rather than kept as untested code).

### EDA findings (`notebooks/01_eda.ipynb`)
- 284,807 transactions, **492 fraud (0.17%, 1 in 579)**. Always predicting "legit" = 99.83%
  accuracy, so accuracy is useless.
- No missing values. 1,854 rows duplicate another row (32 fraud), and 1,825 have amount 0
  (27 fraud). Both are kept as real events.
- Amount: fraud **median EUR 9.25 vs 22.00** legit, but the fraud rate is **U-shaped**: 0.41%
  below EUR 1 and at EUR 500–1,000, 0.06% at EUR 10–50. That fits the pattern of tiny
  "test charges" followed by bigger purchases. The non-linear shape favors trees.
- Time: lowest volume at hours 2–5 and 26–29, which means the file starts near midnight. Fraud
  is **0.62% of transactions at night (hours 1–6) vs 0.14%** otherwise.
- Strongest single features (KS statistic): V14 0.84, V10 0.80, V12 0.78, V4 0.77.
- Leakage check: 896 test rows have features identical to a training row, but **none are
  fraud** (they're recurring charges like EUR 1.98), so no fraud labels leak across the split.

### Interview questions
**Q: What did EDA change in your modeling?** PR-AUC instead of accuracy; an `hour`
feature (night fraud concentration) but no raw `Time`; `log(amount)` for the linear model;
trees for the U-shaped amount effect; confidence intervals because the test set has only ~50 frauds.

---

## Milestone 2: Features and the time-based split

### What was built
- `data/split.py`: chronological 70/15/15 split using timestamp cut-offs (rows with the same
  timestamp never straddle a boundary). Result: train hours 0–36.9, valid 36.9–42.0, test 42.0–48.0.
- `features/row.py`: `build_features`: V1–V28, Amount, `hour`, `amt_log`, `amt_cents`.
  It has no fitted state, and the API calls the same function.

### Key concepts
**Data leakage**: the model sees information during training that it won't have at
decision time, so offline scores beat production.
| Leak | Mitigation here |
|---|---|
| Random split trains on the future | Split by time |
| Raw `Time` lets the model learn "where in this 48-hour window" | Excluded; only hour of day used |
| Fitting anything (scaler, calibrator, threshold) on test | Scaler fit on train; calibrator + threshold on validation; test used once |
| Provider fitted PCA on all data | Can't fix; documented as a limitation |

### Interview questions
**Q: Why a time-based split instead of random / stratified K-fold?**
A: The model scores *future* transactions. Fraud patterns drift and fraud comes in bursts. A random
split lets the model see near-identical events from the same burst in training, inflating
scores. A time split estimates performance on data after the training period, which is the real use.

**Q: What features would you add with richer data?** Per-card point-in-time aggregates:
transaction count in the last hour/day, amount vs. the card's historical mean, time since the
card's previous transaction, new merchant/device for this card. "Point-in-time" means each row
only uses transactions *before* it (cumulative stats shifted by one), to avoid future leakage.
In production they'd be served from an online feature store updated by a stream.

---

## Milestones 3–5: Models, imbalance, evaluation, threshold, MLflow

### What was built
- Logistic regression baseline (standardized features, `class_weight="balanced"`).
- LightGBM with three imbalance strategies (none / class weight / undersampling), early
  stopping on validation PR-AUC.
- Metrics (PR-AUC, ROC-AUC, Brier, precision/recall at thresholds), **bootstrap 95% CIs**,
  business-cost threshold search, Platt calibration, ECE, figures.
- `make train` does all of it and writes `reports/metrics.json`, `reports/results.md`, and figures.
- The serving bundle is logged to MLflow as a pyfunc and registered as `fraud-detector@champion`.

### Results (test set: 42,721 transactions, 52 frauds)
| Model | Valid PR-AUC | Test PR-AUC [95% CI] |
|---|---:|---:|
| LogReg (balanced) | 0.844 | 0.711 [0.579, 0.844] |
| LightGBM none | 0.857 | 0.767 [0.653, 0.870] |
| LightGBM class weight | 0.814 | 0.739 [0.621, 0.852] |
| LightGBM undersample (selected) | 0.866 | 0.757 [0.640, 0.865] |

At the cost-optimal threshold (0.064): precision 0.50, recall 0.75, 0.18% of transactions
flagged, test cost EUR 2,827 vs EUR 7,209 with no model (−60.8%). Calibration: ECE 0.0118 → 0.0003.

### Key concepts
**PR-AUC vs ROC-AUC**: ROC uses the false-positive *rate* (FP / all legit). With 99.8% legit,
thousands of false alarms are still a tiny rate, so ROC-AUC looks great while analysts drown.
Precision (TP / flagged) measures how many alerts are real; PR-AUC's no-skill baseline is
the fraud rate (0.12% on test).

**Imbalance strategies**: none / class weight / undersample. Finding: undersampling
to **2,304 rows** (all 384 training frauds + 5 legit each) matched models trained on 199,364
rows, in 1.5 s. Class weighting was worst and slowest (3,645 rounds). Lesson: imbalance
mostly affects calibration and thresholds, not ranking, so test the options instead of assuming.

**Bootstrap CIs**: resample the test set with replacement 1,000 times and recompute the
metric. The 2.5th–97.5th percentiles give a 95% interval. With 52 frauds the intervals are
wide (~±0.11 PR-AUC) and overlap, so **I can't claim one model is clearly better**. Saying so
is a strength, not a weakness.

**Calibration (Platt scaling)**: fits `sigmoid(a·logit(score) + b)` on validation.
Learned a = 1.18, b = −4.19: undersampled scores were far too high and are shifted down.
Platt over isotonic because there are only 56 validation frauds: 2 parameters can't overfit,
a free-form step function can. ECE uses fixed log-spaced bins; I first used equal-count bins,
noticed they collapsed (almost all predictions are tiny), and that flattered ECE.

**Cost-based threshold**: minimize `Σ_missed (amount + EUR 20) + #false_alarms × EUR 5`
on validation. It chose 0.064, but **on test 0.5 did slightly better** (EUR 2,683 vs 2,827).
With ~50 frauds per window, the optimum is noisy. The fix is more data or time-series
cross-validation to choose the threshold across several windows.

**What is fit on what**
| Decision | Data |
|---|---|
| Model weights, scaler | train |
| Early stopping, model selection, calibration, threshold | validation |
| Reported numbers | test, once |

**MLflow**: a parent run per training job with a nested run per model. It logs params, metrics,
figures, and the bundle. It registers a pyfunc (raw transaction in → probability + decision out)
and uses the `champion` alias, so serving code loads `models:/fraud-detector@champion`.

### Interview questions
**Q: How did you choose the threshold, and did it work?** By minimizing business cost on
validation under stated assumptions. On test, the cost-optimal threshold cut cost 60.8% vs no
model, but a plain 0.5 was slightly better, because thresholds tuned on ~50 frauds are noisy. I'd use
rolling time-series validation to pick a more stable threshold.

**Q: Why did undersampling work so well?** Trees mostly need to learn the fraud region.
Thousands of nearly identical easy legit transactions add little, so keeping 5 per fraud preserves
the decision boundary at ~1% of the data. The cost is inflated probabilities, which
calibration fixes.

**Q: Is LightGBM really better than logistic regression here?** On point estimates, yes (test
PR-AUC 0.757 vs 0.711), but the 95% CIs overlap. The PCA features are already fairly linearly
separable (LR ROC-AUC 0.978). I'd want more data before claiming a meaningful gap.

**Q: What would you monitor in production?** Input drift (e.g. PSI per feature), the score
distribution and alert rate, latency, and, once chargebacks arrive weeks later, precision,
recall, and realized cost. Retrain on a schedule or when drift or cost crosses a limit.

---

## Milestone 6: Explainability (SHAP)

**SHAP**: splits one prediction into additive per-feature contributions (log-odds), based on
Shapley values from game theory: `base value + Σ contributions = model output`. A unit test
checks exactly that identity.

- **Global**: mean |SHAP| on the test split: V14 0.84, V4 0.73, V10 0.45, V12 0.42, hour 0.30.
  The top four are the EDA's most separating features (a nice consistency check), and the
  engineered `hour` ranks 5th.
- **Local**: the highest-scored test fraud (p = 0.988): V14 = −13.0 alone adds +3.38 log-odds.
  The API returns the top 5 contributions per transaction.
- Computed with LightGBM's built-in exact TreeSHAP (`pred_contrib=True`): offline report and
  live API use the same computation, and serving doesn't need the `shap` package.

**Q: Is SHAP importance causal?** No. It describes what the model uses, not what causes
fraud. Correlated features share credit in unintuitive ways.

**Q: Why do explanations matter for fraud?** Analysts need a reason to act on an alert,
customers and regulators may be owed one for declines, and explanations expose a model
relying on a leaky or spurious feature.

---

## Milestones 7–8: API and Docker

### What was built
- FastAPI: `POST /predict`, `POST /predict/batch` (1–1,000), `GET /health` (503 if no model).
  Pydantic validates types, ranges (amount ≥ 0, time ≥ 0, |V| ≤ 1,000), rejects NaN/inf, and
  **rejects unknown fields** (a typo should fail, not be ignored).
- Model loaded once at startup. `X-Process-Time-Ms` header on every response.
- Measured: **2.1 ms p50 / 2.5 ms p99** per single prediction (client round-trip, 1,000
  real transactions, laptop) and **5.7 ms p50 for a batch of 50**.
- Docker: slim API image (runtime deps only, pinned versions, non-root user, health check),
  model mounted read-only; Compose also runs the MLflow UI (port 5001, because macOS AirPlay uses 5000).

### Interview questions
**Q: How do you avoid training/serving skew?** The API, the offline evaluation, and the MLflow
pyfunc all call the same `build_features` and `ModelBundle.predict`. A test asserts the HTTP
response equals a direct bundle prediction.

**Q: Why sync `def` endpoints, not `async def`?** Scoring is CPU-bound. Sync endpoints run in
FastAPI's thread pool, so a slow request doesn't block the event loop.

**Q: Why not bake the model into the image?** Code and models change on different schedules;
mounting (or pulling from the registry at start) ships a new model without a rebuild and keeps
large binaries out of image layers.

**Q: What would change for real production?** Auth and rate limiting; request logging for
later labeling; an online feature store for per-card features; drift and latency monitoring;
shadow/canary rollout of new registry versions; horizontal scaling behind a load balancer.
