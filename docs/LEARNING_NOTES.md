# Learning Notes

My study guide for this project: the key concepts, the decisions I made, and interview
questions I should be able to answer. Updated after each milestone.

---

## Milestone 0 — Project scaffolding

### What was built
- `pyproject.toml`: one file for dependencies and tool config (Ruff, mypy, pytest).
  Dependencies are split into extras: the base set is what the **API** needs at runtime;
  `train` adds MLflow/SHAP/plotting; `dev` adds test and lint tools. This keeps the
  serving image small.
- `configs/config.yaml` + `src/fraud/config.py`: all assumptions (split fractions, cost
  model, paths) live in one YAML file and are validated by Pydantic at load time.
- `Makefile`: short, memorable commands (`make check` runs exactly what CI runs).
- GitHub Actions CI: Ruff lint/format, mypy (strict), pytest on Python 3.11 and 3.12.
- `src/` layout: code is an installable package (`pip install -e .`), so notebooks,
  scripts, tests, and the API all import the same functions.

### Key decisions
| Decision | Why |
|---|---|
| `src/` layout, installable package | Tests run against the installed package, not whatever happens to be on the path; notebooks import the same code as production. |
| Config validated with Pydantic, `extra="forbid"` | A typo like `chargebak_fee` fails loudly instead of silently using a default. |
| Strict mypy | Catches shape/type bugs (e.g. passing a Series where a DataFrame is expected) before runtime. |
| Data and model artifacts git-ignored | Raw data is large and licensed by Kaggle; artifacts are reproducible from code + config. |

### Interview questions
**Q: Why not just do everything in a notebook?**
A: Notebooks are good for exploration but hard to test, review, and reuse. The model has to
compute features the same way in training and serving; if feature code lives in a notebook,
the API would need a copy of it, and the copies drift apart ("training/serving skew").
Putting it in a package means one implementation, unit-tested, imported everywhere.

**Q: What does your CI check and why?**
A: Lint (style and common bugs), type checking, and tests on every PR, so broken code
can't be merged. Tests use synthetic data so CI doesn't need private Kaggle credentials.

**Q: How do you keep secrets out of the repo?**
A: Kaggle auth is done once with `kaggle auth login` (OAuth; credentials cached outside the
repo by the CLI, so my code never touches a key), and
`kaggle.json`/`.env` are in `.gitignore` as a second safety net.

---

## Milestone 2 — Feature pipeline and time-based split

### What was built
- `data/split.py`: chronological 70/15/15 train/validation/test split using timestamp
  cut-offs (rows sharing a timestamp never straddle a boundary).
- `features/row.py`: features from a transaction alone: hour, relative day-of-week,
  log amount, amount "cents", and a card-account proxy `uid`.
- `features/aggregates.py`: **point-in-time** per-entity aggregates (prior count, prior
  mean amount, amount ÷ prior mean, seconds since previous transaction) for `uid` and
  `card1`. Two implementations: vectorized (training) and an `EntityStateStore` (serving).
- `features/encoding.py`: `VocabularyEncoder` (fixed category list, rare/unseen →
  `__other__`) and `FrequencyEncoder` (ID → share of training rows), both fitted on train only.
- `features/pipeline.py`: glues it together; saves fitted state as JSON for the API.

### Key concepts
**Data leakage**: the model sees information during training that it won't have when
making real decisions, so offline scores look better than production. Three places it
can sneak in here, and what I did about each:
| Leak | Mitigation |
|---|---|
| Random split mixes past and future (same card in train and test, same fraud ring) | Split by time |
| Aggregates computed over all of a card's history include *future* transactions | Point-in-time aggregates: cumulative stats *shifted by one*, so a row only sees earlier rows. Tested: appending future rows does not change past features. |
| Encoders fitted on all data (e.g. frequency of a card across train + test) | Encoders fit on train split only; unseen values → 0 / `__other__` |

**Why the uid trick works**: IEEE-CIS has no customer ID. `D1` = days since the card was
first used, so `transaction_day − D1` is the card's first-use date, constant across that
card's transactions. `card1 + addr1 + first-use day` therefore approximates one card
account. It is a proxy: two cards can collide, and missing `D1`/`addr1` merges unrelated cards.

**Training/serving skew**: the feature values a model sees in production differ from those
in training because the code differs. I compute aggregates two ways (batch vs. online),
so a test streams rows through the online store and asserts the values match the batch
version exactly.

### Interview questions
**Q: Why did you split by time and not randomly / with stratified K-fold?**
A: The model is used to score *future* transactions. Fraud patterns drift, and fraudsters
hit the same cards repeatedly over a few days. A random split lets the model see the same
card's other fraudulent transactions in training, which inflates scores. A time split
estimates performance on data from after the training period, which is the real use case.

**Q: Isn't computing aggregates on the full dataset before splitting a leak?**
A: Not for point-in-time aggregates: each row only uses rows strictly before it, and no
labels. A validation transaction using a card's training-period history is realistic,
because in production that history exists. What *would* leak is anything fitted (like encoders)
or any statistic using the label (e.g. a card's past fraud rate is risky, since chargeback
labels arrive weeks later, so the label isn't known at decision time).

**Q: Why frequency encoding for card1 instead of one-hot or target encoding?**
A: ~10k+ values make one-hot huge and sparse. Target encoding is powerful but easy to
leak (needs out-of-fold fitting) and labels are delayed in fraud. Frequency is
leak-free and captures "rare card/address", which is a useful risk signal.

**Q: How would you serve the aggregates in production?**
A: A streaming job updates per-card state (count, sum, last timestamp) in a low-latency
store like Redis/DynamoDB as transactions arrive; the scoring service reads it. My
`EntityStateStore` is an in-memory stand-in, built from history, read-only at serving time.

---

## Milestones 3–5 — Models, imbalance, evaluation, threshold, MLflow

### What was built
- `models/baseline.py`: logistic regression (median imputation + missing indicators,
  quantile→normal scaling, one-hot categoricals, `class_weight="balanced"`).
- `models/gbm.py`: LightGBM with three imbalance strategies (none / class weight /
  undersampling), early stopping on validation PR-AUC.
- `evaluation/`: PR-AUC, ROC-AUC, Brier, threshold metrics; business-cost threshold
  search; isotonic calibration + expected calibration error (ECE); figures.
- `models/train.py`: one command (`make train`) runs everything and writes
  `reports/metrics.json`, `reports/results.md`, and figures. Every number in the README
  is copied from those files.
- `models/bundle.py` + `models/registry.py`: the serving bundle, logged to MLflow as a
  pyfunc model and registered with the alias `champion`.

### Key concepts
**Why PR-AUC over ROC-AUC as the primary metric?** ROC-AUC uses the false-positive *rate*
(FP / all legit). With ~96% legit transactions, even thousands of false alarms are a tiny
rate, so ROC-AUC looks great while the fraud team drowns in alerts. Precision (TP / all
flagged) directly measures how many alerts are real, and PR-AUC's no-skill baseline is
the fraud rate, so it is honest for rare events.

**Imbalance strategies**
| Strategy | What it does | Trade-off |
|---|---|---|
| None | Train on the natural distribution | Probabilities roughly calibrated; trees still rank fine |
| Class weight | Fraud errors cost #legit/#fraud times more in the loss | Inflates probabilities; can overfit the few frauds |
| Undersampling | Keep all fraud, sample k legit per fraud | Fast; discards data; inflates probabilities |
Key insight: imbalance mostly matters for *thresholding and calibration*, not ranking.
A strong tree model often ranks just as well without reweighting, which is why the
comparison is worth running instead of assuming.

**Calibration**: a model is calibrated if, among transactions scored 0.2, ~20% are fraud.
Reweighting breaks this. Isotonic regression learns a monotone mapping score→probability
on held-out data. Monotone = ranking unchanged (ROC-AUC unchanged up to ties); only the
probability scale is fixed. Measured with ECE (avg |predicted − observed| across bins)
and Brier score.

**Cost-based threshold**: 0.5 is arbitrary. I minimize
`Σ_missed (amount + chargeback_fee) + #false_alarms × review_cost` over thresholds on
the validation set, then report the test-set cost once. Because missed-fraud cost scales
with the amount but false-alarm cost is flat, the optimal threshold is usually far below 0.5.

**What is tuned on what** (avoiding test-set leakage):
| Decision | Data used |
|---|---|
| Encoder vocabularies/frequencies | train |
| Model weights | train |
| Early stopping, model selection, calibration, threshold | validation |
| Final reported numbers | test, used once |
Caveat to mention: validation is reused for several decisions, so validation scores are
slightly optimistic; that's why the final numbers come from test.

**MLflow**: one parent run per training job, a nested run per model, logging params,
metrics, figures, and the bundle. The best model is registered as a *pyfunc* that takes
raw transactions, so the registry entry includes feature engineering + calibration +
threshold, not just the bare booster. The `champion` alias lets serving code load
`models:/fraud-detector@champion` without hardcoding a version.

### Interview questions
**Q: How did you choose the decision threshold?**
A: By business cost, not F1. I wrote down explicit assumptions (missed fraud = amount +
$20 chargeback fee; false alarm = $5 review/friction), swept thresholds on validation,
and took the minimum. Those numbers are assumptions; in a real team I'd get them from
finance/ops, and the code makes them one-line config changes.

**Q: Your model is trained with class weights. Can you trust its probabilities?**
A: Not raw; weighting inflates them. I calibrate with isotonic regression on validation
and check calibration on test with a reliability diagram, ECE, and Brier score.

**Q: Why is logistic regression worse here?** (fill in with real numbers after the run)
A: Fraud signals are interactions and non-monotone effects (e.g. a high amount is risky *for
a new card*, normal for an old one). Linear models need those crafted by hand;
trees learn them. LR is still valuable as a sanity baseline.

**Q: What would you monitor in production?**
A: Input drift (feature distributions vs training, e.g. PSI), score distribution and
alert rate, latency, and, once chargeback labels arrive weeks later, precision/recall
and realized cost. Retrain on a schedule or when drift/cost crosses a threshold.

---

## Milestone 6 — Explainability (SHAP)

**SHAP in one sentence**: it splits a single prediction into additive per-feature
contributions (in log-odds), fairly, using Shapley values from game theory, such that
`base value + Σ contributions = model output`. A test checks exactly that identity.

- **Global importance** = mean |SHAP| over many transactions: how much each feature moves
  predictions on average. Better than LightGBM split counts, which overweight
  high-cardinality features that are split on often but matter little.
- **Local explanation** = SHAP values for one transaction ("flagged because the amount is
  4× this card's average and the card is 2 days old"). The API returns the top 5.
- I use LightGBM's built-in exact TreeSHAP (`pred_contrib=True`), so offline reports and the
  live API use the same computation, and serving doesn't need the `shap` library.

**Q: Is SHAP importance causal?** No. It explains what the *model* uses, not what causes
fraud. Correlated features also share credit in ways that can be unintuitive.

**Q: Why do explanations matter for fraud?** Analysts need a reason to act on an alert;
customers (and regulators, for declines) may be owed an explanation; and explanations are
how you catch a model relying on a leaky or spurious feature.

---

## Milestones 7–8 — API and Docker

### What was built
- FastAPI app: `POST /predict`, `POST /predict/batch` (1–1,000), `GET /health`.
  Pydantic validates types, ranges (amount > 0, counts ≥ 0), enums (ProductCD), required
  fields, and **rejects unknown fields** (a typo'd field name should fail, not be
  silently treated as missing).
- The model is loaded once at startup (FastAPI lifespan), not per request.
- `X-Process-Time-Ms` header on every response; `make benchmark` measures p50/p95/p99.
- Docker: slim API image with runtime deps only (no MLflow/SHAP), pinned versions,
  non-root user, health check; model mounted read-only. Compose also runs the MLflow UI.

### Interview questions
**Q: How do you avoid training/serving skew?** The API calls the same `ModelBundle.predict`
that the offline evaluation and the MLflow pyfunc use; the history aggregates come from a
store tested to match the batch computation exactly; and a test asserts the HTTP response
equals a direct bundle prediction.

**Q: What would change for real production?** Per-card state would live in a streaming
feature store (Kafka + Redis/Flink), updated on every transaction; the snapshot here is
frozen at training time. Add auth, rate limiting, request logging for later labeling,
model/feature drift monitoring, canary or shadow deployment for new models, and horizontal
scaling behind a load balancer.

**Q: Why are the endpoints `def` and not `async def`?** Scoring is CPU-bound. Sync
endpoints run in FastAPI's thread pool, so one slow request doesn't block the event loop.

**Q: Why not bake the model into the image?** Code and model have different release
cycles. Mounting (or pulling from the registry at start) lets you ship a new model without
rebuilding the image, and keeps large binaries out of the image layers.
