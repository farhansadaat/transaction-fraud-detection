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
