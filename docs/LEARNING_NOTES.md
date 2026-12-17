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
