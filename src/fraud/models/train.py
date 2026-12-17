"""Train, compare, calibrate, threshold, and register the fraud model, end to end.

Usage:
    python -m fraud.models.train          # or: make train

Steps (each model is a nested MLflow run under one parent run):
1. Build features and split 70/15/15 by time.
2. Train a logistic-regression baseline and LightGBM with 3 imbalance strategies.
3. Select the LightGBM variant with the best **validation** PR-AUC.
4. Calibrate it (Platt scaling) and pick the cost-minimizing threshold, both on validation.
5. Report everything once on the untouched **test** split (with bootstrap 95% CIs); save
   figures, a results table, and the serving bundle; register it in the MLflow registry.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud.config import Config, load_config
from fraud.data.load import load_transactions
from fraud.data.split import time_split
from fraud.evaluation.calibration import PlattCalibrator, expected_calibration_error
from fraud.evaluation.metrics import (
    bootstrap_ci,
    ranking_metrics,
    threshold_for_recall,
    threshold_metrics,
)
from fraud.evaluation.plots import (
    plot_calibration,
    plot_confusion_matrix,
    plot_cost_curve,
    plot_pr_curves,
    plot_roc_curves,
)
from fraud.evaluation.threshold import baseline_costs, cost_curve, total_cost
from fraud.features.row import FEATURE_NAMES, build_features
from fraud.features.schema import AMOUNT_COL, ID_COL, RAW_INPUT_COLS, TARGET_COL, TIME_COL
from fraud.models.baseline import make_logistic_regression
from fraud.models.bundle import ModelBundle
from fraud.models.gbm import IMBALANCE_STRATEGIES, train_lgbm
from fraud.models.registry import log_and_register


@dataclass(frozen=True)
class Candidate:
    """Validation and test scores for one trained model."""

    name: str
    valid_scores: np.ndarray
    test_scores: np.ndarray
    valid_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_seconds: float
    extra: dict[str, Any]


def _log_metrics(prefix: str, metrics: dict[str, float]) -> None:
    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in metrics.items()})


def _ci(y: pd.Series, p: np.ndarray, seed: int) -> dict[str, float]:
    """Bootstrap 95% CIs for PR-AUC and ROC-AUC."""
    pr = bootstrap_ci(y, p, lambda a, b: float(average_precision_score(a, b)), seed=seed)
    roc = bootstrap_ci(y, p, lambda a, b: float(roc_auc_score(a, b)), seed=seed)
    return {"pr_auc_lo": pr[0], "pr_auc_hi": pr[1], "roc_auc_lo": roc[0], "roc_auc_hi": roc[1]}


def run_training(df: pd.DataFrame, cfg: Config, register: bool = True) -> dict[str, Any]:
    """Run the full training pipeline on a raw transactions frame.

    Args:
        df: Raw transactions with :data:`RAW_INPUT_COLS`, the target, and the ID.
        cfg: Project configuration (paths, split, cost, models, MLflow).
        register: Whether to register the final model in the MLflow registry.

    Returns:
        The summary dict that is also written to ``reports/metrics.json``.
    """
    paths = cfg.paths
    figures = paths.figures_dir

    # 1. Split by time, then build features ------------------------------------------------
    split = time_split(df, TIME_COL, cfg.split.train_frac, cfg.split.valid_frac)
    X_tr, X_va, X_te = (build_features(p) for p in (split.train, split.valid, split.test))
    y_tr, y_va, y_te = (p[TARGET_COL].astype(int) for p in (split.train, split.valid, split.test))
    amt_va, amt_te = split.valid[AMOUNT_COL], split.test[AMOUNT_COL]

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    candidates: dict[str, Candidate] = {}

    with mlflow.start_run(run_name="training-pipeline") as parent:
        data_info = {
            "n_train": len(X_tr),
            "n_valid": len(X_va),
            "n_test": len(X_te),
            "frauds_train": int(y_tr.sum()),
            "frauds_valid": int(y_va.sum()),
            "frauds_test": int(y_te.sum()),
            "fraud_rate_train": float(y_tr.mean()),
            "fraud_rate_valid": float(y_va.mean()),
            "fraud_rate_test": float(y_te.mean()),
            "valid_start_hour": split.valid_start / 3600,
            "test_start_hour": split.test_start / 3600,
            "n_features": X_tr.shape[1],
        }
        mlflow.log_params(
            {
                **data_info,
                "chargeback_fee": cfg.cost.chargeback_fee,
                "false_positive_cost": cfg.cost.false_positive_cost,
                "seed": cfg.seed,
            }
        )

        # 2a. Logistic regression baseline ------------------------------------------------
        with mlflow.start_run(run_name="logreg_balanced", nested=True):
            start = time.perf_counter()
            lr = make_logistic_regression(cfg.models.logreg_alpha).fit(X_tr, y_tr)
            secs = time.perf_counter() - start
            s_va, s_te = lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1]
            cand = Candidate(
                "LogReg (balanced)",
                s_va,
                s_te,
                ranking_metrics(y_va, s_va),
                {**ranking_metrics(y_te, s_te), **_ci(y_te, s_te, cfg.seed)},
                secs,
                {},
            )
            mlflow.log_params(
                {
                    "model": "logistic_regression",
                    "alpha": cfg.models.logreg_alpha,
                    "class_weight": "balanced",
                }
            )
            _log_metrics("valid", cand.valid_metrics)
            _log_metrics("test", cand.test_metrics)
            mlflow.log_metric("train_seconds", secs)
            candidates["logreg_balanced"] = cand

        # 2b. LightGBM with each imbalance strategy ---------------------------------------
        boosters = {}
        for strategy in IMBALANCE_STRATEGIES:
            name = f"lgbm_{strategy}"
            with mlflow.start_run(run_name=name, nested=True):
                start = time.perf_counter()
                res = train_lgbm(X_tr, y_tr, X_va, y_va, strategy, cfg.models, cfg.seed)
                secs = time.perf_counter() - start
                s_va = np.asarray(res.booster.predict(X_va), dtype=float)
                s_te = np.asarray(res.booster.predict(X_te), dtype=float)
                cand = Candidate(
                    f"LightGBM ({strategy})",
                    s_va,
                    s_te,
                    ranking_metrics(y_va, s_va),
                    {**ranking_metrics(y_te, s_te), **_ci(y_te, s_te, cfg.seed)},
                    secs,
                    {"best_iteration": res.best_iteration, "train_rows": res.train_rows},
                )
                mlflow.log_params({"model": "lightgbm", "imbalance": strategy, **res.params})
                _log_metrics("valid", cand.valid_metrics)
                _log_metrics("test", cand.test_metrics)
                mlflow.log_metrics({"train_seconds": secs, **cand.extra})
                candidates[name] = cand
                boosters[name] = res.booster

        # 3. Select on validation PR-AUC (never on test) ----------------------------------
        best_name = max(boosters, key=lambda n: candidates[n].valid_metrics["pr_auc"])
        best = candidates[best_name]

        # 4. Calibrate + cost-optimal threshold, both fitted on validation -----------------
        calibrator = PlattCalibrator().fit(best.valid_scores, y_va)
        p_va = calibrator.transform(best.valid_scores)
        p_te = calibrator.transform(best.test_scores)
        curve = cost_curve(y_va, p_va, amt_va, cfg.cost)
        t_cost = curve.best_threshold
        t_recall80 = threshold_for_recall(y_va, p_va, 0.8)

        # 5. Final test-set report ----------------------------------------------------------
        at = {
            "cost_optimal": threshold_metrics(y_te, p_te, t_cost),
            "default_0.5": threshold_metrics(y_te, p_te, 0.5),
            "recall_80_on_valid": threshold_metrics(y_te, p_te, t_recall80),
        }
        test_costs = {
            **baseline_costs(y_te, amt_te, cfg.cost),
            "model_cost_optimal": total_cost(y_te, p_te, amt_te, t_cost, cfg.cost),
            "model_default_0.5": total_cost(y_te, p_te, amt_te, 0.5, cfg.cost),
        }
        calibration = {
            "ece_raw": expected_calibration_error(y_te, best.test_scores),
            "ece_calibrated": expected_calibration_error(y_te, p_te),
            "brier_raw": ranking_metrics(y_te, best.test_scores)["brier"],
            "brier_calibrated": ranking_metrics(y_te, p_te)["brier"],
        }

        mlflow.log_param("selected_model", best_name)
        mlflow.log_metric("threshold_cost_optimal", t_cost)
        for label, m in at.items():
            _log_metrics(f"test_at_{label}", m.as_dict())
        _log_metrics("test_cost", test_costs)
        _log_metrics("test", calibration)

        test_scores = {c.name: c.test_scores for c in candidates.values()}
        approve_all_valid = baseline_costs(y_va, amt_va, cfg.cost)["approve_all"]
        fig_paths = [
            plot_pr_curves(y_te, test_scores, figures / "pr_curves.png"),
            plot_roc_curves(y_te, test_scores, figures / "roc_curves.png"),
            plot_calibration(
                y_te,
                {f"{best.name}, raw": best.test_scores, f"{best.name}, calibrated": p_te},
                figures / "calibration.png",
            ),
            plot_confusion_matrix(at["cost_optimal"], figures / "confusion_matrix.png"),
            plot_cost_curve(curve, approve_all_valid, figures / "cost_curve.png"),
        ]
        for fp in fig_paths:
            mlflow.log_artifact(str(fp), artifact_path="figures")

        bundle = ModelBundle(
            booster=boosters[best_name],
            calibrator=calibrator,
            threshold=t_cost,
            metadata={
                "model": best_name,
                "cost_assumptions": cfg.cost.model_dump(),
                "feature_names": list(FEATURE_NAMES),
                "mlflow_run_id": parent.info.run_id,
            },
        )
        bundle_dir = bundle.save(paths.artifacts_dir / "model")

        summary: dict[str, Any] = {
            "data": data_info,
            "selected_model": best_name,
            "models": {
                k: {
                    "name": c.name,
                    "valid": c.valid_metrics,
                    "test": c.test_metrics,
                    "train_seconds": c.train_seconds,
                    **c.extra,
                }
                for k, c in candidates.items()
            },
            "thresholds": {"cost_optimal": t_cost, "recall_80_on_valid": t_recall80},
            "calibrator": calibrator.to_dict(),
            "test_at_threshold": {k: m.as_dict() for k, m in at.items()},
            "test_costs": test_costs,
            "calibration": calibration,
            "cost_assumptions": cfg.cost.model_dump(),
            "mlflow_run_id": parent.info.run_id,
        }
        if register:
            example = df.loc[split.test.index[:3], list(RAW_INPUT_COLS)].astype("float64")
            summary["registered_version"] = log_and_register(
                bundle_dir, cfg.mlflow.registered_model_name, example
            )

        paths.reports_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = paths.reports_dir / "metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2))
        results_path = paths.reports_dir / "results.md"
        results_path.write_text(render_results_markdown(summary))
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(results_path))
    return summary


def render_results_markdown(s: dict[str, Any]) -> str:
    """Render the run summary as Markdown tables (copied into the README)."""
    d = s["data"]
    lines = [
        "# Results",
        "",
        "Generated by `make train` (`python -m fraud.models.train`). Do not edit by hand.",
        "",
        f"Split by time: train {d['n_train']:,} / valid {d['n_valid']:,} / test "
        f"{d['n_test']:,} transactions, containing {d['frauds_train']} / {d['frauds_valid']} / "
        f"{d['frauds_test']} frauds ({d['fraud_rate_train']:.3%} / {d['fraud_rate_valid']:.3%} / "
        f"{d['fraud_rate_test']:.3%}). Features: {d['n_features']}.",
        "",
        "## Model comparison",
        "",
        "Selection uses validation PR-AUC only. Test intervals: bootstrap 95% CI.",
        "",
        "| Model | Valid PR-AUC | Test PR-AUC [95% CI] | Test ROC-AUC [95% CI] | Train (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, m in s["models"].items():
        mark = " **(selected)**" if key == s["selected_model"] else ""
        t = m["test"]
        lines.append(
            f"| {m['name']}{mark} | {m['valid']['pr_auc']:.3f} | {t['pr_auc']:.3f} "
            f"[{t['pr_auc_lo']:.3f}, {t['pr_auc_hi']:.3f}] | {t['roc_auc']:.3f} "
            f"[{t['roc_auc_lo']:.3f}, {t['roc_auc_hi']:.3f}] | {m['train_seconds']:.1f} |"
        )
    lines += [
        "",
        "## Selected model on test, by decision threshold",
        "",
        "Thresholds are chosen on validation and applied to calibrated test probabilities.",
        "",
        "| Threshold rule | Value | Precision | Recall | Alert rate | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in s["test_at_threshold"].items():
        lines.append(
            f"| {label} | {m['threshold']:.4f} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['alert_rate']:.3%} | {int(m['tp']):,} | {int(m['fp']):,} | {int(m['fn']):,} |"
        )
    c = s["test_costs"]
    ca = s["cost_assumptions"]
    saved = c["approve_all"] - c["model_cost_optimal"]
    lines += [
        "",
        "## Business cost on test",
        "",
        f"Assumptions: missed fraud = amount + EUR {ca['chargeback_fee']:.0f} fee; "
        f"false alarm = EUR {ca['false_positive_cost']:.0f}.",
        "",
        "| Policy | Total cost (EUR) |",
        "|---|---:|",
        f"| Approve everything (no model) | {c['approve_all']:,.0f} |",
        f"| Block everything | {c['block_all']:,.0f} |",
        f"| Model @ default 0.5 | {c['model_default_0.5']:,.0f} |",
        f"| Model @ cost-optimal threshold | {c['model_cost_optimal']:,.0f} |",
        "",
        f"Cost reduction vs. no model: EUR {saved:,.0f} ({saved / c['approve_all']:.1%}).",
        "",
        "## Calibration on test (selected model)",
        "",
        "| | ECE | Brier |",
        "|---|---:|---:|",
        f"| Raw scores | {s['calibration']['ece_raw']:.5f} | {s['calibration']['brier_raw']:.5f} |",
        f"| Platt-calibrated | {s['calibration']['ece_calibrated']:.5f} | "
        f"{s['calibration']['brier_calibrated']:.5f} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: train on the cached Parquet table."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    cfg = load_config()
    df = load_transactions(cfg.paths.processed_dir, [ID_COL, TARGET_COL, *RAW_INPUT_COLS])
    summary = run_training(df, cfg)
    print((cfg.paths.reports_dir / "results.md").read_text())
    print(f"MLflow run: {summary['mlflow_run_id']}")


if __name__ == "__main__":
    main()
