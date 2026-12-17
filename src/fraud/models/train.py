"""Train, compare, calibrate, threshold, and register the fraud model, end to end.

Usage:
    python -m fraud.models.train          # or: make train

Steps (each model is a nested MLflow run under one parent run):
1. Build features (row + point-in-time aggregates) on the full chronological history.
2. Time-split 70/15/15; fit encoders on train only.
3. Train a logistic-regression baseline and LightGBM with 3 imbalance strategies.
4. Select the LightGBM variant with the best **validation** PR-AUC.
5. Calibrate it (isotonic, on validation) and pick the cost-minimizing threshold on
   validation.
6. Report everything once on the untouched **test** split; save figures, a results
   table, and the serving bundle; register the bundle in the MLflow model registry.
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

from fraud.config import Config, load_config
from fraud.data.load import load_transactions
from fraud.data.split import time_split
from fraud.evaluation.calibration import IsotonicCalibrator, expected_calibration_error
from fraud.evaluation.metrics import ranking_metrics, threshold_for_recall, threshold_metrics
from fraud.evaluation.plots import (
    plot_calibration,
    plot_confusion_matrix,
    plot_cost_curve,
    plot_pr_curves,
    plot_roc_curves,
)
from fraud.evaluation.threshold import baseline_costs, cost_curve, total_cost
from fraud.features.aggregates import EntityStateStore
from fraud.features.pipeline import FeaturePipeline, add_stateless_and_history_features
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
    reports_dir = paths.reports_dir
    figures = paths.figures_dir

    # 1-2. Features + split -------------------------------------------------------------
    feats = add_stateless_and_history_features(df)
    split = time_split(feats, TIME_COL, cfg.split.train_frac, cfg.split.valid_frac)
    pipe = FeaturePipeline().fit(split.train)
    X_tr, X_va, X_te = (pipe.transform(p) for p in (split.train, split.valid, split.test))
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
            "fraud_rate_train": float(y_tr.mean()),
            "fraud_rate_valid": float(y_va.mean()),
            "fraud_rate_test": float(y_te.mean()),
            "valid_start_day": split.valid_start / 86_400,
            "test_start_day": split.test_start / 86_400,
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

        # 3a. Logistic regression baseline ----------------------------------------------
        with mlflow.start_run(run_name="logreg_balanced", nested=True):
            start = time.perf_counter()
            lr = make_logistic_regression(
                pipe.numeric_features,
                pipe.categorical_features,
                cfg.models.logreg_alpha,
                seed=cfg.seed,
            ).fit(X_tr, y_tr)
            secs = time.perf_counter() - start
            s_va, s_te = lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1]
            cand = Candidate(
                "LogReg (balanced)",
                s_va,
                s_te,
                ranking_metrics(y_va, s_va),
                ranking_metrics(y_te, s_te),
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

        # 3b. LightGBM with each imbalance strategy -------------------------------------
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
                    ranking_metrics(y_te, s_te),
                    secs,
                    {"best_iteration": res.best_iteration, "train_rows": res.train_rows},
                )
                mlflow.log_params({"model": "lightgbm", "imbalance": strategy, **res.params})
                _log_metrics("valid", cand.valid_metrics)
                _log_metrics("test", cand.test_metrics)
                mlflow.log_metrics({"train_seconds": secs, **cand.extra})
                candidates[name] = cand
                boosters[name] = res.booster

        # 4. Select on validation PR-AUC (never on test) --------------------------------
        best_name = max(boosters, key=lambda n: candidates[n].valid_metrics["pr_auc"])
        best = candidates[best_name]

        # 5. Calibrate + cost-optimal threshold, both fitted on validation ---------------
        calibrator = IsotonicCalibrator().fit(best.valid_scores, y_va)
        p_va = calibrator.transform(best.valid_scores)
        p_te = calibrator.transform(best.test_scores)
        curve = cost_curve(y_va, p_va, amt_va, cfg.cost)
        t_cost = curve.best_threshold
        t_recall50 = threshold_for_recall(y_va, p_va, 0.5)

        # 6. Final test-set report --------------------------------------------------------
        at = {
            "cost_optimal": threshold_metrics(y_te, p_te, t_cost),
            "default_0.5": threshold_metrics(y_te, p_te, 0.5),
            "recall_50_on_valid": threshold_metrics(y_te, p_te, t_recall50),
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
        final_test = ranking_metrics(y_te, p_te)

        mlflow.log_param("selected_model", best_name)
        mlflow.log_metrics(
            {
                "threshold_cost_optimal": t_cost,
                **{f"final_test_{k}": v for k, v in final_test.items()},
            }
        )
        for label, m in at.items():
            _log_metrics(f"test_at_{label}", m.as_dict())
        _log_metrics("test_cost", test_costs)
        _log_metrics("test", calibration)

        test_scores = {c.name: c.test_scores for c in candidates.values()}
        fig_paths = [
            plot_pr_curves(y_te, test_scores, figures / "pr_curves.png"),
            plot_roc_curves(y_te, test_scores, figures / "roc_curves.png"),
            plot_calibration(
                y_te,
                {f"{best.name}, raw": best.test_scores, f"{best.name}, calibrated": p_te},
                figures / "calibration.png",
            ),
            plot_confusion_matrix(at["cost_optimal"], figures / "confusion_matrix.png"),
            plot_cost_curve(
                curve,
                baseline_costs(y_va, amt_va, cfg.cost)["approve_all"],
                figures / "cost_curve.png",
            ),
        ]
        for fp in fig_paths:
            mlflow.log_artifact(str(fp), artifact_path="figures")

        # Serving bundle: history snapshot covers *all* labeled history (no labels used).
        bundle = ModelBundle(
            booster=boosters[best_name],
            pipeline=pipe,
            calibrator=calibrator,
            store=EntityStateStore.from_history(feats),
            threshold=t_cost,
            metadata={
                "model": best_name,
                "cost_assumptions": cfg.cost.model_dump(),
                "history_end_time": float(feats[TIME_COL].max()),
                "feature_names": pipe.feature_names,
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
            "final_test_calibrated": final_test,
            "thresholds": {"cost_optimal": t_cost, "recall_50_on_valid": t_recall50},
            "test_at_threshold": {k: m.as_dict() for k, m in at.items()},
            "test_costs": test_costs,
            "calibration": calibration,
            "cost_assumptions": cfg.cost.model_dump(),
            "mlflow_run_id": parent.info.run_id,
        }
        if register:
            # Floats, not ints, in the example so MLflow's inferred schema accepts missing values.
            example = df.loc[split.test.index[:3], list(RAW_INPUT_COLS)]
            int_cols = example.select_dtypes("integer").columns
            example = example.astype(dict.fromkeys(int_cols, "float64"))
            summary["registered_version"] = log_and_register(
                bundle_dir, cfg.mlflow.registered_model_name, example
            )

        reports_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = reports_dir / "metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2))
        results_path = reports_dir / "results.md"
        results_path.write_text(render_results_markdown(summary))
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(results_path))
    return summary


def render_results_markdown(s: dict[str, Any]) -> str:
    """Render the run summary as Markdown tables (pasted into the README verbatim)."""
    d = s["data"]
    lines = [
        "# Results",
        "",
        "Generated by `make train` (`python -m fraud.models.train`). Do not edit by hand.",
        "",
        f"Split (by time): train {d['n_train']:,} / valid {d['n_valid']:,} / test {d['n_test']:,} "
        f"transactions; fraud rate {d['fraud_rate_train']:.2%} / {d['fraud_rate_valid']:.2%} / "
        f"{d['fraud_rate_test']:.2%}. Features: {d['n_features']}.",
        "",
        "## Model comparison",
        "",
        "| Model | Valid PR-AUC | Test PR-AUC | Test ROC-AUC | Train time (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, m in s["models"].items():
        mark = " **(selected)**" if key == s["selected_model"] else ""
        lines.append(
            f"| {m['name']}{mark} | {m['valid']['pr_auc']:.4f} | {m['test']['pr_auc']:.4f} | "
            f"{m['test']['roc_auc']:.4f} | {m['train_seconds']:.1f} |"
        )
    lines += [
        "",
        "## Selected model on test (calibrated)",
        "",
        f"PR-AUC {s['final_test_calibrated']['pr_auc']:.4f}, "
        f"ROC-AUC {s['final_test_calibrated']['roc_auc']:.4f}.",
        "",
        "| Threshold | Value | Precision | Recall | Alert rate | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in s["test_at_threshold"].items():
        lines.append(
            f"| {label} | {m['threshold']:.4f} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['alert_rate']:.2%} | {int(m['tp']):,} | {int(m['fp']):,} | {int(m['fn']):,} |"
        )
    c = s["test_costs"]
    ca = s["cost_assumptions"]
    saved = c["approve_all"] - c["model_cost_optimal"]
    lines += [
        "",
        "## Business cost on test",
        "",
        f"Assumptions: missed fraud = amount + ${ca['chargeback_fee']:.0f} fee; "
        f"false alarm = ${ca['false_positive_cost']:.0f}.",
        "",
        "| Policy | Total cost |",
        "|---|---:|",
        f"| Approve everything (no model) | ${c['approve_all']:,.0f} |",
        f"| Block everything | ${c['block_all']:,.0f} |",
        f"| Model @ default 0.5 | ${c['model_default_0.5']:,.0f} |",
        f"| Model @ cost-optimal threshold | ${c['model_cost_optimal']:,.0f} |",
        "",
        f"Cost reduction vs. no model: ${saved:,.0f} ({saved / c['approve_all']:.1%}).",
        "",
        "## Calibration on test",
        "",
        "| | ECE | Brier |",
        "|---|---:|---:|",
        f"| Raw scores | {s['calibration']['ece_raw']:.4f} | {s['calibration']['brier_raw']:.4f} |",
        f"| Isotonic-calibrated | {s['calibration']['ece_calibrated']:.4f} | "
        f"{s['calibration']['brier_calibrated']:.4f} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point: train on the cached IEEE-CIS Parquet table."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    cfg = load_config()
    df = load_transactions(cfg.paths.processed_dir, [ID_COL, TARGET_COL, *RAW_INPUT_COLS])
    summary = run_training(df, cfg)
    print((cfg.paths.reports_dir / "results.md").read_text())
    print(f"MLflow run: {summary['mlflow_run_id']}")


if __name__ == "__main__":
    main()
