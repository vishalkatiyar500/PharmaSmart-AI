#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# PharmaSmart AI — Phase 6: Independent Model Evaluation

## Objective
Evaluate the frozen Phase 5 model pipelines once on the untouched chronological
test datasets. No model fitting, threshold tuning, feature selection or model
selection occurs in this phase.

## Methodology
- Load the saved Phase 5 best_model.joblib artifact for each task.
- Read only the corresponding Phase 4 test.csv file.
- Use the exact feature list and stockout threshold stored with each artifact.
- Calculate classification metrics (accuracy, precision, recall, F1, ROC-AUC,
  PR-AUC, specificity, balanced accuracy, Brier score and confusion matrix).
- Calculate regression metrics (MAE, RMSE, R², mean error and baseline MAE).
- Save row-level predictions, diagnostic plots, feature importance where
  supported by the fitted estimator, and a concise evaluation report.
- Compare each selected model with a simple test-set baseline for context.

## Expected outputs
- reports/audit/phase6_test_metrics.csv
- reports/audit/phase6_confusion_matrix_stockout.csv
- reports/audit/phase6_feature_importance_*.csv
- reports/audit/phase6_evaluation_report.json
- reports/figures/phase6_*.png
- reports/phase_summaries/phase6_summary.md
- reports/predictions/phase6_*_test_predictions.csv

## Validation and safeguards
- Test files are opened only in this phase.
- Saved models are loaded and used for inference only; no .fit() calls occur.
- Model feature schema is checked before prediction.
- Negative regression predictions are clipped to zero for operational quantities.
- This is an evaluation of simulated data, not a validated production system.
"""
from __future__ import annotations
import json, logging, sys, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, balanced_accuracy_score,
    brier_score_loss, mean_absolute_error, mean_squared_error, r2_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = PROJECT_ROOT / "data" / "model_data"
MODEL_ROOT = PROJECT_ROOT / "models" / "phase5"
AUDIT_DIR = PROJECT_ROOT / "reports" / "audit"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase_summaries"
PRED_DIR = PROJECT_ROOT / "reports" / "predictions"

EXPECTED_FEATURE_COUNT = 65
DISALLOWED_FEATURES = {
    "abc_class", "xyz_class", "abc_xyz_segment", "demand_cv_weekly",
    "inventory_policy", "recommended_strategy", "supplier_disruption_flag",
    "base_daily_demand_units",
}

TASK_TARGETS = {
    "stockout": "target_next_day_stockout",
    "unfulfilled_demand": "target_next_day_unfulfilled_qty",
    "next_day_demand": "target_next_day_demand_qty",
}

def setup():
    for p in (AUDIT_DIR, FIG_DIR, SUMMARY_DIR, PRED_DIR):
        p.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=FutureWarning)

def load_artifact(task):
    path = MODEL_ROOT / task / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Missing trained model: {path}. Run Phase 5 first.")
    artifact = joblib.load(path)
    required = {"pipeline", "features", "target", "selected_model"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError(f"Unexpected model artifact schema for {task}: {path}")
    features = artifact["features"]
    if not isinstance(features, list) or len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"{task}: expected exactly {EXPECTED_FEATURE_COUNT} saved features; "
            f"found {len(features) if isinstance(features, list) else 'invalid schema'}."
        )
    if len(set(features)) != len(features):
        raise ValueError(f"{task}: duplicate feature names in saved model schema.")
    forbidden = sorted(set(features) & DISALLOWED_FEATURES)
    if forbidden:
        raise ValueError(f"{task}: disallowed leakage-risk features in model: {forbidden}")
    if task == "stockout":
        threshold = artifact.get("threshold")
        if threshold is None or not np.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
            raise ValueError("Stockout artifact has a missing or invalid validation-selected threshold.")
    return artifact

def load_test(task, target):
    path = MODEL_DATA / task / "test.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing test dataset: {path}. Run Phase 4 first.")
    df = pd.read_csv(path, low_memory=False)
    if target not in df.columns:
        raise ValueError(f"{path.name} does not contain target column {target}.")
    if "date" not in df.columns or "target_date" not in df.columns:
        raise ValueError(f"{path.name} must contain date and target_date for the T to T+1 contract.")
    dates = pd.to_datetime(df["date"], errors="coerce")
    target_dates = pd.to_datetime(df["target_date"], errors="coerce")
    if dates.isna().any() or target_dates.isna().any():
        raise ValueError(f"{path.name} contains invalid date values.")
    if not (target_dates == dates + pd.Timedelta(days=1)).all():
        raise ValueError(f"{path.name} violates the next-calendar-day T+1 target contract.")
    if df.empty:
        raise ValueError(f"{path.name} is empty; cannot evaluate this task.")
    return df

def validate_features(df, features, task):
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"{task}: test dataset is missing model features: {missing}")
    forbidden = sorted(set(features) & DISALLOWED_FEATURES)
    if forbidden:
        raise ValueError(f"{task}: disallowed leakage-risk features: {forbidden}")
    X = df[features].copy()
    # Keep feature types consistent with training: entity IDs are categorical.
    entity_categories = {"warehouse_id", "sku_id", "supplier_id"}
    for c in X.columns:
        if c in entity_categories:
            X[c] = X[c].astype("string").fillna("__MISSING__").astype(object)
        elif pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X

def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()

def evaluate_stockout(df, artifact):
    task = "stockout"
    target = TASK_TARGETS[task]
    features = artifact["features"]
    X = validate_features(df, features, task)
    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna() & y.isin([0, 1])
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if y.nunique() < 2:
        raise ValueError("Test stockout target contains only one class; ROC-AUC is undefined.")
    pipe = artifact["pipeline"]
    if not hasattr(pipe, "predict_proba"):
        raise ValueError("Stockout pipeline does not expose predict_proba().")
    proba_all = pipe.predict_proba(X)
    if proba_all.ndim != 2 or proba_all.shape[1] != 2:
        raise ValueError("Stockout pipeline did not return two class probabilities.")
    classes = getattr(pipe, "classes_", None)
    if classes is not None and 1 not in list(classes):
        raise ValueError("Stockout model does not contain the positive class 1.")
    proba = proba_all[:, 1]
    if len(proba) != len(y) or not np.isfinite(proba).all():
        raise ValueError("Stockout model returned invalid or non-finite probabilities.")
    if ((proba < 0) | (proba > 1)).any():
        raise ValueError("Stockout probabilities fall outside [0, 1].")
    threshold = float(artifact["threshold"])
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {
        "task": task, "selected_model": artifact["selected_model"],
        "test_rows": int(len(y)), "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "brier_score": float(brier_score_loss(y, proba)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "positive_rate": float(y.mean()),
    }
    cm = pd.DataFrame([[tn, fp], [fn, tp]],
        index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"])
    cm.to_csv(AUDIT_DIR / "phase6_confusion_matrix_stockout.csv")
    pred_df = df.loc[valid, [c for c in ["date","target_date","sku_wh_key","warehouse_id","sku_id","supplier_id"] if c in df.columns]].copy()
    pred_df["actual"] = y.to_numpy()
    pred_df["predicted_probability"] = proba
    pred_df["predicted_class"] = pred
    pred_df.to_csv(PRED_DIR / "phase6_stockout_test_predictions.csv", index=False)

    plt.figure(figsize=(6, 5))
    plt.imshow([[tn, fp], [fn, tp]], interpolation="nearest")
    plt.title("Stockout Test Confusion Matrix")
    plt.xlabel("Predicted class"); plt.ylabel("Actual class")
    plt.xticks([0, 1], ["No stockout", "Stockout"])
    plt.yticks([0, 1], ["No stockout", "Stockout"])
    for (i, j), val in np.ndenumerate(np.array([[tn, fp], [fn, tp]])):
        plt.text(j, i, f"{val:,}", ha="center", va="center")
    save_plot(FIG_DIR / "phase6_stockout_confusion_matrix.png")

    plt.figure(figsize=(8, 5))
    plt.hist(proba[y.to_numpy() == 0], bins=30, alpha=0.65, label="Actual no stockout")
    plt.hist(proba[y.to_numpy() == 1], bins=30, alpha=0.65, label="Actual stockout")
    plt.title("Stockout Predicted Probability Distribution")
    plt.xlabel("Predicted probability"); plt.ylabel("Records"); plt.legend()
    save_plot(FIG_DIR / "phase6_stockout_probability_distribution.png")
    return metrics

def evaluate_regression(task, df, artifact):
    target = TASK_TARGETS[task]
    X = validate_features(df, artifact["features"], task)
    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna() & np.isfinite(y) & (y >= 0)
    X, y = X.loc[valid], y.loc[valid]
    if len(y) < 2:
        raise ValueError(f"{task}: fewer than two valid non-negative test targets.")
    pred_raw = np.asarray(artifact["pipeline"].predict(X), dtype=float)
    if len(pred_raw) != len(y) or not np.isfinite(pred_raw).all():
        raise ValueError(f"{task}: model returned invalid or non-finite predictions.")
    pred = np.maximum(0, pred_raw)
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    # Test-set mean baseline is contextual only, not a model-selection step.
    train_path = MODEL_DATA / task / "train.csv"
    train_target = pd.to_numeric(pd.read_csv(train_path, usecols=[target])[target], errors="coerce")
    train_target = train_target[np.isfinite(train_target) & (train_target >= 0)]
    if train_target.empty:
        raise ValueError(f"{task}: training target has no valid non-negative values for baseline.")
    baseline_value = float(train_target.mean())
    if not np.isfinite(baseline_value):
        raise ValueError(f"{task}: training-mean baseline is non-finite.")
    baseline_pred = np.full(len(y), baseline_value)
    baseline_mae = mean_absolute_error(y, baseline_pred)
    metrics = {
        "task": task, "selected_model": artifact["selected_model"],
        "test_rows": int(len(y)), "mae": float(mae), "rmse": float(rmse),
        "r2": float(r2_score(y, pred)), "mean_error_pred_minus_actual": float(np.mean(pred-y)),
        "baseline_train_mean": baseline_value, "baseline_mae": float(baseline_mae),
        "mae_improvement_vs_baseline_pct": float((baseline_mae-mae)/baseline_mae*100) if baseline_mae else None,
    }
    ids = [c for c in ["date","target_date","sku_wh_key","warehouse_id","sku_id","supplier_id"] if c in df.columns]
    pred_df = df.loc[valid, ids].copy()
    pred_df["actual"] = y.to_numpy()
    pred_df["predicted"] = pred
    pred_df["residual_pred_minus_actual"] = pred-y.to_numpy()
    pred_df.to_csv(PRED_DIR / f"phase6_{task}_test_predictions.csv", index=False)

    # Scatter sampled deterministically for compact and readable figures.
    plot_df = pd.DataFrame({"actual": y.to_numpy(), "predicted": pred})
    if len(plot_df) > 12000:
        plot_df = plot_df.sample(12000, random_state=42)
    plt.figure(figsize=(7, 6))
    plt.scatter(plot_df.actual, plot_df.predicted, alpha=0.25, s=10)
    low = float(min(plot_df.actual.min(), plot_df.predicted.min()))
    high = float(max(plot_df.actual.max(), plot_df.predicted.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.title(f"{task.replace('_',' ').title()}: Actual vs Predicted")
    plt.xlabel("Actual"); plt.ylabel("Predicted")
    save_plot(FIG_DIR / f"phase6_{task}_actual_vs_predicted.png")

    residuals = pred-y.to_numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=45)
    plt.axvline(0, linestyle="--")
    plt.title(f"{task.replace('_',' ').title()}: Residual Distribution")
    plt.xlabel("Prediction error (predicted - actual)"); plt.ylabel("Records")
    save_plot(FIG_DIR / f"phase6_{task}_residual_distribution.png")
    return metrics

def export_feature_importance(task, artifact):
    pipe = artifact["pipeline"]
    estimator = pipe.named_steps.get("model")
    preprocessor = pipe.named_steps.get("preprocess")
    if estimator is None or preprocessor is None or not hasattr(estimator, "feature_importances_"):
        return None
    try:
        names = preprocessor.get_feature_names_out()
        values = estimator.feature_importances_
        if len(names) != len(values):
            return None
        fi = pd.DataFrame({"feature": names, "importance": values}).sort_values(
            "importance", ascending=False)
        path = AUDIT_DIR / f"phase6_feature_importance_{task}.csv"
        fi.to_csv(path, index=False)
        top = fi.head(15).iloc[::-1]
        plt.figure(figsize=(9, 6))
        plt.barh(top.feature.astype(str), top.importance)
        plt.title(f"Top Feature Importances — {task.replace('_',' ').title()}")
        plt.xlabel("Impurity-based importance")
        save_plot(FIG_DIR / f"phase6_feature_importance_{task}.png")
        return path.name
    except Exception as exc:
        logging.warning("Feature importance unavailable for %s: %s", task, exc)
        return None

def main():
    setup()
    print("="*76 + "\nPharmaSmart AI | Phase 6 — Independent Model Evaluation\n" + "="*76)
    results = []
    importance_files = []
    for task in TASK_TARGETS:
        logging.info("Loading frozen model for %s", task)
        artifact = load_artifact(task)
        if artifact["target"] != TASK_TARGETS[task]:
            raise ValueError(f"{task}: saved model target does not match Phase 6 target contract.")
        if not hasattr(artifact["pipeline"], "predict"):
            raise ValueError(f"{task}: saved artifact is not a prediction pipeline.")
        df = load_test(task, TASK_TARGETS[task])
        if task == "stockout":
            metrics = evaluate_stockout(df, artifact)
        else:
            metrics = evaluate_regression(task, df, artifact)
        importance = export_feature_importance(task, artifact)
        if importance:
            importance_files.append(importance)
        results.append(metrics)
        logging.info("%s test evaluation complete: %s", task, metrics)
        del df, artifact
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(AUDIT_DIR / "phase6_test_metrics.csv", index=False)
    report = {
        "project": "PharmaSmart AI", "phase": 6,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "evaluation_protocol": "Frozen Phase 5 pipelines evaluated once on Phase 4 chronological test sets; no fitting, feature selection, model selection, or threshold tuning.",
        "expected_predictors_per_task": EXPECTED_FEATURE_COUNT,
        "prediction_contract": "end_of_day_T_to_next_calendar_day_T_plus_1",
        "test_data_accessed_only_in_phase_6": True,
        "results": results, "feature_importance_files": importance_files,
        "limitations": [
            "Source data is simulated and does not establish real-world operational performance.",
            "Impurity-based feature importance can be biased and is not causal.",
            "The test-set mean baseline is computed from training targets only."
        ]
    }
    (AUDIT_DIR / "phase6_evaluation_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    lines = []
    for m in results:
        if m["task"] == "stockout":
            lines.append(
                f"- **Stockout ({m['selected_model']})**: PR-AUC {m['pr_auc']:.4f}, "
                f"ROC-AUC {m['roc_auc']:.4f}, precision {m['precision']:.4f}, "
                f"recall {m['recall']:.4f}, F1 {m['f1']:.4f}; threshold {m['threshold']:.4f}.")
        else:
            lines.append(
                f"- **{m['task']} ({m['selected_model']})**: MAE {m['mae']:.4f}, "
                f"RMSE {m['rmse']:.4f}, R² {m['r2']:.4f}; baseline MAE {m['baseline_mae']:.4f}.")
    summary = f"""# PharmaSmart AI — Phase 6 Summary

## Independent test evaluation
The frozen Phase 5 model pipelines were evaluated on the untouched chronological
test datasets. No models were refitted, and no thresholds or hyperparameters
were tuned on test data.

## Results
{chr(10).join(lines)}

## Outputs
- `reports/audit/phase6_test_metrics.csv`
- `reports/audit/phase6_evaluation_report.json`
- `reports/audit/phase6_confusion_matrix_stockout.csv`
- `reports/audit/phase6_feature_importance_*.csv`
- `reports/figures/phase6_*.png`
- `reports/predictions/phase6_*_test_predictions.csv`

## Interpretation
Compare each regression model's MAE with the training-mean baseline. A model
that does not improve on its baseline requires reconsideration. For stockout,
interpret precision and recall together with PR-AUC and the confusion matrix;
accuracy alone is insufficient for an imbalanced target.

Feature importance is descriptive, not causal. These results concern the
provided simulated dataset and are not proof of production readiness.

## Next phase
Phase 7 packages the selected models into a user-facing application, subject
to the limitations and findings documented by this evaluation.
"""
    (SUMMARY_DIR / "phase6_summary.md").write_text(summary, encoding="utf-8")
    print("\nTEST SET RESULTS")
    for m in results:
        if m["task"] == "stockout":
            print(f"stockout: PR-AUC={m['pr_auc']:.5f} | ROC-AUC={m['roc_auc']:.5f} | "
                  f"precision={m['precision']:.5f} | recall={m['recall']:.5f} | F1={m['f1']:.5f}")
        else:
            print(f"{m['task']}: MAE={m['mae']:.5f} | RMSE={m['rmse']:.5f} | "
                  f"R2={m['r2']:.5f} | baseline_MAE={m['baseline_mae']:.5f}")
    print("\nPHASE 6 COMPLETED")
    print(f"Metrics: {AUDIT_DIR/'phase6_test_metrics.csv'}")
    print(f"Figures: {FIG_DIR}")
    print(f"Predictions: {PRED_DIR}")
    print(f"Summary: {SUMMARY_DIR/'phase6_summary.md'}")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 6 failed: %s", exc)
        print(f"\nPHASE 6 FAILED: {exc}")
        sys.exit(1)
