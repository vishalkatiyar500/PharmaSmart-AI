#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# PharmaSmart AI — Phase 8: Final Technical Audit

## Objective
Run a read-only audit across Phases 1–7. The script checks data contracts,
chronological train/validation/test boundaries, target prevalence, model
artifact schemas, feature-name leakage indicators, duplicate/overlap risks,
Phase 6 test metrics, and Streamlit deployment references.

## Important limitations
This is a structural and statistical audit, not a formal proof that every
feature is causally available at prediction time. Review flagged features
against the source data dictionary and business process. Simulated data cannot
establish real-world pharmaceutical operational performance.

## Safety
- Does not fit, retrain, or modify models.
- Does not overwrite Phase 1–7 outputs.
- Writes only Phase 8 audit outputs under reports/audit and reports/phase_summaries.
- Reads train, validation and test files for audit purposes only.
"""
from __future__ import annotations
import json, logging, re, sys, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model_data"
MODELS = ROOT / "models" / "phase5"
AUDIT = ROOT / "reports" / "audit"
SUMMARIES = ROOT / "reports" / "phase_summaries"
APP = ROOT / "app" / "app.py"

TASKS = {
    "stockout": "target_next_day_stockout",
    "unfulfilled_demand": "target_next_day_unfulfilled_qty",
    "next_day_demand": "target_next_day_demand_qty",
}
SPLITS = ("train", "validation", "test")
EXPECTED_FEATURE_COUNT = 65
# These are suspicious name patterns, not automatic proof of leakage.
SUSPICIOUS_FEATURE_PATTERNS = (
    r"(^|_)target($|_)", r"(^|_)label($|_)", r"actual.*next",
    r"future", r"next_day_(stockout|unfulfilled|demand)",
    r"realized", r"outcome", r"post_event", r"after_event",
    r"^issued_qty$", r"^unfulfilled_qty$", r"^closing_stock$",
    r"^stockout_flag$",
)
IDENTIFIER_COLUMNS = {"record_id", "sku_wh_key"}

def setup():
    AUDIT.mkdir(parents=True, exist_ok=True)
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=FutureWarning)

def add_check(rows, area, check, status, detail, severity="INFO"):
    rows.append({"area": area, "check": check, "status": status,
                 "severity": severity, "detail": str(detail)})

def read_csv(path):
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False)

def date_range(df):
    if "date" not in df.columns:
        return None, None
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dates.empty:
        return None, None
    return str(dates.min().date()), str(dates.max().date())

def audit_splits(task, target, checks, task_results):
    folder = DATA / task
    frames = {}
    for split in SPLITS:
        path = folder / f"{split}.csv"
        if not path.exists():
            add_check(checks, task, f"{split} dataset exists", "FAIL",
                      f"Missing {path}", "CRITICAL")
            continue
        df = read_csv(path)
        frames[split] = df
        if target not in df.columns:
            add_check(checks, task, f"{split} target exists", "FAIL",
                      f"Missing target column {target}", "CRITICAL")
        else:
            add_check(checks, task, f"{split} target exists", "PASS",
                      f"{target} present; rows={len(df):,}")
        start, end = date_range(df)
        add_check(checks, task, f"{split} date coverage", "INFO",
                  f"{start} to {end}; rows={len(df):,}")
        if "date" in df.columns:
            parsed = pd.to_datetime(df["date"], errors="coerce")
            add_check(checks, task, f"{split} invalid dates", 
                      "PASS" if parsed.notna().all() else "WARN",
                      f"{int(parsed.isna().sum())} invalid dates",
                      "MEDIUM" if parsed.isna().any() else "INFO")
        dup_subset = [c for c in ["date", "sku_wh_key"] if c in df.columns]
        if len(dup_subset) == 2:
            dup = int(df.duplicated(dup_subset).sum())
            add_check(checks, task, f"{split} duplicate date/entity rows",
                      "PASS" if dup == 0 else "WARN", f"{dup:,} duplicates",
                      "HIGH" if dup else "INFO")
        if target in df.columns:
            y = pd.to_numeric(df[target], errors="coerce")
            prevalence = float(y.mean()) if y.notna().any() else None
            task_results.setdefault(task, {})[f"{split}_rows"] = int(len(df))
            task_results[task][f"{split}_target_mean"] = prevalence
            if task == "stockout":
                positives = int((y == 1).sum())
                task_results[task][f"{split}_positive_count"] = positives
                add_check(checks, task, f"{split} stockout positives",
                          "INFO", f"{positives:,} / {int(y.notna().sum()):,}; rate={prevalence:.4%}")
    # Check chronological separation using observed feature dates.
    if all(s in frames and "date" in frames[s].columns for s in SPLITS):
        bounds = {}
        for split, df in frames.items():
            d = pd.to_datetime(df["date"], errors="coerce").dropna()
            if not d.empty:
                bounds[split] = (d.min(), d.max())
        ordered = all(s in bounds for s in SPLITS)
        if ordered:
            ok = (bounds["train"][1] < bounds["validation"][0] and
                  bounds["validation"][1] < bounds["test"][0])
            detail = "; ".join(f"{s}={a.date()}..{b.date()}" for s,(a,b) in bounds.items())
            add_check(checks, task, "chronological split ordering",
                      "PASS" if ok else "FAIL", detail,
                      "INFO" if ok else "CRITICAL")
    # Target prevalence shift diagnostic.
    if task == "stockout" and all(s in task_results.get(task, {}) for s in SPLITS):
        rates = [task_results[task].get(f"{s}_target_mean") for s in SPLITS]
        if all(v is not None for v in rates):
            spread = max(rates) - min(rates)
            add_check(checks, task, "stockout prevalence stability",
                      "PASS" if spread <= 0.05 else "WARN",
                      f"train/validation/test rates={rates}; absolute spread={spread:.4f}",
                      "HIGH" if spread > 0.05 else "INFO")
    return frames


def extract_threshold(obj):
    """Find a saved classification threshold without assuming one artifact layout."""
    if isinstance(obj, dict):
        for key in ("threshold", "decision_threshold", "classification_threshold"):
            value = obj.get(key)
            if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                return float(value)
        for value in obj.values():
            if isinstance(value, dict):
                found = extract_threshold(value)
                if found is not None:
                    return found
    return None

def load_model(task, checks):
    path = MODELS / task / "best_model.joblib"
    if not path.exists():
        add_check(checks, task, "saved model artifact", "FAIL", f"Missing {path}", "CRITICAL")
        return None
    try:
        obj = joblib.load(path)
        required = {"pipeline", "features", "target", "selected_model"}
        missing = required - set(obj)
        if missing:
            add_check(checks, task, "model artifact schema", "FAIL",
                      f"Missing keys: {sorted(missing)}", "CRITICAL")
            return None
        add_check(checks, task, "model artifact schema", "PASS",
                  f"model={obj['selected_model']}; features={len(obj['features'])}")
        feature_count = len(obj["features"])
        add_check(checks, task, "65-feature Phase 4 contract",
                  "PASS" if feature_count == EXPECTED_FEATURE_COUNT else "FAIL",
                  f"Expected {EXPECTED_FEATURE_COUNT}; found {feature_count}",
                  "CRITICAL" if feature_count != EXPECTED_FEATURE_COUNT else "INFO")
        if len(set(obj["features"])) != feature_count:
            add_check(checks, task, "unique model feature names", "FAIL",
                      "Duplicate feature names found in model artifact", "CRITICAL")
        else:
            add_check(checks, task, "unique model feature names", "PASS",
                      f"{feature_count} unique feature names")
        if obj["target"] != TASKS[task]:
            add_check(checks, task, "model target contract", "FAIL",
                      f"artifact target={obj['target']}; expected={TASKS[task]}", "CRITICAL")
        else:
            add_check(checks, task, "model target contract", "PASS", obj["target"])
        suspicious = []
        for feature in obj["features"]:
            name = str(feature).lower()
            if any(re.search(pattern, name) for pattern in SUSPICIOUS_FEATURE_PATTERNS):
                suspicious.append(str(feature))
        add_check(checks, task, "suspicious predictor names",
                  "WARN" if suspicious else "PASS",
                  f"Review manually: {suspicious}" if suspicious else "No suspicious names detected",
                  "HIGH" if suspicious else "INFO")
        return obj
    except Exception as exc:
        add_check(checks, task, "model artifact load", "FAIL", repr(exc), "CRITICAL")
        return None

def audit_feature_consistency(task, frames, artifact, checks):
    if artifact is None:
        return
    features = list(artifact["features"])
    for split, df in frames.items():
        missing = [c for c in features if c not in df.columns]
        add_check(checks, task, f"{split} feature schema",
                  "PASS" if not missing else "FAIL",
                  "All model features present" if not missing else f"Missing: {missing}",
                  "CRITICAL" if missing else "INFO")
    if "train" in frames and "test" in frames:
        train, test = frames["train"], frames["test"]
        key = [c for c in ["date", "sku_wh_key"] if c in train.columns and c in test.columns]
        if len(key) == 2:
            a = pd.MultiIndex.from_frame(train[key].drop_duplicates())
            b = pd.MultiIndex.from_frame(test[key].drop_duplicates())
            overlap = len(a.intersection(b))
            add_check(checks, task, "train/test date-entity overlap",
                      "PASS" if overlap == 0 else "FAIL",
                      f"{overlap:,} shared (date, sku_wh_key) keys",
                      "CRITICAL" if overlap else "INFO")

def audit_metrics(checks, artifacts):
    path = AUDIT / "phase6_test_metrics.csv"
    metrics = read_csv(path)
    if metrics is None:
        add_check(checks, "Phase 6", "test metrics file", "FAIL", f"Missing {path}", "CRITICAL")
        return []
    add_check(checks, "Phase 6", "test metrics file", "PASS", f"{len(metrics)} task rows")

    expected_tasks = set(TASKS)
    observed_tasks = set(metrics.get("task", pd.Series(dtype=str)).dropna().astype(str))
    add_check(checks, "Phase 6", "three expected evaluation tasks",
              "PASS" if observed_tasks == expected_tasks else "FAIL",
              f"Expected {sorted(expected_tasks)}; found {sorted(observed_tasks)}",
              "CRITICAL" if observed_tasks != expected_tasks else "INFO")

    results = metrics.replace({np.nan: None}).to_dict(orient="records")
    for _, row in metrics.iterrows():
        task = str(row.get("task", "unknown"))
        test_rows = pd.to_numeric(pd.Series([row.get("test_rows")]), errors="coerce").iloc[0]
        add_check(checks, task, "independent test row count",
                  "PASS" if pd.notna(test_rows) and int(test_rows) > 0 else "FAIL",
                  f"test_rows={test_rows}",
                  "CRITICAL" if pd.isna(test_rows) or test_rows <= 0 else "INFO")

        if task == "stockout":
            pr, rec, prec = row.get("pr_auc", np.nan), row.get("recall", np.nan), row.get("precision", np.nan)
            valid = all(pd.notna(v) and 0 <= float(v) <= 1 for v in (pr, rec, prec))
            add_check(checks, task, "classification metric completeness and range",
                      "PASS" if valid else "FAIL",
                      f"PR-AUC={pr}; precision={prec}; recall={rec}",
                      "CRITICAL" if not valid else "INFO")
            threshold = pd.to_numeric(pd.Series([row.get("threshold")]), errors="coerce").iloc[0]
            if pd.notna(threshold):
                valid_threshold = 0 < float(threshold) < 1
                add_check(checks, task, "stockout threshold in valid range",
                          "PASS" if valid_threshold else "FAIL",
                          f"Phase 6 threshold={threshold:.6f}",
                          "CRITICAL" if not valid_threshold else "INFO")
                saved_threshold = extract_threshold(artifacts.get("stockout"))
                if saved_threshold is not None:
                    aligned = abs(float(threshold) - saved_threshold) <= 1e-6
                    add_check(checks, task, "Phase 5 / Phase 6 threshold alignment",
                              "PASS" if aligned else "FAIL",
                              f"Phase 5 artifact={saved_threshold:.6f}; Phase 6 metrics={threshold:.6f}",
                              "CRITICAL" if not aligned else "INFO")
                else:
                    add_check(checks, task, "saved threshold metadata",
                              "WARN", "No threshold field found in the stockout model artifact; compare with Phase 5 metadata manually.",
                              "MEDIUM")
        elif task in ("unfulfilled_demand", "next_day_demand"):
            mae, baseline = row.get("mae", np.nan), row.get("baseline_mae", np.nan)
            valid = (pd.notna(mae) and pd.notna(baseline) and
                     np.isfinite(float(mae)) and np.isfinite(float(baseline)) and
                     float(mae) >= 0 and float(baseline) >= 0)
            better = valid and float(mae) < float(baseline)
            add_check(checks, task, "regression metrics and baseline comparison",
                      "PASS" if better else ("WARN" if valid else "FAIL"),
                      f"MAE={mae}; baseline MAE={baseline}; R²={row.get('r2')}",
                      "INFO" if better else ("MEDIUM" if valid else "CRITICAL"))
    return results

def audit_app(checks):
    if not APP.exists():
        add_check(checks, "Deployment", "Streamlit app exists", "FAIL", f"Missing {APP}", "HIGH")
        return
    text = APP.read_text(encoding="utf-8", errors="replace")
    checks_found = {
        "loads saved model artifacts": "best_model.joblib" in text,
        "references Phase 4 model data": "model_data" in text,
        "references Phase 6 metrics": "phase6_test_metrics.csv" in text,
        "uses Streamlit": "streamlit" in text.lower(),
    }
    for label, ok in checks_found.items():
        add_check(checks, "Deployment", label, "PASS" if ok else "WARN",
                  "Reference found" if ok else "Reference not found",
                  "INFO" if ok else "MEDIUM")
    if re.search(r"\.fit\s*\(", text):
        add_check(checks, "Deployment", "no model fitting in app source", "WARN",
                  "A .fit() call was found; verify that the app does not retrain models.",
                  "HIGH")
    else:
        add_check(checks, "Deployment", "no model fitting in app source", "PASS",
                  "No .fit() call found.")

def main():
    setup()
    print("="*78 + "\nPharmaSmart AI | Phase 8 — Final Technical Audit\n" + "="*78)
    checks, task_results = [], {}
    artifacts = {}
    for task, target in TASKS.items():
        logging.info("Auditing datasets and model contract: %s", task)
        frames = audit_splits(task, target, checks, task_results)
        artifacts[task] = load_model(task, checks)
        audit_feature_consistency(task, frames, artifacts[task], checks)
    metrics = audit_metrics(checks, artifacts)
    audit_app(checks)

    # Check Phase 3 outputs and source dictionary availability.
    for rel, label in [
        ("reports/audit/phase3_overall_kpis.csv", "Phase 3 KPI export"),
        ("reports/audit/phase3_monthly_demand_inventory.csv", "Phase 3 monthly export"),
        ("reports/audit/phase4_feature_manifest.csv", "Phase 4 feature manifest"),
        ("reports/phase_summaries/phase5_summary.md", "Phase 5 summary"),
        ("reports/phase_summaries/phase6_summary.md", "Phase 6 summary"),
    ]:
        p = ROOT / rel
        add_check(checks, "Project artifacts", label,
                  "PASS" if p.exists() else "WARN",
                  str(p) if p.exists() else f"Not found: {p}",
                  "INFO" if p.exists() else "MEDIUM")

    check_df = pd.DataFrame(checks)
    check_path = AUDIT / "phase8_final_audit.csv"
    check_df.to_csv(check_path, index=False)
    critical = int((check_df["severity"] == "CRITICAL").sum())
    high = int((check_df["severity"] == "HIGH").sum())
    warnings_count = int((check_df["status"] == "WARN").sum())
    failures = int((check_df["status"] == "FAIL").sum())
    passed = int((check_df["status"] == "PASS").sum())

    report = {
        "project": "PharmaSmart AI", "phase": 8,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {"checks": len(check_df), "passed": passed,
                    "warnings": warnings_count, "failed": failures,
                    "critical_findings": critical, "high_severity_findings": high},
        "task_dataset_summary": task_results,
        "phase6_test_metrics": metrics,
        "interpretation": [
            "Passing structural checks do not prove absence of indirect temporal leakage.",
            "Every feature must be verified against the actual prediction-time business process.",
            "The supplied dataset appears to be simulated; model scores should not be represented as real-world validated performance.",
            "Supplier disruption is not a trained prediction task in the current three-model pipeline; the supplier page is descriptive."
        ]
    }
    report_path = AUDIT / "phase8_final_audit.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    summary = f"""# PharmaSmart AI — Phase 8 Final Audit

## Audit execution
- Generated (UTC): {report['generated_at_utc']}
- Checks executed: {len(check_df)}
- Passed: {passed}
- Warnings: {warnings_count}
- Failed: {failures}
- Critical findings: {critical}
- High-severity findings: {high}

## Model test results
"""
    for row in metrics:
        if row.get("task") == "stockout":
            summary += (f"- Stockout ({row.get('selected_model')}): PR-AUC "
                        f"{row.get('pr_auc')}, ROC-AUC {row.get('roc_auc')}, "
                        f"precision {row.get('precision')}, recall {row.get('recall')}.\n")
        else:
            summary += (f"- {row.get('task')} ({row.get('selected_model')}): MAE "
                        f"{row.get('mae')}, baseline MAE {row.get('baseline_mae')}, "
                        f"R² {row.get('r2')}.\n")
    summary += """
## Required interpretation and limitations
1. A clean structural audit is not a mathematical guarantee of zero leakage.
   Review every model feature against the prediction-time data availability
   and source data dictionary.
2. Strong test metrics, especially a very high ROC-AUC on a rare stockout
   target, require independent validation on genuinely new operational data.
3. The dataset is treated as simulated/synthetic for portfolio demonstration.
   Do not claim that these models have been validated in a real pharma supply
   chain or that they are clinically or operationally approved.
4. The current trained model set covers stockout classification, unfulfilled
   demand regression and next-day demand regression. Supplier disruption is
   represented only by descriptive supplier analytics, not a trained model.
5. The Streamlit interface uses historical feature snapshots and is not
   connected to a live ERP, warehouse management system or supplier feed.
6. Predictions are decision-support estimates, not automatic purchase orders
   or replenishment instructions.

## Portfolio positioning
Describe PharmaSmart AI as an end-to-end pharmaceutical inventory analytics
and machine-learning prototype. Emphasize the data-quality workflow,
chronological validation, three ML prediction tasks, test-set evaluation,
and interactive Streamlit dashboard. Disclose that the data is simulated and
that production deployment would require real historical data, operational
integration, monitoring, governance and user acceptance testing.

## Output files
- `reports/audit/phase8_final_audit.csv`
- `reports/audit/phase8_final_audit.json`
- `reports/phase_summaries/phase8_final_summary.md`
"""
    summary_path = SUMMARIES / "phase8_final_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print("\nAUDIT SUMMARY")
    print(f"Checks: {len(check_df)} | Passed: {passed} | Warnings: {warnings_count} | Failed: {failures}")
    print(f"Critical: {critical} | High severity: {high}")
    print("\nPHASE 8 AUDIT COMPLETED")
    print(f"Checks: {check_path}")
    print(f"JSON report: {report_path}")
    print(f"Summary: {summary_path}")
    if critical or failures:
        print("\nAUDIT STATUS: REVIEW REQUIRED — resolve critical failures before claiming full readiness.")
    elif high or warnings_count:
        print("\nAUDIT STATUS: CONDITIONAL — review warnings and high-severity findings.")
    else:
        print("\nAUDIT STATUS: STRUCTURAL CHECKS PASSED — manual feature-availability review remains required.")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 8 audit failed: %s", exc)
        print(f"\nPHASE 8 FAILED: {exc}")
        sys.exit(1)
