#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PharmaSmart AI — Phase 7 Streamlit Application
Run from the project root:
    streamlit run app/app.py

This is a portfolio/demo application using the frozen Phase 5 pipelines and
Phase 4 historical feature rows. It is not connected to a live ERP or pharmacy.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models" / "phase5"
MODEL_DATA = ROOT / "data" / "model_data"
AUDIT = ROOT / "reports" / "audit"
PREDICTIONS = ROOT / "reports" / "predictions"

TASKS = {
    "stockout": {
        "label": "Stockout Risk",
        "target": "target_next_day_stockout",
        "model": "RandomForest",
    },
    "unfulfilled_demand": {
        "label": "Unfulfilled Demand",
        "target": "target_next_day_unfulfilled_qty",
        "model": "RandomForest",
        "unit": "units",
    },
    "next_day_demand": {
        "label": "Next-day Demand",
        "target": "target_next_day_demand_qty",
        "model": "ExtraTrees",
        "unit": "units",
    },
}

st.set_page_config(
    page_title="PharmaSmart AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def existing_path(*parts: str) -> Path | None:
    path = ROOT.joinpath(*parts)
    return path if path.exists() else None


@st.cache_resource(show_spinner="Loading frozen ML models...")
def load_model(task: str):
    path = MODEL_ROOT / task / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}")
    artifact = joblib.load(path)
    required = {"pipeline", "features", "target", "selected_model"}
    if not required.issubset(artifact):
        raise ValueError(f"Unexpected Phase 5 artifact structure: {path}")
    if artifact["target"] != TASKS[task]["target"]:
        raise ValueError(f"Target mismatch in model artifact for {task}.")
    if len(artifact["features"]) != 65:
        raise ValueError(
            f"{task} model has {len(artifact['features'])} features; expected 65."
        )
    return artifact


@st.cache_data(show_spinner=False)
def load_csv(path_string: str) -> pd.DataFrame:
    return pd.read_csv(path_string, low_memory=False)


@st.cache_data(show_spinner=False)
def load_json(path_string: str):
    with open(path_string, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_task_data(task: str, split: str = "test") -> pd.DataFrame:
    path = MODEL_DATA / task / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {split} data for {task}: {path}")
    return load_csv(str(path))


def load_phase6_predictions(task: str) -> pd.DataFrame | None:
    path = PREDICTIONS / f"phase6_{task}_test_predictions.csv"
    if not path.exists():
        return None
    return load_csv(str(path))


def metric_card(label: str, value: str, help_text: str | None = None):
    st.metric(label, value, help=help_text)


def safe_float(value, default=np.nan):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def get_prediction_row(task: str, artifact: dict, df: pd.DataFrame, row_index: int):
    features = artifact["features"]
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing model features: {missing}")
    X = df.iloc[[row_index]][features].copy()
    for col in ("warehouse_id", "sku_id", "supplier_id"):
        if col in X.columns:
            X[col] = X[col].astype("string").fillna("__MISSING__").astype(object)
    return X


def format_date(value):
    try:
        return pd.to_datetime(value).strftime("%d %b %Y")
    except Exception:
        return str(value)


def show_data_warning():
    st.info(
        "Demonstration mode: predictions use historical Phase 4 feature records "
        "and frozen Phase 5 models. This application is not connected to a live "
        "ERP, warehouse system, or pharmacy database."
    )


def page_overview():
    st.title("PharmaSmart AI")
    st.subheader("Pharmaceutical Inventory Intelligence Dashboard")
    show_data_warning()

    metrics_path = AUDIT / "phase6_test_metrics.csv"
    report_path = AUDIT / "phase6_evaluation_report.json"
    if not metrics_path.exists() or not report_path.exists():
        st.error("Phase 6 evaluation outputs are missing. Run Phase 6 first.")
        return

    metrics = load_csv(str(metrics_path))
    report = load_json(str(report_path))
    if "results" not in report:
        st.error("Phase 6 report does not contain the expected results section.")
        return

    stock = next((x for x in report["results"] if x["task"] == "stockout"), {})
    unfulfilled = next(
        (x for x in report["results"] if x["task"] == "unfulfilled_demand"), {}
    )
    demand = next(
        (x for x in report["results"] if x["task"] == "next_day_demand"), {}
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Test records / model", "33,000")
    with c2:
        metric_card("Stockout PR-AUC", f"{safe_float(stock.get('pr_auc')):.3f}")
    with c3:
        metric_card("Unfulfilled demand MAE", f"{safe_float(unfulfilled.get('mae')):.2f}")
    with c4:
        metric_card("Demand forecast MAE", f"{safe_float(demand.get('mae')):.1f}")

    st.markdown("### Model portfolio")
    summary = pd.DataFrame(
        [
            {
                "Prediction task": "Next-day stockout",
                "Selected model": stock.get("selected_model", "—"),
                "Primary test metric": f"PR-AUC {safe_float(stock.get('pr_auc')):.4f}",
                "Additional metric": f"Recall {safe_float(stock.get('recall')):.2%}",
            },
            {
                "Prediction task": "Unfulfilled demand",
                "Selected model": unfulfilled.get("selected_model", "—"),
                "Primary test metric": f"MAE {safe_float(unfulfilled.get('mae')):.3f}",
                "Additional metric": f"R² {safe_float(unfulfilled.get('r2')):.3f}",
            },
            {
                "Prediction task": "Next-day demand",
                "Selected model": demand.get("selected_model", "—"),
                "Primary test metric": f"MAE {safe_float(demand.get('mae')):.2f}",
                "Additional metric": f"R² {safe_float(demand.get('r2')):.3f}",
            },
        ]
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.markdown("### Test performance")
    chart_data = pd.DataFrame(
        {
            "Model": ["1. Stockout (PR-AUC)", "2. Unfulfilled demand (R²)", "3. Next-day demand (R²)"],
            "Score": [
                safe_float(stock.get("pr_auc")),
                safe_float(unfulfilled.get("r2")),
                safe_float(demand.get("r2")),
            ],
        }
    )
    st.bar_chart(chart_data.set_index("Model")["Score"], y_label="Score")
    st.caption(
        "The chart intentionally displays each task's principal bounded score "
        "(PR-AUC for classification; R² for regression). These metrics are not "
        "directly comparable across tasks."
    )

    st.markdown("### Prediction contract")
    st.code("End-of-day information on date T  →  same SKU-warehouse outcome on T+1")
    st.caption(
        "The source dataset is simulated. Test performance is not evidence of "
        "validated real-world pharmaceutical operations."
    )


def prediction_page(task: str):
    cfg = TASKS[task]
    st.title(cfg["label"])
    show_data_warning()
    try:
        artifact = load_model(task)
        df = load_task_data(task, "test")
    except Exception as exc:
        st.error(str(exc))
        return

    if df.empty:
        st.warning("The historical test dataset is empty.")
        return

    st.markdown(
        "Choose a historical SKU-warehouse feature record to run the frozen model. "
        "The target column is not passed to the model."
    )
    id_columns = [c for c in ["date", "target_date", "sku_id", "warehouse_id"] if c in df.columns]
    display = df[id_columns].copy() if id_columns else pd.DataFrame(index=df.index)
    display.insert(0, "record_index", np.arange(len(df)))
    if "date" in display.columns:
        display["date"] = display["date"].map(format_date)
    if "target_date" in display.columns:
        display["target_date"] = display["target_date"].map(format_date)

    max_rows = len(df)
    selected = st.number_input(
        "Historical record index",
        min_value=0,
        max_value=max_rows - 1,
        value=0,
        step=1,
        help="Select a row from the chronological test feature dataset.",
    )
    st.dataframe(display.iloc[[int(selected)]], use_container_width=True, hide_index=True)

    if st.button("Generate prediction", type="primary", key=f"predict_{task}"):
        try:
            X = get_prediction_row(task, artifact, df, int(selected))
            if task == "stockout":
                probability = float(artifact["pipeline"].predict_proba(X)[0, 1])
                threshold = safe_float(artifact.get("threshold"), 0.5)
                predicted = int(probability >= threshold)
                st.markdown("### Prediction result")
                a, b, c = st.columns(3)
                with a:
                    st.metric("Stockout probability", f"{probability:.2%}")
                with b:
                    st.metric("Decision threshold", f"{threshold:.2%}")
                with c:
                    st.metric("Predicted class", "Stockout risk" if predicted else "No stockout")
                if predicted:
                    st.warning("The model flags this record as a next-day stockout risk.")
                else:
                    st.success("The model does not flag this record as a next-day stockout risk.")
            else:
                prediction = float(artifact["pipeline"].predict(X)[0])
                prediction = max(0.0, prediction)
                st.markdown("### Prediction result")
                result_label = (
                    "Predicted next-day demand"
                    if task == "next_day_demand"
                    else "Predicted next-day unfulfilled demand"
                )
                st.metric(
                    result_label,
                    f"{prediction:,.2f} {cfg.get('unit', '')}",
                )
            if "date" in df.columns:
                st.caption(
                    f"Feature date: {format_date(df.iloc[int(selected)]['date'])}. "
                    "Prediction target is the next calendar day."
                )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def page_sku_warehouse():
    st.title("SKU & Warehouse Analytics")
    show_data_warning()
    task = st.selectbox(
        "Choose data view",
        ["next_day_demand", "unfulfilled_demand", "stockout"],
        format_func=lambda x: TASKS[x]["label"],
    )
    try:
        df = load_task_data(task, "test")
    except Exception as exc:
        st.error(str(exc))
        return

    required = ["sku_id", "warehouse_id"]
    if not all(c in df.columns for c in required):
        st.error("SKU or warehouse identifiers are missing from the dataset.")
        return

    sku_options = ["All"] + sorted(df["sku_id"].dropna().astype(str).unique().tolist())
    wh_options = ["All"] + sorted(df["warehouse_id"].dropna().astype(str).unique().tolist())
    c1, c2 = st.columns(2)
    sku = c1.selectbox("SKU", sku_options)
    warehouse = c2.selectbox("Warehouse", wh_options)

    filtered = df.copy()
    if sku != "All":
        filtered = filtered[filtered["sku_id"].astype(str) == sku]
    if warehouse != "All":
        filtered = filtered[filtered["warehouse_id"].astype(str) == warehouse]

    target = TASKS[task]["target"]
    filtered[target] = pd.to_numeric(filtered[target], errors="coerce")
    st.metric("Filtered records", f"{len(filtered):,}")
    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    daily = filtered.groupby("date", as_index=False)[target].mean() if "date" in filtered else None
    if daily is not None:
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
        daily = daily.dropna(subset=["date"]).set_index("date")
        st.markdown("### Daily target trend")
        st.line_chart(daily[target])
    st.markdown("### SKU-warehouse summary")
    group = (
        filtered.groupby(["sku_id", "warehouse_id"], dropna=False)[target]
        .agg(["count", "mean", "sum", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "Records",
                "mean": "Average",
                "sum": "Total",
                "max": "Maximum",
            }
        )
        .sort_values("Total", ascending=False)
    )
    st.dataframe(group, use_container_width=True, hide_index=True)


def page_supplier_scorecard():
    st.title("Supplier Scorecard")
    st.caption("Descriptive supplier performance view; supplier disruption is not a trained ML model.")
    path = MODEL_DATA / "supplier_risk_scorecard.csv"
    if not path.exists():
        st.warning(f"Supplier scorecard not found: {path}")
        return
    try:
        df = load_csv(str(path))
    except Exception as exc:
        st.error(f"Could not load supplier scorecard: {exc}")
        return
    st.metric("Supplier records", f"{len(df):,}")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.info(
        "This scorecard summarizes historical supplier/purchase-order information. "
        "It does not generate a supervised supplier-disruption prediction."
    )


def page_model_performance():
    st.title("Model Performance")
    metrics_path = AUDIT / "phase6_test_metrics.csv"
    report_path = AUDIT / "phase6_evaluation_report.json"
    if not metrics_path.exists() or not report_path.exists():
        st.error("Phase 6 metrics are missing. Run Phase 6 first.")
        return

    metrics = load_csv(str(metrics_path))
    report = load_json(str(report_path))
    st.markdown("### Independent test metrics")

    # Separate task-specific metric views to avoid showing irrelevant NaN/None fields.
    task_labels = {
        "stockout": "Stockout classification",
        "unfulfilled_demand": "Unfulfilled demand regression",
        "next_day_demand": "Next-day demand regression",
    }
    selected_task = st.selectbox(
        "Select model",
        list(task_labels),
        format_func=lambda value: task_labels[value],
        key="performance_task",
    )
    row = metrics.loc[metrics["task"] == selected_task]
    if row.empty:
        st.warning("Metrics for the selected task are unavailable.")
    else:
        result = row.iloc[0]
        st.caption(
            f"Selected model: {result.get('selected_model', '—')} | "
            f"Test records: {int(result.get('test_rows', 0)):,}"
        )
        if selected_task == "stockout":
            cols = st.columns(4)
            values = [
                ("PR-AUC", result.get("pr_auc"), ".4f"),
                ("ROC-AUC", result.get("roc_auc"), ".4f"),
                ("Precision", result.get("precision"), ".2%"),
                ("Recall", result.get("recall"), ".2%"),
                ("F1-score", result.get("f1"), ".4f"),
                ("Balanced accuracy", result.get("balanced_accuracy"), ".2%"),
                ("Specificity", result.get("specificity"), ".2%"),
                ("Brier score", result.get("brier_score"), ".4f"),
            ]
            for i, (label, value, fmt) in enumerate(values):
                with cols[i % 4]:
                    number = safe_float(value)
                    st.metric(label, format(number, fmt) if np.isfinite(number) else "—")
        else:
            cols = st.columns(4)
            values = [
                ("MAE", result.get("mae"), ".3f"),
                ("RMSE", result.get("rmse"), ".3f"),
                ("R²", result.get("r2"), ".3f"),
                ("Baseline MAE", result.get("baseline_mae"), ".3f"),
                ("MAE improvement", result.get("mae_improvement_vs_baseline_pct"), ".2%"),
                ("Mean error", result.get("mean_error_pred_minus_actual"), ".3f"),
            ]
            for i, (label, value, fmt) in enumerate(values):
                with cols[i % 4]:
                    number = safe_float(value)
                    if label == "MAE improvement" and np.isfinite(number):
                        number = number / 100.0 if number > 1 else number
                    st.metric(label, format(number, fmt) if np.isfinite(number) else "—")

    st.markdown("### Stockout confusion matrix")
    cm_path = AUDIT / "phase6_confusion_matrix_stockout.csv"
    if cm_path.exists():
        cm = load_csv(str(cm_path))
        if len(cm.columns) >= 3:
            cm = cm.set_index(cm.columns[0])
            cm.index.name = "Actual class"
            cm.columns = ["Predicted: No stockout", "Predicted: Stockout"]
            cm.index = ["Actual: No stockout", "Actual: Stockout"]
        st.dataframe(cm, use_container_width=True)
        st.caption("Rows represent actual outcomes; columns represent model predictions.")
    else:
        st.warning("Stockout confusion matrix file is missing.")

    st.markdown("### Model limitations")
    for limitation in report.get("limitations", []):
        st.write(f"- {limitation}")

    st.markdown("### Feature importance")
    for task in TASKS:
        path = AUDIT / f"phase6_feature_importance_{task}.csv"
        if path.exists():
            with st.expander(TASKS[task]["label"]):
                importance = load_csv(str(path)).head(15)
                if {"feature", "importance"}.issubset(importance.columns):
                    st.bar_chart(importance.set_index("feature")["importance"])
                st.dataframe(importance, use_container_width=True, hide_index=True)


def main():
    st.sidebar.title("💊 PharmaSmart AI")
    st.sidebar.caption("Inventory intelligence | ML decision support")
    pages = [
        "Executive Overview",
        "Stockout Risk",
        "Unfulfilled Demand",
        "Next-day Demand Forecast",
        "SKU & Warehouse Analytics",
        "Supplier Scorecard",
        "Model Performance",
    ]
    page = st.sidebar.radio("Navigation", pages)
    st.sidebar.divider()
    st.sidebar.caption("Phase 7 | Demonstration build")
    st.sidebar.caption("Models: Phase 5 frozen pipelines")

    if page == "Executive Overview":
        page_overview()
    elif page == "Stockout Risk":
        prediction_page("stockout")
    elif page == "Unfulfilled Demand":
        prediction_page("unfulfilled_demand")
    elif page == "Next-day Demand Forecast":
        prediction_page("next_day_demand")
    elif page == "SKU & Warehouse Analytics":
        page_sku_warehouse()
    elif page == "Supplier Scorecard":
        page_supplier_scorecard()
    elif page == "Model Performance":
        page_model_performance()


if __name__ == "__main__":
    main()
