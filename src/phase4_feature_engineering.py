#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PharmaSmart AI — Phase 4: Leakage-Controlled Feature Engineering

Prediction contract:
At the end of day T, use information finalized by that time to predict the
same SKU-warehouse outcome on calendar day T+1.

This script deliberately excludes full-period ABC/XYZ classifications and
other dimension fields whose historical availability cannot be established.
It builds lags on the complete sorted fact table before filtering target rows.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "data" / "model_data"
AUDIT_DIR = PROJECT_ROOT / "reports" / "audit"
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase_summaries"

INV_FILE = "fact_inventory_daily.csv"
SKU_FILE = "dim_sku.csv"
WH_FILE = "dim_warehouse.csv"
SWH_FILE = "dim_sku_warehouse.csv"
SUP_FILE = "dim_supplier.csv"
PO_FILE = "fact_purchase_orders.csv"

TASKS = {
    "stockout": "target_next_day_stockout",
    "unfulfilled_demand": "target_next_day_unfulfilled_qty",
    "next_day_demand": "target_next_day_demand_qty",
}

# Same-day values are eligible because the prediction is made after the
# end-of-day T snapshot has been finalized. They predict T+1, not T.
CURRENT_NUMERIC = [
    "opening_stock", "receipts_qty", "po_qty_ordered_on_receipt",
    "receipt_lead_time_days", "demand_qty", "issued_qty", "unfulfilled_qty",
    "expired_writeoff_qty", "cold_chain_excursion_loss_qty", "closing_stock",
    "on_order_qty", "inventory_position", "inventory_position_at_review",
    "reorder_triggered", "order_qty", "order_value_inr", "ordering_cost_inr",
    "stockout_flag", "days_of_cover", "fill_rate_daily", "stock_value_inr",
    "sales_value_inr", "cogs_inr", "lost_sales_value_inr", "writeoff_value_inr",
    "holding_cost_inr", "outbreak_flag", "tender_promo_flag",
    "days_to_expiry_latest_batch",
]

# These fields are retained only as fixed descriptors/configuration fields.
# ABC/XYZ and policies are excluded because their values may use full-period
# information or encode classifications derived from historical outcomes.
SKU_FEATURES = ["category", "dosage_form", "storage_condition"]
WH_FEATURES = ["region"]
SWH_STATIC_FEATURES = [
    "planned_lead_time_days", "review_period_days",
    "service_level_target",
]

HISTORY_SOURCE_COLS = [
    "demand_qty", "unfulfilled_qty", "stockout_flag",
    "closing_stock", "fill_rate_daily",
]
HISTORY_SUFFIXES = (
    "_lag1", "_lag7", "_rolling7_mean_prior", "_rolling28_mean_prior"
)

# Explicit exclusions: never allow these into model predictors.
FORBIDDEN_FEATURES = {
    "record_id", "date", "target_date",
    "target_next_day_stockout",
    "target_next_day_unfulfilled_qty",
    "target_next_day_demand_qty",
    "latest_batch_no", "latest_batch_expiry_date",
    "abc_class", "xyz_class", "abc_xyz_segment", "demand_cv_weekly",
    "inventory_policy", "recommended_strategy", "recommended_action",
}

def setup():
    for folder in (MODEL_DIR, AUDIT_DIR, SUMMARY_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

def locate(filename: str) -> Path:
    for folder in (PROCESSED, RAW):
        path = folder / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing {filename}. Check data/processed and data/raw."
    )

def read_table(filename: str, parse_dates=None) -> pd.DataFrame:
    return pd.read_csv(locate(filename), parse_dates=parse_dates, low_memory=False)

def require_columns(df: pd.DataFrame, columns: list[str], table: str):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{table} is missing required columns: {missing}")

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["day_of_week"] = d.dt.dayofweek.astype("int8")
    df["day_of_month"] = d.dt.day.astype("int8")
    df["month"] = d.dt.month.astype("int8")
    df["quarter"] = d.dt.quarter.astype("int8")
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype("int8")
    return df

def add_history_features(full_history: pd.DataFrame) -> pd.DataFrame:
    """Build prior-only lags/rolling statistics before target-row filtering."""
    df = full_history.copy()
    grouped = df.groupby("sku_wh_key", sort=False)
    for col in HISTORY_SOURCE_COLS:
        if col not in df.columns:
            continue
        df[f"{col}_lag1"] = grouped[col].shift(1)
        df[f"{col}_lag7"] = grouped[col].shift(7)
        df[f"{col}_rolling7_mean_prior"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window=7, min_periods=3).mean()
        )
        df[f"{col}_rolling28_mean_prior"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window=28, min_periods=7).mean()
        )
    return df

def join_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    sku = read_table(SKU_FILE)
    wh = read_table(WH_FILE)
    swh = read_table(SWH_FILE)

    require_columns(sku, ["sku_id", *SKU_FEATURES], SKU_FILE)
    require_columns(wh, ["warehouse_id", *WH_FEATURES], WH_FILE)
    require_columns(swh, ["sku_wh_key", *SWH_STATIC_FEATURES], SWH_FILE)

    for table, key, name in (
        (sku, "sku_id", SKU_FILE),
        (wh, "warehouse_id", WH_FILE),
        (swh, "sku_wh_key", SWH_FILE),
    ):
        if table[key].duplicated().any():
            raise ValueError(f"{name}: duplicate key values in {key}; join aborted.")

    df = df.merge(
        sku[["sku_id", *SKU_FEATURES]], on="sku_id",
        how="left", validate="many_to_one",
    )
    df = df.merge(
        wh[["warehouse_id", *WH_FEATURES]], on="warehouse_id",
        how="left", validate="many_to_one",
    )
    df = df.merge(
        swh[["sku_wh_key", *SWH_STATIC_FEATURES]], on="sku_wh_key",
        how="left", validate="many_to_one",
    )

    required_dim_cols = SKU_FEATURES + WH_FEATURES + SWH_STATIC_FEATURES
    missing_counts = df[required_dim_cols].isna().sum()
    bad = missing_counts[missing_counts > 0]
    if not bad.empty:
        raise ValueError(f"Missing dimension values after joins: {bad.to_dict()}")
    return df

def build_base():
    inv = read_table(INV_FILE, parse_dates=["date"])
    required = [
        "date", "sku_wh_key", "record_id", "warehouse_id", "sku_id",
        "supplier_id", "demand_qty", "issued_qty", "unfulfilled_qty",
        "stockout_flag", "closing_stock", "fill_rate_daily",
    ]
    require_columns(inv, required, INV_FILE)

    if inv["date"].isna().any():
        raise ValueError("Invalid or missing inventory dates.")
    if inv.duplicated(["date", "sku_wh_key"]).any():
        raise ValueError("Duplicate date + sku_wh_key records found.")

    inv["date"] = pd.to_datetime(inv["date"]).dt.normalize()
    inv = inv.sort_values(["sku_wh_key", "date"]).reset_index(drop=True)

    # Check daily continuity within every entity before generating lags.
    date_gaps = inv.groupby("sku_wh_key", sort=False)["date"].diff().dt.days
    gap_count = int(date_gaps.notna().sum() - date_gaps.eq(1).sum())
    if gap_count:
        logging.warning(
            "%s non-consecutive date intervals found. Lag features remain "
            "previous-observation lags; target rows require exact T+1.",
            gap_count,
        )

    inv = add_calendar_features(inv)

    # All history features are generated on the complete series, before
    # rows without a next-day target are removed.
    inv = add_history_features(inv)

    grouped = inv.groupby("sku_wh_key", sort=False)
    inv["target_date"] = grouped["date"].shift(-1)
    inv["target_next_day_stockout"] = grouped["stockout_flag"].shift(-1)
    inv["target_next_day_unfulfilled_qty"] = grouped["unfulfilled_qty"].shift(-1)
    inv["target_next_day_demand_qty"] = grouped["demand_qty"].shift(-1)

    consecutive = (inv["target_date"] - inv["date"]).dt.days.eq(1)
    dropped_gap = int((inv["target_date"].notna() & ~consecutive).sum())
    data = inv.loc[consecutive].copy()
    if data.empty:
        raise ValueError("No exact next-calendar-day target rows available.")

    data = join_dimensions(data)

    # Defensive assertions for the prediction contract and labels.
    assert (data["target_date"] - data["date"]).dt.days.eq(1).all()
    assert not set(TASKS.values()).intersection(
        set(CURRENT_NUMERIC + SKU_FEATURES + WH_FEATURES + SWH_STATIC_FEATURES)
    )
    return data, dropped_gap, gap_count

def choose_features(df: pd.DataFrame) -> list[str]:
    numeric = [c for c in CURRENT_NUMERIC if c in df.columns]
    history = [
        c for c in df.columns
        if any(c.endswith(suffix) for suffix in HISTORY_SUFFIXES)
    ]
    calendar = [
        "day_of_week", "day_of_month", "month", "quarter", "is_weekend"
    ]
    categorical = [
        c for c in ["warehouse_id", "sku_id", "supplier_id",
                    "stock_status", *SKU_FEATURES, *WH_FEATURES]
        if c in df.columns
    ]
    static_numeric = [c for c in SWH_STATIC_FEATURES if c in df.columns]

    features = list(dict.fromkeys(
        numeric + history + calendar + categorical + static_numeric
    ))
    features = [c for c in features if c not in FORBIDDEN_FEATURES]
    if not features:
        raise ValueError("No predictor features selected.")
    return features

def chronological_splits(df: pd.DataFrame):
    dates = np.array(sorted(pd.to_datetime(df["target_date"].unique())))
    if len(dates) < 10:
        raise ValueError("Insufficient unique target dates for chronological split.")
    n = len(dates)
    train_end = int(np.floor(n * 0.70))
    val_end = int(np.floor(n * 0.85))
    train_end = max(1, train_end)
    val_end = min(max(train_end + 1, val_end), n - 1)

    train_dates = set(dates[:train_end])
    val_dates = set(dates[train_end:val_end])
    test_dates = set(dates[val_end:])

    splits = {
        "train": df[df["target_date"].isin(train_dates)].copy(),
        "validation": df[df["target_date"].isin(val_dates)].copy(),
        "test": df[df["target_date"].isin(test_dates)].copy(),
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("A chronological split is empty.")
    assert splits["train"]["target_date"].max() < splits["validation"]["target_date"].min()
    assert splits["validation"]["target_date"].max() < splits["test"]["target_date"].min()
    return splits

def export_task(task: str, df: pd.DataFrame, features: list[str], target: str):
    task_dir = MODEL_DIR / task
    task_dir.mkdir(parents=True, exist_ok=True)

    ids = ["date", "target_date", "sku_wh_key",
           "warehouse_id", "sku_id", "supplier_id"]
    keep = list(dict.fromkeys(
        [c for c in ids if c in df.columns] + features + [target]
    ))
    export = df[keep].copy()

    if task == "stockout":
        export[target] = pd.to_numeric(export[target], errors="coerce")
        export = export[export[target].isin([0, 1])].copy()
        export[target] = export[target].astype("int8")
    else:
        export[target] = pd.to_numeric(export[target], errors="coerce")
        export = export[np.isfinite(export[target])].copy()

    if export.empty:
        raise ValueError(f"{task}: no valid target rows remain.")

    splits = chronological_splits(export)
    export.to_csv(task_dir / "full.csv", index=False)

    rows = []
    for split_name, part in splits.items():
        part.to_csv(task_dir / f"{split_name}.csv", index=False)
        rows.append({
            "task": task,
            "split": split_name,
            "rows": len(part),
            "target_date_min": str(part["target_date"].min().date()),
            "target_date_max": str(part["target_date"].max().date()),
            "unique_target_dates": part["target_date"].nunique(),
            "target_mean": float(part[target].mean()),
            "stockout_positive_rate": (
                float(part[target].mean()) if task == "stockout" else None
            ),
        })
    return rows, export

def create_supplier_scorecard():
    """Descriptive only; never used as a model target or predictor."""
    po = read_table(
        PO_FILE,
        parse_dates=["order_date", "expected_delivery_date", "actual_delivery_date"],
    )
    required = [
        "po_number", "supplier_id", "po_status", "ordered_qty", "received_qty",
        "actual_lead_time_days", "delay_days", "is_late", "is_short_shipped",
        "fill_rate",
    ]
    require_columns(po, required, PO_FILE)
    received = po[po["po_status"].astype(str).str.lower().eq("received")].copy()
    score = received.groupby("supplier_id", as_index=False).agg(
        received_orders=("po_number", "nunique"),
        avg_actual_lead_time_days=("actual_lead_time_days", "mean"),
        avg_delay_days=("delay_days", "mean"),
        late_order_share=("is_late", "mean"),
        short_shipment_share=("is_short_shipped", "mean"),
        avg_fill_rate=("fill_rate", "mean"),
        ordered_qty=("ordered_qty", "sum"),
        received_qty=("received_qty", "sum"),
    )
    score.to_csv(MODEL_DIR / "supplier_risk_scorecard.csv", index=False)
    return score

def main():
    setup()
    print("=" * 76)
    print("PharmaSmart AI | Phase 4 — Corrected Leakage-Controlled Feature Engineering")
    print("=" * 76)

    data, dropped_gap, gap_count = build_base()
    features = choose_features(data)

    task_summaries = []
    split_summaries = []
    manifest = []

    for task, target in TASKS.items():
        task_df = data.dropna(subset=[target, "target_date"]).copy()
        rows, export = export_task(task, task_df, features, target)
        split_summaries.extend(rows)
        task_summaries.append({
            "task": task,
            "target": target,
            "rows": len(export),
            "features": len(features),
            "target_min": float(export[target].min()),
            "target_max": float(export[target].max()),
            "target_mean": float(export[target].mean()),
            "positive_rate": (
                float(export[target].mean()) if task == "stockout" else None
            ),
        })
        for feature in features:
            manifest.append({
                "task": task,
                "feature": feature,
                "role": "predictor",
                "prediction_time": "end_of_day_T",
                "availability_rule": "same-day finalized value or historical/static descriptor",
            })
        logging.info("%s exported: %s rows, %s predictors",
                     task, f"{len(export):,}", len(features))

    create_supplier_scorecard()

    pd.DataFrame(split_summaries).to_csv(
        AUDIT_DIR / "phase4_split_summary.csv", index=False
    )
    pd.DataFrame(manifest).to_csv(
        AUDIT_DIR / "phase4_feature_manifest.csv", index=False
    )
    pd.DataFrame(task_summaries).to_csv(
        AUDIT_DIR / "phase4_target_audit.csv", index=False
    )

    excluded = [
        ("abc_class", "Excluded: full-period classification provenance not established"),
        ("xyz_class", "Excluded: full-period demand-variability classification"),
        ("abc_xyz_segment", "Excluded: derived from ABC/XYZ classifications"),
        ("demand_cv_weekly", "Excluded: full-period demand variability leakage risk"),
        ("base_daily_demand_units", "Excluded: simulation-generation baseline parameter; not a normal operational observation"),
        ("inventory_policy", "Excluded: classification/policy provenance not established"),
        ("recommended_strategy", "Excluded: rule-derived strategy; provenance not established"),
        ("recommended_action", "Excluded: rule-derived action may encode target logic"),
        ("supplier_disruption_flag", "Excluded: event timestamp/availability at end of day T not independently verified"),
    ]
    pd.DataFrame(excluded, columns=["feature", "exclusion_reason"]).to_csv(
        AUDIT_DIR / "phase4_excluded_features.csv", index=False
    )

    # Check every exported split's chronology and exact one-day target horizon.
    for task in TASKS:
        task_dir = MODEL_DIR / task
        for split_name in ("train", "validation", "test"):
            part = pd.read_csv(
                task_dir / f"{split_name}.csv",
                usecols=["date", "target_date"],
                parse_dates=["date", "target_date"],
            )
            if not (part["target_date"] - part["date"]).dt.days.eq(1).all():
                raise AssertionError(
                    f"{task}/{split_name}: non-one-day target horizon found."
                )
        tr = pd.read_csv(task_dir / "train.csv", usecols=["target_date"], parse_dates=["target_date"])
        va = pd.read_csv(task_dir / "validation.csv", usecols=["target_date"], parse_dates=["target_date"])
        te = pd.read_csv(task_dir / "test.csv", usecols=["target_date"], parse_dates=["target_date"])
        assert tr.target_date.max() < va.target_date.min()
        assert va.target_date.max() < te.target_date.min()

    summary = f"""# PharmaSmart AI — Phase 4 Summary

## Prediction contract
End-of-day date T features predict the same SKU-warehouse outcome on T+1.
Every exported row has an exact one-calendar-day target horizon.

## Dataset construction
- Feature rows before task-specific target filtering: {len(data):,}
- Non-consecutive next observations excluded: {dropped_gap:,}
- Non-daily intervals found in source series: {gap_count:,}
- Predictor count per task: {len(features)}
- Split: chronological by target date, approximately 70% / 15% / 15%.

## Tasks
1. Stockout classification: `target_next_day_stockout`.
2. Unfulfilled-demand regression: `target_next_day_unfulfilled_qty`.
3. Next-day demand regression: `target_next_day_demand_qty`.
4. Supplier scorecard: descriptive only; not a trained model.

## Leakage controls
- Lag/rolling features are calculated on the complete sorted fact table before target filtering.
- Rolling features use shift(1), so their windows end at T-1.
- Target labels are shifted within SKU-warehouse and retained only for exact T+1.
- Full-period ABC/XYZ and associated policy/strategy fields are excluded.
- Static dimension joins are validated as many-to-one.
- Chronological splits are grouped by target date and checked for overlap.
- Current-day operational fields are eligible only under the end-of-day T contract.

## Outputs
- `data/model_data/` — full/train/validation/test datasets for all three tasks.
- `data/model_data/supplier_risk_scorecard.csv`
- `reports/audit/phase4_split_summary.csv`
- `reports/audit/phase4_feature_manifest.csv`
- `reports/audit/phase4_target_audit.csv`
- `reports/audit/phase4_excluded_features.csv`
- `reports/phase_summaries/phase4_summary.md`

## Limitation
The source is a simulated pharmaceutical inventory dataset. The features are
defined for an end-of-day prediction exercise and require operational validation
before use in a real inventory-management environment.
"""
    (SUMMARY_DIR / "phase4_summary.md").write_text(summary, encoding="utf-8")

    print("\nPHASE 4 COMPLETED")
    print(f"Rows: {len(data):,}")
    print(f"Predictors per task: {len(features)}")
    print(f"Non-consecutive target observations excluded: {dropped_gap:,}")
    print(f"Model data: {MODEL_DIR}")
    print(f"Audit reports: {AUDIT_DIR}")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 4 failed: %s", exc)
        print(f"\nPHASE 4 FAILED: {exc}")
        sys.exit(1)
