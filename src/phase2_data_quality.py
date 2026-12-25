#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# PharmaSmart AI — Phase 2: Data Ingestion and Quality Assessment

## Objective
Load the nine source CSV files, validate their schemas and data types, assess
missingness, duplicates, key integrity, date coverage, numeric anomalies, and
business reconciliation rules. Produce validated copies and machine-readable
quality reports without modifying or overwriting the original raw files.

## Methodology
1. Resolve the project root from this script's location.
2. Read all expected source tables from data/raw/.
3. Compare observed columns with the expected data contract.
4. Parse known date columns and coerce known numeric columns safely.
5. Audit primary keys and foreign-key relationships.
6. Test inventory arithmetic and purchase-order linkage/reconciliation.
7. Summarise missingness, duplicates, numeric ranges and IQR outlier counts.
8. Export processed CSV copies, CSV audit tables, a JSON report, an optional
   Excel workbook, and a Markdown phase summary.

## Expected outputs
- data/processed/*.csv
- reports/audit/phase2_quality_report.json
- reports/audit/phase2_table_profiles.csv
- reports/audit/phase2_missing_values.csv
- reports/audit/phase2_key_checks.csv
- reports/audit/phase2_reconciliation_checks.csv
- reports/audit/phase2_numeric_outliers.csv
- reports/audit/phase2_quality_report.xlsx (when openpyxl is available)
- reports/phase_summaries/phase2_summary.md

## Validation and interpretation
This phase reports outliers; it does not automatically delete them. Missing
values are not automatically imputed. Business checks are reported with their
tested denominator. A failed business reconciliation is a finding to
investigate, not a reason to silently alter source values. The script exits
with a non-zero status for missing files, unreadable files, or schema failures.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDIT_DIR = PROJECT_ROOT / "reports" / "audit"
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase_summaries"

EXPECTED_COLUMNS = {
    "data_dictionary.csv": ["table", "position", "column", "type", "key", "description"],
    "dim_calendar.csv": ["date", "year", "quarter", "month", "month_name", "week_of_year",
                         "day_of_month", "day_of_week", "day_of_week_num", "is_weekend",
                         "is_month_end", "indian_season", "festive_dip_flag"],
    "dim_sku.csv": ["sku_id", "product_name", "category", "dosage_form", "storage_condition",
                    "shelf_life_months", "case_size", "moq_cases", "unit_cost_inr",
                    "unit_price_inr", "markup_pct", "base_daily_demand_per_wh",
                    "demand_volatility", "order_cost_inr", "supplier_id", "abc_class"],
    "dim_supplier.csv": ["supplier_id", "supplier_name", "planned_lead_time_mean_days",
                         "lead_time_sd_days", "delivery_reliability", "cold_chain_capable"],
    "dim_warehouse.csv": ["warehouse_id", "warehouse_name", "city", "state", "region",
                          "latitude", "longitude", "demand_size_factor", "extra_transit_days",
                          "cold_chain_enabled"],
    "dim_sku_warehouse.csv": ["sku_wh_key", "warehouse_id", "sku_id", "supplier_id",
                              "abc_class", "xyz_class", "abc_xyz_segment", "demand_cv_weekly",
                              "inventory_policy", "review_period_days", "service_level_target",
                              "recommended_strategy", "base_daily_demand_units",
                              "planned_lead_time_days"],
    "fact_events.csv": ["event_id", "event_type", "start_date", "end_date", "duration_days",
                        "warehouse_id", "category", "sku_id", "supplier_id", "demand_multiplier",
                        "planning_lead_time_multiplier", "actual_lead_time_multiplier"],
    "fact_inventory_daily.csv": ["record_id", "date", "sku_wh_key", "warehouse_id", "sku_id",
        "supplier_id", "opening_stock", "receipts_qty", "received_po_number",
        "po_qty_ordered_on_receipt", "receipt_lead_time_days", "demand_qty", "issued_qty",
        "unfulfilled_qty", "expired_writeoff_qty", "cold_chain_excursion_loss_qty",
        "closing_stock", "on_order_qty", "inventory_position", "inventory_position_at_review",
        "forecast_daily_demand_28d", "demand_std_28d", "expected_lead_time_days",
        "safety_stock", "reorder_point", "eoq_qty", "max_stock_level", "reorder_triggered",
        "po_number", "order_qty", "order_value_inr", "ordering_cost_inr", "stockout_flag",
        "days_of_cover", "fill_rate_daily", "stock_status", "stock_value_inr", "sales_value_inr",
        "cogs_inr", "lost_sales_value_inr", "writeoff_value_inr", "holding_cost_inr",
        "outbreak_flag", "tender_promo_flag", "supplier_disruption_flag", "latest_batch_no",
        "latest_batch_expiry_date", "days_to_expiry_latest_batch", "recommended_action"],
    "fact_purchase_orders.csv": ["po_number", "sku_wh_key", "warehouse_id", "sku_id", "supplier_id",
        "order_date", "ordered_qty", "unit_cost_inr", "ordered_value_inr",
        "expected_lead_time_days", "expected_delivery_date", "actual_lead_time_days",
        "actual_delivery_date", "delay_days", "is_late", "received_qty", "received_value_inr",
        "short_shipped_qty", "fill_rate", "is_short_shipped", "supplier_disruption_at_order",
        "po_status"],
}

DATE_COLUMNS = {
    "dim_calendar.csv": ["date"],
    "fact_events.csv": ["start_date", "end_date"],
    "fact_inventory_daily.csv": ["date", "latest_batch_expiry_date"],
    "fact_purchase_orders.csv": ["order_date", "expected_delivery_date", "actual_delivery_date"],
}
PRIMARY_KEYS = {
    "dim_calendar.csv": ["date"], "dim_sku.csv": ["sku_id"],
    "dim_supplier.csv": ["supplier_id"], "dim_warehouse.csv": ["warehouse_id"],
    "dim_sku_warehouse.csv": ["sku_wh_key"], "fact_events.csv": ["event_id"],
    "fact_inventory_daily.csv": ["record_id"], "fact_purchase_orders.csv": ["po_number"],
}
NUMERIC_COLUMNS = {
    "dim_calendar.csv": ["year", "quarter", "month", "week_of_year", "day_of_month",
        "day_of_week_num", "is_weekend", "is_month_end", "festive_dip_flag"],
    "dim_sku.csv": ["shelf_life_months", "case_size", "moq_cases", "unit_cost_inr",
        "unit_price_inr", "markup_pct", "base_daily_demand_per_wh", "demand_volatility", "order_cost_inr"],
    "dim_supplier.csv": ["planned_lead_time_mean_days", "lead_time_sd_days", "delivery_reliability"],
    "dim_warehouse.csv": ["latitude", "longitude", "demand_size_factor", "extra_transit_days"],
    "dim_sku_warehouse.csv": ["demand_cv_weekly", "review_period_days", "service_level_target",
        "base_daily_demand_units", "planned_lead_time_days"],
    "fact_events.csv": ["duration_days", "demand_multiplier", "planning_lead_time_multiplier",
        "actual_lead_time_multiplier"],
    "fact_inventory_daily.csv": ["opening_stock", "receipts_qty", "po_qty_ordered_on_receipt",
        "receipt_lead_time_days", "demand_qty", "issued_qty", "unfulfilled_qty",
        "expired_writeoff_qty", "cold_chain_excursion_loss_qty", "closing_stock", "on_order_qty",
        "inventory_position", "inventory_position_at_review", "forecast_daily_demand_28d",
        "demand_std_28d", "expected_lead_time_days", "safety_stock", "reorder_point", "eoq_qty",
        "max_stock_level", "reorder_triggered", "order_qty", "order_value_inr", "ordering_cost_inr",
        "stockout_flag", "days_of_cover", "fill_rate_daily", "stock_value_inr", "sales_value_inr",
        "cogs_inr", "lost_sales_value_inr", "writeoff_value_inr", "holding_cost_inr",
        "outbreak_flag", "tender_promo_flag", "supplier_disruption_flag", "days_to_expiry_latest_batch"],
    "fact_purchase_orders.csv": ["ordered_qty", "unit_cost_inr", "ordered_value_inr",
        "expected_lead_time_days", "actual_lead_time_days", "delay_days", "is_late",
        "received_qty", "received_value_inr", "short_shipped_qty", "fill_rate",
        "is_short_shipped", "supplier_disruption_at_order"],
}
REQUIRED_FILES = list(EXPECTED_COLUMNS)

def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")

def ensure_dirs():
    for folder in (PROCESSED_DIR, AUDIT_DIR, SUMMARY_DIR):
        folder.mkdir(parents=True, exist_ok=True)

def load_tables():
    tables, errors = {}, []
    for filename in REQUIRED_FILES:
        path = RAW_DIR / filename
        if not path.exists():
            errors.append(f"Missing required file: {path}")
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
            tables[filename] = df
            logging.info("Loaded %-28s rows=%s columns=%s", filename, f"{len(df):,}", len(df.columns))
        except Exception as exc:
            errors.append(f"Could not read {filename}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))
    return tables

def schema_audit(tables):
    records, failures = [], []
    for name, expected in EXPECTED_COLUMNS.items():
        observed = list(tables[name].columns)
        missing = [c for c in expected if c not in observed]
        extra = [c for c in observed if c not in expected]
        records.append({"table": name, "expected_columns": len(expected),
                        "observed_columns": len(observed), "missing_columns": ";".join(missing),
                        "extra_columns": ";".join(extra), "schema_pass": not missing})
        if missing:
            failures.append(f"{name}: missing columns {missing}")
    return pd.DataFrame(records), failures

def parse_and_validate_types(tables):
    type_errors = []
    for name, df in tables.items():
        for col in DATE_COLUMNS.get(name, []):
            before_nonnull = int(df[col].notna().sum())
            parsed = pd.to_datetime(df[col], errors="coerce")
            newly_invalid = int((df[col].notna() & parsed.isna()).sum())
            if newly_invalid:
                type_errors.append({"table": name, "column": col,
                                    "invalid_non_null_values": newly_invalid})
            df[col] = parsed
        for col in NUMERIC_COLUMNS.get(name, []):
            original_nonnull = int(df[col].notna().sum())
            converted = pd.to_numeric(df[col], errors="coerce")
            newly_invalid = int((df[col].notna() & converted.isna()).sum())
            if newly_invalid:
                type_errors.append({"table": name, "column": col,
                                    "invalid_non_null_values": newly_invalid})
            df[col] = converted
    return pd.DataFrame(type_errors, columns=["table", "column", "invalid_non_null_values"])

def table_profiles(tables):
    rows, missing_rows = [], []
    for name, df in tables.items():
        rows.append({"table": name, "rows": len(df), "columns": len(df.columns),
                     "duplicate_full_rows": int(df.duplicated().sum()),
                     "memory_mb": round(df.memory_usage(deep=True).sum()/1024**2, 2)})
        for col in df.columns:
            n = int(df[col].isna().sum())
            missing_rows.append({"table": name, "column": col, "missing_count": n,
                                 "missing_pct": round(100*n/len(df), 3) if len(df) else 0})
    return pd.DataFrame(rows), pd.DataFrame(missing_rows)

def key_audit(tables):
    checks = []
    for name, cols in PRIMARY_KEYS.items():
        df = tables[name]
        nulls = int(df[cols].isna().any(axis=1).sum())
        duplicates = int(df.duplicated(subset=cols, keep=False).sum())
        checks.append({"check": f"{name} primary key", "rows_tested": len(df),
                       "violations": nulls + duplicates, "null_key_rows": nulls,
                       "duplicate_key_rows": duplicates, "passed": nulls == 0 and duplicates == 0})
    inv = tables["fact_inventory_daily.csv"]
    po = tables["fact_purchase_orders.csv"]
    relations = [
        ("inventory -> sku_warehouse", inv, "sku_wh_key", tables["dim_sku_warehouse.csv"], "sku_wh_key"),
        ("inventory -> warehouse", inv, "warehouse_id", tables["dim_warehouse.csv"], "warehouse_id"),
        ("inventory -> sku", inv, "sku_id", tables["dim_sku.csv"], "sku_id"),
        ("inventory -> supplier", inv, "supplier_id", tables["dim_supplier.csv"], "supplier_id"),
        ("inventory -> calendar", inv, "date", tables["dim_calendar.csv"], "date"),
        ("purchase_orders -> sku_warehouse", po, "sku_wh_key", tables["dim_sku_warehouse.csv"], "sku_wh_key"),
        ("purchase_orders -> supplier", po, "supplier_id", tables["dim_supplier.csv"], "supplier_id"),
        ("purchase_orders -> warehouse", po, "warehouse_id", tables["dim_warehouse.csv"], "warehouse_id"),
        ("purchase_orders -> sku", po, "sku_id", tables["dim_sku.csv"], "sku_id"),
    ]
    for label, child, ccol, parent, pcol in relations:
        parent_values = set(parent[pcol].dropna().astype(str))
        child_values = child[ccol].dropna().astype(str)
        unmatched = int((~child_values.isin(parent_values)).sum())
        nulls = int(child[ccol].isna().sum())
        checks.append({"check": label, "rows_tested": len(child), "violations": unmatched,
                       "null_key_rows": nulls, "duplicate_key_rows": 0,
                       "passed": unmatched == 0})
    return pd.DataFrame(checks)

def reconciliation_audit(tables):
    inv, po = tables["fact_inventory_daily.csv"], tables["fact_purchase_orders.csv"]
    rows = []
    def add(name, mask, n, detail):
        failures = int((~mask).sum()) if len(mask) else 0
        rows.append({"check": name, "rows_tested": int(n), "failed_rows": failures,
                     "pass_rate_pct": round(100*(n-failures)/n, 4) if n else None,
                     "details": detail})
    # Inventory movement: closing = opening + receipts - issued - write-offs/losses.
    cols = ["opening_stock", "receipts_qty", "issued_qty", "expired_writeoff_qty",
            "cold_chain_excursion_loss_qty", "closing_stock"]
    d = inv.dropna(subset=cols).copy()
    expected_close = (d.opening_stock + d.receipts_qty - d.issued_qty -
                      d.expired_writeoff_qty - d.cold_chain_excursion_loss_qty)
    add("inventory stock balance", np.isclose(d.closing_stock, expected_close, atol=1e-6),
        len(d), "closing_stock = opening_stock + receipts_qty - issued_qty - expiry writeoff - cold-chain loss")
    d = inv.dropna(subset=["demand_qty", "issued_qty", "unfulfilled_qty"])
    add("demand fulfilment balance", np.isclose(d.demand_qty, d.issued_qty + d.unfulfilled_qty, atol=1e-6),
        len(d), "demand_qty = issued_qty + unfulfilled_qty")
    d = inv.dropna(subset=["stockout_flag", "unfulfilled_qty"])
    add("stockout flag consistency", (d.stockout_flag.astype(float) == (d.unfulfilled_qty > 0).astype(int)),
        len(d), "stockout_flag should equal 1 when unfulfilled_qty > 0")
    # PO quantity arithmetic only for received/partially received orders with known values.
    d = po.dropna(subset=["ordered_qty", "received_qty", "short_shipped_qty"])
    add("purchase order quantity balance",
        np.isclose(d.ordered_qty, d.received_qty + d.short_shipped_qty, atol=1e-6),
        len(d), "ordered_qty = received_qty + short_shipped_qty")
    return pd.DataFrame(rows)

def outlier_audit(tables):
    rows = []
    for name, df in tables.items():
        for col in NUMERIC_COLUMNS.get(name, []):
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) < 4:
                continue
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3-q1
            if iqr == 0:
                low, high = q1, q3
            else:
                low, high = q1-1.5*iqr, q3+1.5*iqr
            count = int(((s < low) | (s > high)).sum())
            rows.append({"table": name, "column": col, "non_null_count": len(s),
                         "q1": float(q1), "q3": float(q3), "lower_bound": float(low),
                         "upper_bound": float(high), "outlier_count": count,
                         "outlier_pct": round(100*count/len(s), 3)})
    return pd.DataFrame(rows)

def json_safe(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if pd.isna(value): return None
    return value

def export_outputs(tables, schema, profiles, missing, keys, recon, outliers, type_errors):
    for name, df in tables.items():
        df.to_csv(PROCESSED_DIR / name, index=False, date_format="%Y-%m-%d")
    schema.to_csv(AUDIT_DIR / "phase2_schema_audit.csv", index=False)
    profiles.to_csv(AUDIT_DIR / "phase2_table_profiles.csv", index=False)
    missing.to_csv(AUDIT_DIR / "phase2_missing_values.csv", index=False)
    keys.to_csv(AUDIT_DIR / "phase2_key_checks.csv", index=False)
    recon.to_csv(AUDIT_DIR / "phase2_reconciliation_checks.csv", index=False)
    outliers.to_csv(AUDIT_DIR / "phase2_numeric_outliers.csv", index=False)
    type_errors.to_csv(AUDIT_DIR / "phase2_type_errors.csv", index=False)
    report = {
        "project": "PharmaSmart AI", "phase": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_directory": str(RAW_DIR), "processed_directory": str(PROCESSED_DIR),
        "tables": profiles.to_dict(orient="records"),
        "schema_failures": schema.loc[~schema.schema_pass, "table"].tolist(),
        "key_check_failures": keys.loc[~keys.passed, "check"].tolist(),
        "reconciliation_checks": recon.to_dict(orient="records"),
        "type_conversion_errors": type_errors.to_dict(orient="records"),
        "note": "Outliers and missing values are reported, not automatically removed or imputed."
    }
    with open(AUDIT_DIR / "phase2_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=json_safe)
    try:
        with pd.ExcelWriter(AUDIT_DIR / "phase2_quality_report.xlsx", engine="openpyxl") as writer:
            schema.to_excel(writer, sheet_name="Schema", index=False)
            profiles.to_excel(writer, sheet_name="Table Profiles", index=False)
            missing.to_excel(writer, sheet_name="Missing Values", index=False)
            keys.to_excel(writer, sheet_name="Key Checks", index=False)
            recon.to_excel(writer, sheet_name="Reconciliation", index=False)
            outliers.to_excel(writer, sheet_name="Outliers", index=False)
            type_errors.to_excel(writer, sheet_name="Type Errors", index=False)
    except ImportError:
        logging.warning("openpyxl not installed; Excel report skipped. CSV reports are available.")
    total_rows = int(profiles["rows"].sum())
    passed_keys = int(keys["passed"].sum())
    summary = f"""# PharmaSmart AI — Phase 2 Summary

## Execution
- Generated (UTC): {datetime.now(timezone.utc).isoformat()}
- Source tables loaded: {len(tables)}/{len(REQUIRED_FILES)}
- Total rows across source tables: {total_rows:,}
- Total columns across source tables: {int(profiles['columns'].sum()):,}

## Validation
- Schema checks passed: {int(schema.schema_pass.sum())}/{len(schema)}
- Primary/foreign key checks passed: {passed_keys}/{len(keys)}
- Type conversion errors: {len(type_errors)}
- Reconciliation checks: {len(recon)}
- Reconciliation failures: {int(recon.failed_rows.sum())}

## Outputs
- Cleaned/parsed copies: `data/processed/`
- Audit reports: `reports/audit/phase2_*`
- Detailed workbook: `reports/audit/phase2_quality_report.xlsx` (if openpyxl is installed)

## Important interpretation
No raw source file was modified. Missing values were not automatically imputed.
IQR outliers were flagged for review, not deleted. Review each reconciliation
failure and each type conversion error before modelling.

## Next step
Proceed to Phase 3 only after reviewing the key and reconciliation reports.
"""
    (SUMMARY_DIR / "phase2_summary.md").write_text(summary, encoding="utf-8")

def main():
    setup_logging()
    ensure_dirs()
    print("="*76 + "\nPharmaSmart AI | Phase 2 — Data Quality Assessment\n" + "="*76)
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data folder not found: {RAW_DIR}")
    tables = load_tables()
    schema, schema_failures = schema_audit(tables)
    if schema_failures:
        raise ValueError("Schema validation failed:\n" + "\n".join(schema_failures))
    type_errors = parse_and_validate_types(tables)
    profiles, missing = table_profiles(tables)
    keys = key_audit(tables)
    recon = reconciliation_audit(tables)
    outliers = outlier_audit(tables)
    export_outputs(tables, schema, profiles, missing, keys, recon, outliers, type_errors)
    print("\nTABLE PROFILE")
    print(profiles.to_string(index=False))
    print("\nKEY CHECKS")
    print(keys[["check", "rows_tested", "violations", "passed"]].to_string(index=False))
    print("\nRECONCILIATION CHECKS")
    print(recon[["check", "rows_tested", "failed_rows", "pass_rate_pct"]].to_string(index=False))
    print("\nTYPE CONVERSION ERRORS:", len(type_errors))
    print("\nPhase 2 completed. Review reports before proceeding.")
    print(f"Processed data: {PROCESSED_DIR}")
    print(f"Audit reports: {AUDIT_DIR}")
    print(f"Summary: {SUMMARY_DIR / 'phase2_summary.md'}")
    # Fail only for schema/type conversion problems or failed key integrity.
    critical = (not keys["passed"].all()) or (len(type_errors) > 0)
    if critical:
        print("\nWARNING: Critical data-quality findings exist. Do not proceed to modelling yet.")
        return 2
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 2 failed: %s", exc)
        print(f"\nPHASE 2 FAILED: {exc}")
        sys.exit(1)
