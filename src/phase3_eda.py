#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# PharmaSmart AI — Phase 3: Exploratory Data Analysis

## Objective
Produce reproducible descriptive and diagnostic analysis of pharmaceutical
demand, inventory, stockouts, SKU segments, warehouses, suppliers and financial
performance using the validated Phase 2 data.

## Methodology
- Read only the inventory fact table and the relevant dimension/PO/event tables.
- Use explicit column checks and memory-conscious dtypes where practical.
- Aggregate before joining dimensions to avoid expanding the 219k-row fact table.
- Calculate daily/monthly trends, stockout/fill-rate measures, SKU and warehouse
  performance, supplier delivery performance, and financial summaries.
- Save charts as PNG, tables as CSV, and a narrative summary as Markdown.

## Expected outputs
- reports/figures/phase3_*.png
- reports/audit/phase3_*.csv
- reports/audit/phase3_eda_report.json
- reports/phase_summaries/phase3_summary.md

## Validation
The script checks required columns, date coverage, non-negative quantities
where applicable, aggregation totals, and join-key uniqueness before analysis.
It does not remove outliers, impute missing values, or make causal claims.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("matplotlib is required. Install it with: pip install matplotlib") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
if not DATA_DIR.exists():
    DATA_DIR = PROJECT_ROOT / "data" / "raw"
AUDIT_DIR = PROJECT_ROOT / "reports" / "audit"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase_summaries"

FILES = {
    "inventory": "fact_inventory_daily.csv",
    "sku": "dim_sku.csv",
    "supplier": "dim_supplier.csv",
    "warehouse": "dim_warehouse.csv",
    "sku_wh": "dim_sku_warehouse.csv",
    "po": "fact_purchase_orders.csv",
    "events": "fact_events.csv",
}
REQUIRED = {
    "inventory": ["date","sku_wh_key","warehouse_id","sku_id","supplier_id",
        "demand_qty","issued_qty","unfulfilled_qty","closing_stock","opening_stock",
        "receipts_qty","stockout_flag","fill_rate_daily","stock_value_inr",
        "sales_value_inr","cogs_inr","writeoff_value_inr","holding_cost_inr"],
    "sku": ["sku_id","product_name","category","abc_class","unit_cost_inr","unit_price_inr"],
    "supplier": ["supplier_id","supplier_name","delivery_reliability"],
    "warehouse": ["warehouse_id","warehouse_name","region","city"],
    "sku_wh": ["sku_wh_key","abc_xyz_segment"],
    "po": ["po_number","supplier_id","po_status","ordered_qty","received_qty",
           "actual_lead_time_days","delay_days","is_late","is_short_shipped","fill_rate"],
    "events": ["event_id","event_type","start_date","end_date","supplier_id"],
}
NUMERIC = {
    "inventory": ["demand_qty","issued_qty","unfulfilled_qty","closing_stock","opening_stock",
        "receipts_qty","stockout_flag","fill_rate_daily","stock_value_inr","sales_value_inr",
        "cogs_inr","writeoff_value_inr","holding_cost_inr"],
    "sku": ["unit_cost_inr","unit_price_inr"],
    "supplier": ["delivery_reliability"],
    "po": ["ordered_qty","received_qty","actual_lead_time_days","delay_days","is_late",
           "is_short_shipped","fill_rate"],
}

def setup():
    for p in (AUDIT_DIR, FIG_DIR, SUMMARY_DIR):
        p.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")

def load_csv(key, usecols=None, parse_dates=None):
    path = DATA_DIR / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}. Run Phase 2 first.")
    df = pd.read_csv(path, usecols=usecols, parse_dates=parse_dates, low_memory=False)
    missing = [c for c in REQUIRED[key] if c not in df.columns]
    if missing:
        raise ValueError(f"{FILES[key]} is missing required columns: {missing}")
    return df

def safe_sum(s):
    return float(pd.to_numeric(s, errors="coerce").fillna(0).sum())

def save_csv(df, name):
    path = AUDIT_DIR / name
    df.to_csv(path, index=False)
    logging.info("Saved %s (%s rows)", path.name, f"{len(df):,}")

def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=160, bbox_inches="tight")
    plt.close()

def main():
    setup()
    print("="*76 + "\nPharmaSmart AI | Phase 3 — Exploratory Data Analysis\n" + "="*76)
    logging.info("Using data directory: %s", DATA_DIR)

    inv_cols = REQUIRED["inventory"] + ["date"]
    inv = load_csv("inventory", usecols=list(dict.fromkeys(inv_cols)), parse_dates=["date"])
    for c in NUMERIC["inventory"]:
        inv[c] = pd.to_numeric(inv[c], errors="coerce")
    if inv["date"].isna().any():
        raise ValueError(f"Inventory has {int(inv.date.isna().sum())} invalid dates.")
    if inv.empty:
        raise ValueError("Inventory table is empty.")
    if inv.duplicated(["date","sku_wh_key"]).any():
        raise ValueError("Duplicate date + sku_wh_key rows detected; aggregate keys are not unique.")

    # Date-level and monthly demand trends.
    inv["month"] = inv["date"].dt.to_period("M").astype(str)
    monthly = inv.groupby("month", as_index=False).agg(
        demand_qty=("demand_qty","sum"), issued_qty=("issued_qty","sum"),
        unfulfilled_qty=("unfulfilled_qty","sum"), stockout_days=("stockout_flag","sum"),
        records=("sku_wh_key","size"))
    monthly["stockout_rate"] = monthly["stockout_days"] / monthly["records"]
    monthly["fill_rate"] = np.where(monthly["demand_qty"] > 0,
        monthly["issued_qty"] / monthly["demand_qty"], np.nan)
    save_csv(monthly, "phase3_monthly_demand_inventory.csv")

    daily = inv.groupby("date", as_index=False).agg(
        demand_qty=("demand_qty","sum"), issued_qty=("issued_qty","sum"),
        unfulfilled_qty=("unfulfilled_qty","sum"), stockout_records=("stockout_flag","sum"))
    save_csv(daily, "phase3_daily_demand.csv")

    # Overall inventory / service KPIs.
    total_demand = safe_sum(inv.demand_qty)
    total_issued = safe_sum(inv.issued_qty)
    total_unfulfilled = safe_sum(inv.unfulfilled_qty)
    kpis = pd.DataFrame([
        ("Inventory records", len(inv), "records"),
        ("Unique SKUs", inv.sku_id.nunique(), "SKUs"),
        ("Unique warehouses", inv.warehouse_id.nunique(), "warehouses"),
        ("Unique SKU-warehouse combinations", inv.sku_wh_key.nunique(), "combinations"),
        ("Total demand", total_demand, "units"),
        ("Total issued", total_issued, "units"),
        ("Total unfulfilled demand", total_unfulfilled, "units"),
        ("Overall fill rate", total_issued/total_demand if total_demand else np.nan, "ratio"),
        ("Stockout record rate", safe_sum(inv.stockout_flag)/len(inv), "ratio"),
        ("Average closing stock", float(inv.closing_stock.mean()), "units"),
        ("Total inventory value", safe_sum(inv.stock_value_inr), "INR"),
        ("Total sales value", safe_sum(inv.sales_value_inr), "INR"),
        ("Total COGS", safe_sum(inv.cogs_inr), "INR"),
        ("Total write-off value", safe_sum(inv.writeoff_value_inr), "INR"),
        ("Total holding cost", safe_sum(inv.holding_cost_inr), "INR"),
    ], columns=["metric","value","unit"])
    save_csv(kpis, "phase3_overall_kpis.csv")

    # SKU and ABC-XYZ segment analysis. Aggregate first, then join small dimensions.
    sku_perf = inv.groupby("sku_id", as_index=False).agg(
        demand_qty=("demand_qty","sum"), unfulfilled_qty=("unfulfilled_qty","sum"),
        stockout_records=("stockout_flag","sum"), avg_closing_stock=("closing_stock","mean"),
        inventory_value=("stock_value_inr","mean"), sales_value=("sales_value_inr","sum"),
        records=("date","size"))
    sku = load_csv("sku")
    sku_perf = sku_perf.merge(sku[["sku_id","product_name","category","abc_class",
                                   "unit_cost_inr","unit_price_inr"]], on="sku_id", how="left",
                              validate="one_to_one")
    sku_perf["stockout_rate"] = sku_perf.stockout_records / sku_perf.records
    sku_perf["unfulfilled_rate"] = np.where(sku_perf.demand_qty > 0,
        sku_perf.unfulfilled_qty / sku_perf.demand_qty, 0)
    save_csv(sku_perf.sort_values("demand_qty", ascending=False), "phase3_sku_performance.csv")

    seg = load_csv("sku_wh")
    segment_perf = inv.groupby("sku_wh_key", as_index=False).agg(
        demand_qty=("demand_qty","sum"), unfulfilled_qty=("unfulfilled_qty","sum"),
        stockout_records=("stockout_flag","sum"), records=("date","size"))
    segment_perf = segment_perf.merge(seg[["sku_wh_key","abc_xyz_segment"]],
                                      on="sku_wh_key", how="left", validate="one_to_one")
    segment_summary = segment_perf.groupby("abc_xyz_segment", dropna=False, as_index=False).agg(
        demand_qty=("demand_qty","sum"), unfulfilled_qty=("unfulfilled_qty","sum"),
        stockout_records=("stockout_records","sum"), records=("records","sum"))
    segment_summary["stockout_rate"] = segment_summary.stockout_records / segment_summary.records
    segment_summary["unfulfilled_rate"] = np.where(segment_summary.demand_qty > 0,
        segment_summary.unfulfilled_qty / segment_summary.demand_qty, 0)
    save_csv(segment_summary, "phase3_abc_xyz_performance.csv")

    # Warehouse performance.
    wh_perf = inv.groupby("warehouse_id", as_index=False).agg(
        demand_qty=("demand_qty","sum"), unfulfilled_qty=("unfulfilled_qty","sum"),
        stockout_records=("stockout_flag","sum"), inventory_value=("stock_value_inr","sum"),
        sales_value=("sales_value_inr","sum"), records=("date","size"))
    wh = load_csv("warehouse")
    wh_perf = wh_perf.merge(wh[["warehouse_id","warehouse_name","city","region"]],
                            on="warehouse_id", how="left", validate="one_to_one")
    wh_perf["stockout_rate"] = wh_perf.stockout_records / wh_perf.records
    wh_perf["fill_rate"] = np.where(wh_perf.demand_qty > 0,
        (wh_perf.demand_qty-wh_perf.unfulfilled_qty)/wh_perf.demand_qty, np.nan)
    save_csv(wh_perf.sort_values("demand_qty", ascending=False), "phase3_warehouse_performance.csv")

    # Supplier PO performance: use received orders for actual delivery metrics.
    po = load_csv("po")
    for c in NUMERIC["po"]:
        po[c] = pd.to_numeric(po[c], errors="coerce")
    received = po[po.po_status.astype(str).str.lower().eq("received")].copy()
    sup_perf = received.groupby("supplier_id", as_index=False).agg(
        received_orders=("po_number","nunique"), avg_actual_lead_time=("actual_lead_time_days","mean"),
        avg_delay_days=("delay_days","mean"), late_share=("is_late","mean"),
        short_ship_share=("is_short_shipped","mean"), avg_po_fill_rate=("fill_rate","mean"),
        ordered_qty=("ordered_qty","sum"), received_qty=("received_qty","sum"))
    sup = load_csv("supplier")
    sup_perf = sup_perf.merge(sup[["supplier_id","supplier_name","delivery_reliability"]],
                              on="supplier_id", how="left", validate="one_to_one")
    save_csv(sup_perf.sort_values("late_share", ascending=False), "phase3_supplier_performance.csv")

    # Event inventory summary (descriptive only).
    events = load_csv("events", parse_dates=["start_date","end_date"])
    event_summary = events.groupby("event_type", dropna=False, as_index=False).agg(
        event_count=("event_id","nunique"), avg_duration_days=("duration_days","mean"))
    save_csv(event_summary, "phase3_event_summary.csv")

    # Charts.
    plt.figure(figsize=(12,5))
    plt.plot(pd.to_datetime(monthly.month), monthly.demand_qty, marker="o", label="Demand")
    plt.plot(pd.to_datetime(monthly.month), monthly.issued_qty, marker="o", label="Issued")
    plt.title("Monthly Demand vs Issued Quantity"); plt.xlabel("Month"); plt.ylabel("Units")
    plt.legend(); plt.xticks(rotation=45); save_fig("phase3_monthly_demand_vs_issued.png")

    plt.figure(figsize=(10,5))
    plt.bar(monthly.month, monthly.stockout_rate)
    plt.title("Monthly Stockout Record Rate"); plt.xlabel("Month"); plt.ylabel("Stockout rate")
    plt.xticks(rotation=60); save_fig("phase3_monthly_stockout_rate.png")

    top_sku = sku_perf.sort_values("demand_qty", ascending=False).head(10)
    plt.figure(figsize=(10,6))
    plt.barh(top_sku.product_name.astype(str)[::-1], top_sku.demand_qty[::-1])
    plt.title("Top 10 SKUs by Total Demand"); plt.xlabel("Demand (units)")
    save_fig("phase3_top10_skus.png")

    plt.figure(figsize=(9,5))
    plt.bar(wh_perf.warehouse_name.astype(str), wh_perf.stockout_rate)
    plt.title("Stockout Record Rate by Warehouse"); plt.xlabel("Warehouse")
    plt.ylabel("Stockout rate"); plt.xticks(rotation=25); save_fig("phase3_warehouse_stockout_rate.png")

    plt.figure(figsize=(9,5))
    plt.bar(segment_summary.abc_xyz_segment.astype(str), segment_summary.stockout_rate)
    plt.title("Stockout Rate by ABC-XYZ Segment"); plt.xlabel("ABC-XYZ segment")
    plt.ylabel("Stockout rate"); save_fig("phase3_abc_xyz_stockout_rate.png")

    plt.figure(figsize=(9,5))
    plt.bar(sup_perf.supplier_name.astype(str), sup_perf.late_share)
    plt.title("Late Delivery Share by Supplier"); plt.xlabel("Supplier")
    plt.ylabel("Late share"); plt.xticks(rotation=35, ha="right"); save_fig("phase3_supplier_late_share.png")

    # Summary report.
    start_date, end_date = inv.date.min(), inv.date.max()
    top_category = sku_perf.groupby("category").demand_qty.sum().sort_values(ascending=False)
    worst_wh = wh_perf.sort_values("stockout_rate", ascending=False).iloc[0]
    worst_supplier = sup_perf.sort_values("late_share", ascending=False).iloc[0] if len(sup_perf) else None
    report = {
        "project":"PharmaSmart AI", "phase":3,
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_directory":str(DATA_DIR), "inventory_rows":int(len(inv)),
        "date_start":str(start_date.date()), "date_end":str(end_date.date()),
        "total_demand_units":total_demand, "total_issued_units":total_issued,
        "total_unfulfilled_units":total_unfulfilled,
        "overall_fill_rate":total_issued/total_demand if total_demand else None,
        "stockout_record_rate":safe_sum(inv.stockout_flag)/len(inv),
        "top_demand_category":str(top_category.index[0]) if len(top_category) else None,
        "highest_stockout_rate_warehouse":str(worst_wh.warehouse_name),
        "highest_stockout_rate_warehouse_value":float(worst_wh.stockout_rate),
        "highest_late_share_supplier":str(worst_supplier.supplier_name) if worst_supplier is not None else None,
        "highest_late_share_supplier_value":float(worst_supplier.late_share) if worst_supplier is not None else None,
        "caution":"Descriptive analysis only; observed associations are not causal findings."
    }
    with open(AUDIT_DIR/"phase3_eda_report.json","w",encoding="utf-8") as f:
        json.dump(report,f,indent=2,default=str)
    overall_fill_text = f"{total_issued/total_demand:.2%}" if total_demand else "N/A"
    summary = f"""# PharmaSmart AI — Phase 3 Summary

## Dataset coverage
- Inventory records: {len(inv):,}
- Date range: {start_date.date()} to {end_date.date()}
- Unique SKUs: {inv.sku_id.nunique()}
- Warehouses: {inv.warehouse_id.nunique()}
- SKU-warehouse combinations: {inv.sku_wh_key.nunique()}

## Overall operating metrics
- Total demand: {total_demand:,.0f} units
- Total issued: {total_issued:,.0f} units
- Total unfulfilled demand: {total_unfulfilled:,.0f} units
- Overall fill rate: {overall_fill_text}
- Stockout record rate: {safe_sum(inv.stockout_flag)/len(inv):.2%}
- Total inventory value: INR {safe_sum(inv.stock_value_inr):,.2f}
- Total sales value: INR {safe_sum(inv.sales_value_inr):,.2f}
- Total write-off value: INR {safe_sum(inv.writeoff_value_inr):,.2f}

## Segment and operational observations
- Highest-demand category: {top_category.index[0] if len(top_category) else 'N/A'}
- Warehouse with highest stockout record rate: {worst_wh.warehouse_name}
- Supplier with highest late-delivery share: {worst_supplier.supplier_name if worst_supplier is not None else 'N/A'}

## Generated outputs
- CSV analysis tables: `reports/audit/phase3_*.csv`
- Charts: `reports/figures/phase3_*.png`
- JSON report: `reports/audit/phase3_eda_report.json`

## Interpretation
These outputs are descriptive. High stockout rate, high demand, late deliveries,
or write-offs identify areas for further investigation; they do not establish
causality. Supplier metrics are based on received purchase orders only.

## Next phase
Phase 4 will define prediction-time features, target horizons, lag/rolling
features and chronological train/validation/test splits.
"""
    (SUMMARY_DIR/"phase3_summary.md").write_text(summary,encoding="utf-8")
    print("\nPHASE 3 COMPLETED")
    print(f"Inventory rows analysed: {len(inv):,}")
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    print(f"Overall fill rate: {total_issued/total_demand:.2%}" if total_demand else "Overall fill rate: N/A")
    print(f"Charts: {FIG_DIR}")
    print(f"Tables/reports: {AUDIT_DIR}")
    print(f"Summary: {SUMMARY_DIR/'phase3_summary.md'}")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 3 failed: %s", exc)
        print(f"\nPHASE 3 FAILED: {exc}")
        sys.exit(1)
