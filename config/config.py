"""\
# PharmaSmart AI — Phase 1 configuration

## Objective
Centralise project paths, dataset names, reproducibility settings and modelling
contracts so every later phase uses the same definitions.

## Methodology
- Resolve paths relative to the project root (never the current terminal folder).
- Keep raw input files immutable; later phases write only to processed/output folders.
- Define prediction at the end of day T for outcomes on T+1.
- Use chronological date boundaries; exact cut-offs are set after Phase 2 validation.

## Expected outputs
A consistent configuration imported by all project scripts.

## Validation
Run `python src/phase1_setup.py`. The setup script checks the required raw files,
Python version, writable output folders and configuration consistency.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DATA_DIR = DATA_DIR / "model_data"
CONFIG_DIR = PROJECT_ROOT / "config"
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PHASE_SUMMARIES_DIR = REPORTS_DIR / "phase_summaries"
AUDIT_DIR = REPORTS_DIR / "audit"
APP_DIR = PROJECT_ROOT / "app"
LOGS_DIR = PROJECT_ROOT / "logs"

# Source files supplied for this project. Keep their names unchanged.
REQUIRED_RAW_FILES = (
    "data_dictionary.csv",
    "dim_calendar.csv",
    "dim_sku.csv",
    "dim_supplier.csv",
    "dim_warehouse.csv",
    "dim_sku_warehouse.csv",
    "fact_events.csv",
    "fact_inventory_daily.csv",
    "fact_purchase_orders.csv",
)

PROJECT_NAME = "PharmaSmart AI"
PROJECT_VERSION = "1.0.0"
RANDOM_STATE = 42
DATE_COLUMN = "date"
ENTITY_COLUMNS = ("sku_id", "warehouse_id")
PREDICTION_HORIZON_DAYS = 1
INITIAL_SPLIT = {"train": 0.70, "validation": 0.15, "test": 0.15}

TARGETS = {
    "next_day_stockout": {"column": "stockout_flag", "kind": "classification", "horizon_days": 1},
    "next_day_demand": {"column": "demand_qty", "kind": "regression", "horizon_days": 1},
    "next_day_unfulfilled_qty": {"column": "unfulfilled_qty", "kind": "regression", "horizon_days": 1},
}

# Supplier disruption has too few independent episodes for a defensible supervised
# classifier in this dataset. It is therefore a historical performance scorecard.
SUPPLIER_DISRUPTION_MODE = "historical_scorecard"
