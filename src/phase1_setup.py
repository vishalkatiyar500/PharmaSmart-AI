"""\
# PharmaSmart AI — Phase 1: Project Setup and Data Contract

## Objective
Create a reproducible project structure and establish the project-wide data and
prediction contracts before any data transformation or modelling begins.

## Methodology
1. Resolve all folders relative to this script, not the terminal working directory.
2. Create the standard raw, processed, modelling, model, report and application folders.
3. Validate the initial chronological split ratios and prediction horizon.
4. Check that all nine supplied source CSV files are present in `data/raw`.
5. Write a machine-readable setup report and a human-readable Phase 1 summary.

## Expected outputs
- `reports/audit/phase1_setup_report.json`
- `reports/phase_summaries/phase1_summary.md`
- Standard project folders.

## Validation
Run from the project root: `python src/phase1_setup.py`.
The script exits with a clear error if source files are missing or the configuration
contract is invalid. It does not modify or overwrite raw source files.

## Important
The 70/15/15 split is an initial chronological allocation. Phase 2/4 will confirm
actual date boundaries and whether class/event counts require adjustment. The model
prediction point is end-of-day T; targets are measured on T+1.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    PROJECT_NAME, PROJECT_VERSION, REQUIRED_RAW_FILES, INITIAL_SPLIT,
    PREDICTION_HORIZON_DAYS, TARGETS, SUPPLIER_DISRUPTION_MODE,
    RAW_DIR, REPORTS_DIR, AUDIT_DIR, PHASE_SUMMARIES_DIR,
)
from src.common.paths import ensure_project_directories  # noqa: E402
from src.common.validation import validate_split_ratios, validate_required_files  # noqa: E402


def main() -> int:
    print("=" * 72)
    print(f"{PROJECT_NAME} | Phase 1 — Project Setup")
    print("=" * 72)

    ensure_project_directories()
    validate_split_ratios(INITIAL_SPLIT)
    if PREDICTION_HORIZON_DAYS != 1:
        raise ValueError("This project contract currently requires a one-day prediction horizon.")

    present, missing = validate_required_files(RAW_DIR, REQUIRED_RAW_FILES)
    report = {
        "project": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "project_root": str(PROJECT_ROOT),
        "raw_directory": str(RAW_DIR),
        "required_raw_files": list(REQUIRED_RAW_FILES),
        "present_raw_files": present,
        "missing_raw_files": missing,
        "initial_chronological_split": INITIAL_SPLIT,
        "prediction_contract": "Features available through end of day T predict outcomes on T+1.",
        "prediction_horizon_days": PREDICTION_HORIZON_DAYS,
        "targets": TARGETS,
        "supplier_disruption_mode": SUPPLIER_DISRUPTION_MODE,
        "status": "READY_FOR_PHASE_2" if not missing else "WAITING_FOR_RAW_FILES",
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    report_path = AUDIT_DIR / "phase1_setup_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = [
        "# PharmaSmart AI — Phase 1 Summary", "",
        f"**Status:** {report['status']}", "",
        "## Project contract", 
        "- Prediction time: end of day T.",
        "- Prediction horizon: next calendar day (T+1).",
        "- Initial split: 70% train / 15% validation / 15% test, chronologically.",
        "- Supplier disruption: historical scorecard; no supervised classifier is claimed.",
        "", "## Raw source files", 
        f"- Present: {len(present)} / {len(REQUIRED_RAW_FILES)}",
        f"- Missing: {len(missing)}",
    ]
    if present:
        summary += [f"- `{name}`" for name in present]
    if missing:
        summary += ["", "### Action required", "Copy these source CSV files into `data/raw/`:"]
        summary += [f"- `{name}`" for name in missing]
    summary += ["", "## Validation", "- Project directories created.",
                "- Split ratios validated.", "- Prediction horizon validated.",
                "- Raw inputs checked without modification.", ""]
    summary_path = PHASE_SUMMARIES_DIR / "phase1_summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw files present: {len(present)}/{len(REQUIRED_RAW_FILES)}")
    if missing:
        print("Missing source files:")
        for name in missing:
            print(f"  - {name}")
        print("Copy the nine supplied CSV files into data/raw/ and rerun this script.")
        return 2

    print("Phase 1 checks passed. Project is ready for Phase 2.")
    print(f"Setup report: {report_path}")
    print(f"Phase summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
