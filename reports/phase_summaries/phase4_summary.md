# PharmaSmart AI — Phase 4 Summary

## Prediction contract
End-of-day date T features predict the same SKU-warehouse outcome on T+1.
Every exported row has an exact one-calendar-day target horizon.

## Dataset construction
- Feature rows before task-specific target filtering: 219,000
- Non-consecutive next observations excluded: 0
- Non-daily intervals found in source series: 0
- Predictor count per task: 65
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
