# PharmaSmart AI — Phase 1 Summary

**Status:** READY_FOR_PHASE_2

## Project contract
- Prediction time: end of day T.
- Prediction horizon: next calendar day (T+1).
- Initial split: 70% train / 15% validation / 15% test, chronologically.
- Supplier disruption: historical scorecard; no supervised classifier is claimed.

## Raw source files
- Present: 9 / 9
- Missing: 0
- `data_dictionary.csv`
- `dim_calendar.csv`
- `dim_sku.csv`
- `dim_supplier.csv`
- `dim_warehouse.csv`
- `dim_sku_warehouse.csv`
- `fact_events.csv`
- `fact_inventory_daily.csv`
- `fact_purchase_orders.csv`

## Validation
- Project directories created.
- Split ratios validated.
- Prediction horizon validated.
- Raw inputs checked without modification.
