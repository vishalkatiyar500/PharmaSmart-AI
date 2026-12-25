# PharmaSmart AI — Phase 3 Summary

## Dataset coverage
- Inventory records: 219,300
- Date range: 2024-01-01 to 2025-12-31
- Unique SKUs: 60
- Warehouses: 5
- SKU-warehouse combinations: 300

## Overall operating metrics
- Total demand: 81,170,785 units
- Total issued: 79,782,818 units
- Total unfulfilled demand: 1,387,967 units
- Overall fill rate: 98.29%
- Stockout record rate: 1.37%
- Total inventory value: INR 26,662,262,694.44
- Total sales value: INR 1,289,493,075.73
- Total write-off value: INR 8,421,171.44

## Segment and operational observations
- Highest-demand category: Cardiovascular
- Warehouse with highest stockout record rate: Kolkata DC
- Supplier with highest late-delivery share: Apex Lifesciences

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
