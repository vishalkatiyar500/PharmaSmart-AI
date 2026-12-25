# PharmaSmart AI — Phase 1 delivery

## Folder placement
Copy the contents of this Phase 1 package into your main `PharmaSmart_AI` project folder.

## Add the source data
Copy these nine CSV files into `data/raw/` without renaming them:

- `data_dictionary.csv`
- `dim_calendar.csv`
- `dim_sku.csv`
- `dim_supplier.csv`
- `dim_warehouse.csv`
- `dim_sku_warehouse.csv`
- `fact_events.csv`
- `fact_inventory_daily.csv`
- `fact_purchase_orders.csv`

Keep `data/raw/` as the immutable original data location.

## Install dependencies
Open the VS Code terminal in the project root and run:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Phase 1

```bash
python src/phase1_setup.py
```

Expected result: `Phase 1 checks passed. Project is ready for Phase 2.`

The script creates a JSON audit report and Markdown summary under `reports/`.

## Prediction contract
All three supervised tasks predict the next calendar day's outcome using information
available through the end of the current day. The initial 70/15/15 split is chronological;
Phase 2/4 will verify the actual boundaries and class/event counts. Supplier disruption
is handled as a historical scorecard because the supplied data has too few independent
disruption episodes for a defensible supervised classifier.
