# PharmaSmart AI — Phase 8 Final Audit

## Audit execution
- Generated (UTC): 2026-12-18T12:03:16.899976+00:00
- Checks executed: 89
- Passed: 74
- Warnings: 3
- Failed: 0
- Critical findings: 0
- High-severity findings: 3

## Model test results
- Stockout (RandomForest): PR-AUC 0.7141779509671509, ROC-AUC 0.9965810334496108, precision 0.6395348837209303, recall 0.8810068649885584.
- unfulfilled_demand (RandomForest): MAE 5.501977669665571, baseline MAE 12.9759612798574, R² 0.5025630152503842.
- next_day_demand (ExtraTrees): MAE 156.36015220792805, baseline MAE 353.58701129411764, R² 0.6748265150247688.

## Required interpretation and limitations
1. A clean structural audit is not a mathematical guarantee of zero leakage.
   Review every model feature against the prediction-time data availability
   and source data dictionary.
2. Strong test metrics, especially a very high ROC-AUC on a rare stockout
   target, require independent validation on genuinely new operational data.
3. The dataset is treated as simulated/synthetic for portfolio demonstration.
   Do not claim that these models have been validated in a real pharma supply
   chain or that they are clinically or operationally approved.
4. The current trained model set covers stockout classification, unfulfilled
   demand regression and next-day demand regression. Supplier disruption is
   represented only by descriptive supplier analytics, not a trained model.
5. The Streamlit interface uses historical feature snapshots and is not
   connected to a live ERP, warehouse management system or supplier feed.
6. Predictions are decision-support estimates, not automatic purchase orders
   or replenishment instructions.

## Portfolio positioning
Describe PharmaSmart AI as an end-to-end pharmaceutical inventory analytics
and machine-learning prototype. Emphasize the data-quality workflow,
chronological validation, three ML prediction tasks, test-set evaluation,
and interactive Streamlit dashboard. Disclose that the data is simulated and
that production deployment would require real historical data, operational
integration, monitoring, governance and user acceptance testing.

## Output files
- `reports/audit/phase8_final_audit.csv`
- `reports/audit/phase8_final_audit.json`
- `reports/phase_summaries/phase8_final_summary.md`
