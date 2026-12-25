# PharmaSmart AI — Phase 5 Summary

## Training protocol
- Training and validation datasets were used.
- Independent test datasets were not opened or evaluated.
- Preprocessing (imputation and one-hot encoding) was fitted inside each pipeline
  using training data only.
- Model selection used validation PR-AUC for stockout and validation MAE for
  regression tasks.
- Stockout decision threshold was selected using validation F1 over an expanded 0.01–0.99 grid plus validation-probability quantiles.
- Tree ensembles are bounded for CPU and RAM usage.

## Selected candidates
- **stockout**: RandomForest selected by validation PR-AUC (validation score: 0.71346; features: 65).
- **unfulfilled_demand**: RandomForest selected by validation MAE (validation score: 4.50507; features: 65).
- **next_day_demand**: ExtraTrees selected by validation MAE (validation score: 154.34698; features: 65).

## Candidate comparison
See `reports/audit/phase5_model_comparison.csv` for candidate metrics and
training durations. Saved model pipelines include preprocessing and estimators.

## Artifacts
- `models/phase5/<task>/best_model.joblib`
- `models/phase5/<task>/model_metadata.json`
- `reports/audit/phase5_model_comparison.csv`
- `reports/audit/phase5_feature_schema.json`

## Interpretation
Stockout is highly imbalanced; PR-AUC, recall, precision and F1 are more
informative than accuracy alone. Regression model selection uses MAE, with RMSE
and R² also reported. Validation scores are not final test performance.

## Next phase
Phase 6 will evaluate the selected, frozen pipelines once on the untouched
chronological test sets and produce diagnostics.
