# PharmaSmart AI — Phase 6 Summary

## Independent test evaluation
The frozen Phase 5 model pipelines were evaluated on the untouched chronological
test datasets. No models were refitted, and no thresholds or hyperparameters
were tuned on test data.

## Results
- **Stockout (RandomForest)**: PR-AUC 0.7142, ROC-AUC 0.9966, precision 0.6395, recall 0.8810, F1 0.7411; threshold 0.8415.
- **unfulfilled_demand (RandomForest)**: MAE 5.5020, RMSE 61.1149, R² 0.5026; baseline MAE 12.9760.
- **next_day_demand (ExtraTrees)**: MAE 156.3602, RMSE 300.8205, R² 0.6748; baseline MAE 353.5870.

## Outputs
- `reports/audit/phase6_test_metrics.csv`
- `reports/audit/phase6_evaluation_report.json`
- `reports/audit/phase6_confusion_matrix_stockout.csv`
- `reports/audit/phase6_feature_importance_*.csv`
- `reports/figures/phase6_*.png`
- `reports/predictions/phase6_*_test_predictions.csv`

## Interpretation
Compare each regression model's MAE with the training-mean baseline. A model
that does not improve on its baseline requires reconsideration. For stockout,
interpret precision and recall together with PR-AUC and the confusion matrix;
accuracy alone is insufficient for an imbalanced target.

Feature importance is descriptive, not causal. These results concern the
provided simulated dataset and are not proof of production readiness.

## Next phase
Phase 7 packages the selected models into a user-facing application, subject
to the limitations and findings documented by this evaluation.
