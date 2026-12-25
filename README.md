PharmaSmart AI 💊
Machine Learning-Based Pharmaceutical Inventory Analytics and Optimization

  An end-to-end machine learning project for pharmaceutical inventory analytics, stockout prediction, and demand forecasting.


  
  
  
  


1. Project Overview
PharmaSmart AI is a machine learning-based pharmaceutical inventory analytics system designed to support inventory planning and operational decision-making.
The project analyses historical inventory data to identify stockout patterns, understand demand behaviour, evaluate warehouse performance, and estimate future inventory requirements.
It combines data analytics, feature engineering, machine learning classification and regression, and an interactive Streamlit dashboard.
Project objective: Demonstrate how machine learning can support pharmaceutical inventory management through data-driven insights and next-day predictions.

Dataset disclaimer: This project uses synthetic/simulated pharmaceutical inventory data. Model results are for academic and portfolio demonstration and have not been validated on real pharmaceutical company operations.

2. Business Problems Addressed
Pharmaceutical inventory management involves several operational challenges:

Stockouts that can affect product availability.
Unfulfilled demand and inventory shortages.
Uncertain demand patterns across products and warehouses.
Differences in inventory performance across suppliers and locations.
Difficulty identifying potential inventory risks in advance.

PharmaSmart AI explores how historical inventory information and machine learning can help analyse these challenges.
3. Project Objectives

Perform data quality assessment and exploratory data analysis.
Identify demand, inventory, and stockout patterns.
Engineer historical and time-based predictive features.
Develop classification and regression models.
Evaluate models using chronological test data.
Build an interactive inventory analytics dashboard.
Audit the project for structural and potential data leakage issues.

4. Machine Learning Models
The project contains three prediction tasks.



Prediction task
ML approach
Selected model




Next-day stockout prediction
Classification
Random Forest


Next-day unfulfilled demand
Regression
Random Forest


Next-day demand forecasting
Regression
Extra Trees



Prediction methodology
The prediction framework uses information available at the end of day T to estimate outcomes for the next calendar day.
End-of-day information (T) → Next-day prediction (T+1)
The data is split chronologically:

Training: 70%
Validation: 15%
Testing: 15%

The test dataset is kept separate during model training and model selection.
5. Model Performance
The following results were obtained on the chronological test dataset.



Task
Model
Metric
Test result




Stockout prediction
Random Forest
PR-AUC
0.7142


Stockout prediction
Random Forest
Recall
88.10%


Unfulfilled demand
Random Forest
MAE
5.502 units


Unfulfilled demand
Random Forest
R²
0.5026


Next-day demand
Extra Trees
MAE
156.36 units


Next-day demand
Extra Trees
R²
0.6748



Interpretation: The stockout classifier achieved 88.10% recall on the test data. The regression models achieved positive R² values, indicating that they explain a portion of the variation in their respective targets.
These results describe performance on synthetic data, not validated real-world pharmaceutical operations.
6. Interactive Streamlit Dashboard
The project includes seven dashboard modules:

Executive Overview – Inventory performance and key indicators.
Stockout Risk – Estimated next-day stockout risk.
Unfulfilled Demand – Predicted unfulfilled demand quantities.
Next-day Demand Forecast – Estimated next-day demand.
SKU & Warehouse Analytics – Product and warehouse-level analysis.
Supplier Scorecard – Descriptive supplier performance analysis.
Model Performance – Model metrics and evaluation visualizations.

The dashboard uses saved model artifacts, historical feature snapshots, and evaluation results. It is not connected to a live ERP, WMS, or supplier data feed.
7. Project Workflow



Phase
Implementation




Phase 1
Project setup and source validation


Phase 2
Data quality assessment


Phase 3
Exploratory data analysis


Phase 4
Feature engineering and chronological splitting


Phase 5
Model training and validation


Phase 6
Final model evaluation


Phase 7
Streamlit dashboard


Phase 8
Final project audit



8. Technology Stack

Programming: Python
Data processing: Pandas, NumPy
Machine learning: Scikit-learn
Visualization: Matplotlib, Seaborn
Dashboard: Streamlit
Model serialization: Joblib
Development: VS Code
Version control: Git and GitHub

9. Repository Structure
PharmaSmart_AI/
│
├── app/
│   └── app.py
│
├── config/
│   └── config.py
│
├── data/
│   └── raw/                 # Downloaded source data (not committed)
│
├── models/
│   └── phase5/              # Saved trained models
│
├── reports/
│   ├── audit/
│   ├── figures/
│   └── phase_summaries/
│
├── src/
│   ├── common/
│   ├── phase1_setup.py
│   ├── phase2_data_quality.py
│   ├── phase3_eda.py
│   ├── phase4_feature_engineering.py
│   ├── phase5_model_training.py
│   ├── phase6_model_evaluation.py
│   └── phase8_final_audit.py
│
├── README.md
├── README_PHASE1.md
├── requirements.txt
└── .gitignore

Phase 7 is implemented through app/app.py.
10. Installation and Execution
Step 1: Clone the repository
git clone https://github.com/vishalkatiyar500/PharmaSmart-AI.git
cd PharmaSmart-AI

Step 2: Create a virtual environment
python -m venv venv

Activate it on Windows PowerShell:
.\venv\Scripts\Activate.ps1

Step 3: Install dependencies
pip install -r requirements.txt

Step 4: Obtain the source dataset
Download the synthetic dataset from:
Pharmaceutical Inventory Optimization – Source Repository
Place the nine required source CSV files in:
data/raw/

The source files must retain the filenames expected by the Phase 1 setup script.
Step 5: Execute the data preparation phases
Run the following commands from the project root:
python src/phase1_setup.py
python src/phase2_data_quality.py
python src/phase3_eda.py
python src/phase4_feature_engineering.py

These steps prepare the processed data, analytical outputs, and model feature datasets.
Step 6: Launch the dashboard
The repository includes the saved Phase 5 models. After generating the feature datasets required by the application, launch:
streamlit run app/app.py

Open the local application:
http://localhost:8501

Optional: Reproduce model training and evaluation
To retrain the models and regenerate their evaluation outputs, run:
python src/phase5_model_training.py
python src/phase6_model_evaluation.py
python src/phase8_final_audit.py

Note: Retraining can overwrite existing model artifacts and reports. The dashboard's normal execution does not require retraining if the included models and generated input data are available.
11. Project Audit
A final structural and statistical audit was conducted.



Audit measure
Result




Total checks
89


Passed
74


Warnings
3


Failed
0


Critical findings
0



The audit also identified three high-severity potential feature-timing concerns that require verification against real operational data availability.
The audit is not proof that every possible form of temporal leakage has been eliminated.
12. Limitations

The project uses synthetic inventory data.
Results have not been validated using real pharmaceutical company data.
The dashboard does not use live ERP or warehouse feeds.
Predictions are decision-support estimates, not automatic purchasing decisions.
Supplier analysis is descriptive; supplier disruption is not a separately trained prediction model.
Potential feature-timing concerns require further investigation before operational use.

13. Future Scope

Integration with real pharmaceutical inventory systems.
More advanced time-series forecasting methods.
Explainable AI for prediction interpretation.
Inventory replenishment recommendation engine.
More comprehensive supplier-risk analytics.
Cloud deployment and automated monitoring.
Validation using real operational datasets.

14. Final Summary
PharmaSmart AI demonstrates an end-to-end machine learning workflow for pharmaceutical inventory analytics, combining data preparation, exploratory analysis, feature engineering, classification, regression, evaluation, dashboard development, and final auditing.
It demonstrates the practical application of Python, machine learning, and business analytics to pharmaceutical inventory management.
Project status: Portfolio demonstration. Not approved for production deployment without further validation.

Author: Vishal Katiyar
GitHub: vishalkatiyar500
Repository: PharmaSmart AI
