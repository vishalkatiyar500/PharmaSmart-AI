PharmaSmart AI
Machine Learning-Based Pharmaceutical Inventory Analytics and Optimization
1. Project Overview
PharmaSmart AI is a machine learning-based pharmaceutical inventory analytics project designed to support inventory planning and operational decision-making.
The project uses historical inventory data to analyse stock levels, demand patterns, stockout events, and unfulfilled demand. It applies machine learning classification and regression models to estimate next-day inventory-related outcomes.
The project also includes an interactive Streamlit dashboard for exploring inventory performance, reviewing predictions, and understanding model results.
Important: The dataset used in this project is synthetic/simulated data. The results are intended for academic and portfolio demonstration, not as validated performance in a real pharmaceutical company.
2. Project Objectives

Analyse pharmaceutical inventory and demand patterns.
Identify inventory quality issues and missing data.
Explore stockout trends across SKUs and warehouses.
Engineer time-based features for next-day predictions.
Build classification and regression models.
Evaluate models using an untouched chronological test dataset.
Present results through an interactive dashboard.
Conduct a final project audit.

3. Machine Learning Tasks
The project includes three prediction tasks:



Task
Problem type
Target




Stockout prediction
Classification
Next-day stockout


Unfulfilled demand prediction
Regression
Next-day unfulfilled quantity


Demand forecasting
Regression
Next-day demand quantity



Selected models

Random Forest Classifier – Stockout prediction
Random Forest Regressor – Unfulfilled demand prediction
Extra Trees Regressor – Next-day demand forecasting

4. Project Architecture
PharmaSmart_AI/
│
├── app/
│   └── app.py
│
├── config/
│   └── config.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── model_data/
│
├── models/
│   └── phase5/
│
├── reports/
│   ├── audit/
│   ├── figures/
│   ├── phase_summaries/
│   └── predictions/
│
├── src/
│   ├── common/
│   │   ├── paths.py
│   │   └── validation.py
│   │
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

Phase 7 is implemented through the Streamlit application in app/app.py.
5. Project Workflow



Phase
Description




Phase 1
Project setup and source validation


Phase 2
Data quality assessment and preprocessing


Phase 3
Exploratory data analysis


Phase 4
Feature engineering and chronological dataset splitting


Phase 5
Model training and validation


Phase 6
Final model evaluation on test data


Phase 7
Interactive Streamlit dashboard


Phase 8
Final project audit



6. Prediction Methodology
The prediction framework follows a one-day-ahead forecasting approach:
Information available at the end of day T → Prediction for day T+1
The dataset is divided chronologically into:

Training: 70%
Validation: 15%
Testing: 15%

The test dataset is kept separate during model training and model selection.
7. Model Performance
The following results were obtained on the chronological test dataset.



Prediction task
Model
Evaluation metric
Result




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



These are results from the project's synthetic dataset and should not be interpreted as real-world pharmaceutical inventory performance.
8. Streamlit Dashboard
The project includes an interactive dashboard with seven modules:

Executive Overview
Stockout Risk
Unfulfilled Demand
Next-day Demand Forecast
SKU and Warehouse Analytics
Supplier Scorecard
Model Performance

The dashboard uses the project's saved models, historical feature data, and evaluation results.
9. Technology Stack

Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Streamlit
Joblib
Git and GitHub

See requirements.txt for the project's Python dependencies.
10. Installation and Setup
Step 1: Clone the repository
git clone https://github.com/vishalkatiyar500/PharmaSmart-AI.git

Step 2: Open the project directory
cd PharmaSmart-AI

Step 3: Create a virtual environment
python -m venv venv

Step 4: Activate the environment
Windows PowerShell:
.\venv\Scripts\Activate.ps1

Step 5: Install dependencies
pip install -r requirements.txt

Step 6: Run the Streamlit dashboard
streamlit run app/app.py

The application should open in your browser at:
http://localhost:8501

Note: The dashboard also requires the project's expected data and trained model files. If these are not included in the repository, the corresponding preparation and training scripts must be run first.
11. Limitations

The project uses synthetic/simulated data rather than actual pharmaceutical company data.
Model performance has not been validated in a live pharmaceutical supply chain.
The dashboard is not connected to a live ERP, warehouse management system, or supplier feed.
Predictions are decision-support estimates, not automatic purchase orders.
Some features flagged during the final audit require confirmation of their real-world availability at prediction time.
The final audit is a structural and statistical review; it does not prove the absence of every possible form of temporal leakage.

12. Future Improvements

Integrate real-time inventory and warehouse data.
Improve demand forecasting with additional time-series methods.
Introduce explainable AI for prediction interpretation.
Add automated inventory replenishment recommendations.
Develop supplier-risk prediction using suitable historical data.
Deploy the application to a cloud platform.
Validate the models on real operational data.

13. Final Summary
PharmaSmart AI demonstrates an end-to-end machine learning workflow for pharmaceutical inventory analytics. It combines data quality assessment, exploratory analysis, feature engineering, classification, regression, model evaluation, dashboard development, and final auditing.
The project demonstrates the practical application of Python, machine learning, and business analytics to inventory-management problems.
Project status: Suitable for portfolio demonstration. Not approved for production deployment without further validation.

Dataset source: https://github.com/chandanc5525/pharma-inventory-optimizationPharmaceutical
Author: VISHAL KATIYAR
Project: PharmaSmart AI

