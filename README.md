💊 PharmaSmart AI
Machine Learning-Based Pharmaceutical Inventory Analytics & Optimization
An end-to-end machine learning project for stockout prediction, demand forecasting, and pharmaceutical inventory analytics.







📌 01. Project Overview
PharmaSmart AI is a machine learning-based inventory analytics solution designed to analyse pharmaceutical inventory patterns and support operational decision-making.
The system uses historical inventory data to:

Predict potential next-day stockouts.
Estimate unfulfilled demand.
Forecast next-day product demand.
Analyse SKU, warehouse, and supplier performance.
Present operational insights through an interactive dashboard.


Dataset: This project uses synthetic pharmaceutical inventory data. Results are intended for academic and portfolio demonstration and are not validated against real pharmaceutical company operations.


🎯 02. Business Problem
Pharmaceutical inventory operations face challenges such as:



Business challenge
Analytical approach




Unexpected stockouts
Classification


Unfulfilled customer demand
Regression


Demand uncertainty
Demand forecasting


Warehouse performance differences
Exploratory analytics


Supplier performance variation
Supplier scorecard



Objective: Demonstrate how data analytics and machine learning can support better inventory planning and risk identification.

🧠 03. Machine Learning Models
Three predictive tasks were developed.



Prediction task
Model type
Selected algorithm




Next-day stockout
Classification
Random Forest


Unfulfilled demand
Regression
Random Forest


Next-day demand
Regression
Extra Trees



Prediction framework
Historical information available at the end of day T is used to predict the corresponding outcome on the next calendar day.
Day T information → Day T+1 prediction
The dataset uses chronological splitting:

Training: 70%
Validation: 15%
Testing: 15%

The test set is kept separate from model training and model selection.

📊 04. Model Performance
Final evaluation results on the chronological test dataset:



Model
Evaluation metric
Result




Stockout – Random Forest
PR-AUC
0.7142


Stockout – Random Forest
Recall
88.10%


Unfulfilled Demand – Random Forest
MAE
5.50 units


Unfulfilled Demand – Random Forest
R²
0.5026


Demand Forecast – Extra Trees
MAE
156.36 units


Demand Forecast – Extra Trees
R²
0.6748



These are results on synthetic test data and should not be interpreted as real-world operational performance.

🖥️ 05. Interactive Dashboard
The Streamlit application contains seven analytical modules:

Executive Overview
Stockout Risk
Unfulfilled Demand
Next-day Demand Forecast
SKU & Warehouse Analytics
Supplier Scorecard
Model Performance

Dashboard Preview




Executive Overview
Stockout Risk












Demand Forecast
Model Performance










⚙️ 06. Technology Stack



Category
Technologies




Programming
Python


Data processing
Pandas, NumPy


Machine learning
Scikit-learn


Visualization
Matplotlib, Seaborn


Dashboard
Streamlit


Model storage
Joblib


Development
VS Code


Version control
Git, GitHub




🏗️ 07. Project Architecture
PharmaSmart_AI/
│
├── app/
│   └── app.py
│
├── config/
│   └── config.py
│
├── data/
│   └── raw/
│
├── models/
│   └── phase5/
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
├── requirements.txt
└── .gitignore

Phase 7 is implemented through app/app.py.

🔄 08. Project Development Workflow



Phase
Description




01
Project setup and source validation


02
Data quality assessment


03
Exploratory data analysis


04
Feature engineering and chronological splitting


05
Model training and validation


06
Final model evaluation


07
Interactive Streamlit dashboard


08
Final project audit




🚀 09. Installation & Execution
1. Clone the repository
git clone https://github.com/vishalkatiyar500/PharmaSmart-AI.git
cd PharmaSmart-AI

2. Create a virtual environment
python -m venv venv

3. Activate the environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

4. Install dependencies
pip install -r requirements.txt

5. Prepare the dataset
Download the source dataset:
Pharmaceutical Inventory Optimization
Place the required nine source CSV files inside:
data/raw/

6. Run the dashboard
After the required feature datasets and saved models are available:
streamlit run app/app.py

Open http://localhost:8501 in your browser.
To reproduce model training, evaluation and auditing, run:
python src/phase5_model_training.py
python src/phase6_model_evaluation.py
python src/phase8_final_audit.py


🔍 10. Project Audit
A final structural and statistical audit was conducted.



Audit result
Count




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



Three high-severity potential feature-timing concerns were also identified. These require verification against real operational data availability.
The audit does not establish production readiness or prove that every possible form of temporal leakage has been eliminated.

⚠️ 11. Limitations

Uses synthetic inventory data.
No validation against real pharmaceutical company operations.
No live ERP, WMS, or supplier integration.
Predictions are decision-support estimates, not automatic purchasing decisions.
Supplier analysis is descriptive rather than a separately trained disruption prediction model.


🔮 12. Future Enhancements

Real-time inventory system integration.
Advanced time-series forecasting.
Explainable AI using SHAP.
Inventory replenishment recommendations.
Enhanced supplier risk analytics.
Cloud deployment and model monitoring.


👨‍💻 Author
Vishal Katiyar
MBA – Business Analytics
GitHub Profile
PharmaSmart AI Repository


  PharmaSmart AI | Turning Inventory Data into Predictive Insights

