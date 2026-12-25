<div align="center">

# 💊 PharmaSmart AI

**Machine Learning-Based Pharmaceutical Inventory Analytics & Optimization**

Stockout prediction · Demand forecasting · Inventory analytics

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit&logoColor=white)
![Git](https://img.shields.io/badge/Version_Control-Git-black?logo=git&logoColor=white)

</div>

---

## 📌 Overview

PharmaSmart AI analyses historical pharmaceutical inventory data to support operational decisions. It can:

- Predict next-day stockouts
- Estimate unfulfilled demand
- Forecast next-day product demand
- Analyse SKU, warehouse and supplier performance
- Present insights in an interactive dashboard

> [!NOTE]
> This project uses **synthetic data** for academic and portfolio demonstration. Results are not validated against real pharmaceutical operations.


## 🏗️ System Architecture

The PharmaSmart AI workflow follows an end-to-end machine learning pipeline, from raw inventory data to predictive insights and an interactive dashboard.

```mermaid
flowchart TD
    A["Raw Pharmaceutical Inventory Data<br/>9 CSV source files"] --> B["Phase 1: Project Setup<br/>Environment & source validation"]

    B --> C["Phase 2: Data Quality Assessment<br/>Schema, missing values, duplicates & anomalies"]

    C --> D["Phase 3: Exploratory Data Analysis<br/>Inventory, demand, stockouts & supplier analysis"]

    D --> E["Phase 4: Feature Engineering<br/>Lag features, rolling features & chronological split"]

    E --> F["Phase 5: Model Training & Validation"]

    F --> G1["Stockout Classification<br/>Random Forest"]
    F --> G2["Unfulfilled Demand Regression<br/>Random Forest"]
    F --> G3["Next-Day Demand Regression<br/>Extra Trees"]

    G1 --> H["Phase 6: Final Model Evaluation<br/>Untouched chronological test data"]
    G2 --> H
    G3 --> H

    H --> I["Saved Models & Evaluation Reports"]

    I --> J["Phase 7: Streamlit Dashboard<br/>Interactive inventory analytics"]

    J --> K["Decision-Support Insights<br/>Stockout risk & demand forecasts"]

    L["Phase 8: Final Project Audit<br/>Structural, data & model checks"] -.-> B
    L -.-> E
    L -.-> I
    L -.-> J

    style A fill:#DCEBFF,stroke:#2563EB,color:#172554
    style J fill:#D1FAE5,stroke:#059669,color:#064E3B
    style K fill:#FEF3C7,stroke:#D97706,color:#78350F
    style L fill:#F3E8FF,stroke:#9333EA,color:#581C87
```


## 🎯 Business Problem

| Challenge | Analytical approach |
|---|---|
| Unexpected stockouts | Classification |
| Unfulfilled customer demand | Regression |
| Demand uncertainty | Demand forecasting |
| Warehouse performance differences | Exploratory analytics |
| Supplier performance variation | Supplier scorecard |

## 🧠 Models

Information available at the end of day **T** is used to predict outcomes for day **T+1**.

| Task | Type | Algorithm |
|---|---|---|
| Next-day stockout | Classification | Random Forest |
| Unfulfilled demand | Regression | Random Forest |
| Next-day demand | Regression | Extra Trees |

**Chronological split:** 70% training · 15% validation · 15% testing. The test set is excluded from training and model selection.

## 📊 Performance (Test Set)

| Model | Metric | Result |
|---|---|---|
| Stockout (Random Forest) | PR-AUC | 0.7142 |
| Stockout (Random Forest) | Recall | 88.10% |
| Unfulfilled demand (Random Forest) | MAE | 5.50 units |
| Unfulfilled demand (Random Forest) | R² | 0.5026 |
| Demand forecast (Extra Trees) | MAE | 156.36 units |
| Demand forecast (Extra Trees) | R² | 0.6748 |

## 🖥️ Dashboard

The Streamlit app has seven modules:

1. Executive Overview
2. Stockout Risk
3. Unfulfilled Demand
4. Next-Day Demand Forecast
5. SKU & Warehouse Analytics
6. Supplier Scorecard
7. Model Performance

<!--
Remove these comment markers after adding screenshots to docs/images/

| Executive Overview | Stockout Risk |
|---|---|
| ![Executive Overview](docs/images/executive_overview.png) | ![Stockout Risk](docs/images/stockout_risk.png) |

| Demand Forecast | Model Performance |
|---|---|
| ![Demand Forecast](docs/images/demand_forecast.png) | ![Model Performance](docs/images/model_performance.png) |
-->

## ⚙️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model storage | Joblib |
| Development | VS Code, Git, GitHub |

## 🏗️ Project Structure

```text
PharmaSmart_AI/
├── app/
│   └── app.py                  # Phase 7: dashboard
├── config/
│   └── config.py
├── data/
│   └── raw/
├── models/
│   └── phase5/
├── reports/
│   ├── audit/
│   ├── figures/
│   └── phase_summaries/
├── src/
│   ├── common/
│   ├── phase1_setup.py
│   ├── phase2_data_quality.py
│   ├── phase3_eda.py
│   ├── phase4_feature_engineering.py
│   ├── phase5_model_training.py
│   ├── phase6_model_evaluation.py
│   └── phase8_final_audit.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 🔄 Workflow

| Phase | Description |
|---|---|
| 01 | Project setup and source validation |
| 02 | Data quality assessment |
| 03 | Exploratory data analysis |
| 04 | Feature engineering and chronological splitting |
| 05 | Model training and validation |
| 06 | Final model evaluation |
| 07 | Interactive Streamlit dashboard |
| 08 | Final project audit |

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/vishalkatiyar500/PharmaSmart-AI.git
cd PharmaSmart-AI
```

**2. Create and activate a virtual environment** (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add the dataset**

Download it from [Pharmaceutical Inventory Optimization](https://github.com/chandanc5525/pharma-inventory-optimization) and place the nine required CSV files in `data/raw/`.

**5. Run the dashboard** (requires the feature datasets and saved models)

```bash
streamlit run app/app.py
```

Then open <http://localhost:8501>.

**Reproduce training, evaluation and audit**

```bash
python src/phase5_model_training.py
python src/phase6_model_evaluation.py
python src/phase8_final_audit.py
```

## 🔍 Project Audit

| Total checks | Passed | Warnings | Failed | Critical findings |
|:---:|:---:|:---:|:---:|:---:|
| 89 | 74 | 3 | 0 | 0 |

Three high-severity potential feature-timing concerns were identified and need verification against real operational data availability. The audit does not establish production readiness or rule out all temporal leakage.

## ⚠️ Limitations

- Synthetic data, with no real-world validation
- No live ERP, WMS or supplier integration
- Predictions support decisions and do not automate purchasing
- Supplier analysis is descriptive, not a trained disruption model

## 🔮 Future Enhancements

- Real-time inventory system integration
- Advanced time-series forecasting
- Explainable AI using SHAP
- Replenishment recommendations
- Enhanced supplier risk analytics
- Cloud deployment and model monitoring

---

## 👨‍💻 Author

**Vishal Katiyar** · MBA, Business Analytics
[GitHub](https://github.com/vishalkatiyar500) · [Project Repository](https://github.com/vishalkatiyar500/PharmaSmart-AI)

<div align="center">

**Turning Inventory Data into Predictive Insights**

</div>
