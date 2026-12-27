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
flowchart LR
    A["Raw Inventory Data<br/>9 CSV Files"] --> B["Phase 1<br/>Setup & Validation"]
    B --> C["Phase 2<br/>Data Quality"]
    C --> D["Phase 3<br/>Exploratory Analysis"]
    D --> E["Phase 4<br/>Feature Engineering<br/>Chronological Split"]
    E --> F["Phase 5<br/>Model Training"]

    F --> G1["Stockout Risk<br/>Random Forest"]
    F --> G2["Unfulfilled Demand<br/>Random Forest"]
    F --> G3["Demand Forecast<br/>Extra Trees"]

    G1 --> H["Phase 6<br/>Final Test Evaluation"]
    G2 --> H
    G3 --> H

    H --> I["Saved Models<br/>& Evaluation Reports"]
    I --> J["Phase 7<br/>Streamlit Dashboard"]
    J --> K["Decision-Support<br/>Inventory Insights"]

    L["Phase 8<br/>Final Project Audit"] -.-> H
    L -.-> J

    classDef data fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef process fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef model fill:#F3E8FF,stroke:#9333EA,color:#581C87
    classDef dashboard fill:#D1FAE5,stroke:#059669,color:#064E3B
    classDef audit fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A data
    class B,C,D,E,F,H,I process
    class G1,G2,G3 model
    class J,K dashboard
    class L audit
```


## 📊 Dashboard Gallery

PharmaSmart AI includes seven interactive analytical modules.

<table>
  <tr>
    <td width="50%">
      <h3>1. Executive Overview</h3>
      <img src="docs/screenshots/executive_overview.jpg" width="100%">
    </td>
    <td width="50%">
      <h3>2. Stockout Risk</h3>
      <img src="docs/screenshots/stockout_risk.jpg" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>3. Unfulfilled Demand</h3>
      <img src="docs/screenshots/unfulfilled_demand.jpg" width="100%">
    </td>
    <td width="50%">
      <h3>4. Next-Day Demand Forecast</h3>
      <img src="docs/screenshots/demand_forecast.jpg" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>5. SKU & Warehouse Analytics</h3>
      <img src="docs/screenshots/sku_warehouse.jpg" width="100%">
    </td>
    <td width="50%">
      <h3>6. Supplier Scorecard</h3>
      <img src="docs/screenshots/supplier_scorecard.jpg" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <h3>7. Model Performance</h3>
      <img src="docs/screenshots/model_performance.jpg" width="60%">
    </td>
  </tr>
</table>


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

**Vishal Katiyar**  
MBA (Business Analytics), University of Hyderabad  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/vishalkatiyar500)
<div align="center">

**Turning Inventory Data into Predictive Insights**

</div>
