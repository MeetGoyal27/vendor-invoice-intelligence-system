# 🧾 Vendor Invoice Intelligence System
### *Freight Cost Prediction & Invoice Risk Flagging*

---

## 📌 Overview

The **Vendor Invoice Intelligence System** is an end-to-end data science project designed to tackle **invoice cost leakage and audit risk** in supply chain and procurement operations. It combines SQL-based feature engineering, exploratory data analysis, machine learning modeling, and a live Streamlit dashboard to deliver real-time freight cost predictions and risky invoice alerts.

---

## ❗ Business Problem

> 💸 **Invoice Cost Leakage & Audit Risk**

Organizations often face hidden losses due to inaccurate freight billing and undetected risky invoices. This system automates the detection and prediction process to minimize financial exposure.

---

## 🎯 Business Objectives

- 📦 **Predict Freight Cost** — Estimate expected shipping/freight charges for each invoice
- 🚨 **Flag Risky Invoices** — Identify invoices that deviate from normal patterns and pose audit risk

---

## 🗄️ Data Sources

All data is sourced from a **SQLite Database (`inventory.db`)** containing the following tables:

| Table | Description |
|---|---|
| `vendor_invoice` | Core invoice records |
| `purchases` | Purchase transaction data |
| `purchase_prices` | Pricing information per purchase |
| `inventory` | Inventory-level details |

---

## ⚙️ Pipeline Architecture

```
Business Problem
      ↓
SQL Feature Engineering  →  EDA & Analysis
(Invoice-Level               ├── Cost Patterns
 Aggregations)               ├── Risk Behavior
      ↓                      └── T-Tests
   Modeling
  ├── Freight Cost Prediction (Regression Models)
  └── Invoice Risk Flagging   (Classification Models)
      ↓
Model Evaluation
  ├── Regression  : MAE | RMSE | R²
  └── Classification: Precision | Recall | F1-Score
      ↓
Model Deployment (.pkl Files)
      ↓
Streamlit Application
  ├── Real-Time Insights & Alerts
  └── Business Users Dashboard
```

---

## 🔬 EDA & Analysis

- 📊 **Cost Patterns** — Distribution and trend analysis of freight costs
- ⚠️ **Risk Behavior** — Identification of anomalous invoice patterns
- 🧪 **T-Tests** — Statistical significance testing between vendor groups

---

## 🤖 Modeling

### 📈 Freight Cost Prediction
- Type: **Regression**
- Goal: Predict the expected freight cost for a given invoice
- Metrics: `MAE`, `RMSE`, `R²`

### 🔍 Invoice Risk Flagging
- Type: **Classification**
- Goal: Flag invoices likely to contain errors or fraud
- Metrics: `Precision`, `Recall`, `F1-Score`

---

## 🚀 Deployment

- Models are serialized as **`.pkl` files** for easy loading and inference
- Deployed via a **Streamlit Web Application** featuring:
  - 📡 Real-Time Insights & Alerts
  - 👥 Business User-Friendly Interface

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Database | SQLite |
| Feature Engineering | SQL |
| Analysis | Python, Pandas, SciPy |
| Modeling | Scikit-learn |
| Deployment | Streamlit, Pickle |

---

## 📁 Project Structure

```
vendor-invoice-intelligence/
│
├── data/
│   └── inventory.db
├── notebooks/
│   ├── eda_analysis.ipynb
│   └── modeling.ipynb
├── models/
│   ├── freight_cost_model.pkl
│   └── risk_flagging_model.pkl
├── app/
│   └── streamlit_app.py
├── sql/
│   └── feature_engineering.sql
└── README.md
```

---

## 📜 License

This project is intended for educational and business analytics purposes.

---

> 💡 *Built to bring intelligence to procurement — one invoice at a time.*
