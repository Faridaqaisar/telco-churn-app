# 📉 Customer Churn Risk Predictor

A supervised machine learning project that predicts whether a telecom customer is likely to cancel their subscription (churn), built as a full interactive business dashboard — not just a prediction box. Includes model explainability, scenario simulation, batch processing, and a retention cost-benefit calculator.

🔗 **Live App:** [telco-churn-app-cutcqph7g5bek3hgjjwmqy.streamlit.app](https://telco-churn-app-cutcqph7g5bek3hgjjwmqy.streamlit.app/)

---

## 📋 Overview

Using IBM's Telco Customer Churn dataset (7,043 customers, 21 features), this project trains a classification model to predict churn risk, then wraps it in a full-featured Streamlit dashboard designed for a real retention team's workflow — from single-customer lookups to bulk risk scoring across an entire customer base.

---

## 🛠️ Tech Stack

| Stage | Tools |
|---|---|
| Data exploration & training | Google Colab, pandas, scikit-learn |
| Model | Logistic Regression |
| Frontend / deployment | Streamlit, Streamlit Community Cloud |
| Visualization | Matplotlib |

---

## 📊 Model Performance

Three models were trained and compared — Logistic Regression, Random Forest, and XGBoost. Logistic Regression performed best across every metric, likely because churn drivers in this dataset (contract length, tenure, payment method) behave in a fairly linear, additive way.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.806** | **0.659** | 0.559 | **0.605** |
| Random Forest | 0.791 | 0.634 | 0.500 | 0.559 |
| XGBoost | 0.776 | 0.589 | 0.521 | 0.553 |

**Top churn drivers identified by the model:** contract type (two-year contracts reduce risk the most), internet service type (fiber optic customers churn more), and payment method (electronic check correlates with higher churn).

**Known limitation:** the model catches roughly 56% of actual churners (recall), meaning some churn-risk customers won't be flagged. In a real deployment, the classification threshold could be lowered to prioritize catching more at-risk customers at the cost of more false positives — a common trade-off in churn prediction.

---

## ✨ Features

The app is organized into 3 sections via sidebar navigation:

**🔍 Single Prediction**
- Enter a customer's profile and get an instant churn risk score with a color-coded risk level
- **Risk Factors tab** — plain-language explanation of what's driving this customer's risk
- **What-If Simulator tab** — see how switching contract type, adding services, or changing payment method would change this customer's risk
- **Customer Comparison tab** — see where this customer's tenure, charges, and risk sit relative to the full customer base (percentile-based)
- **Cost-Benefit tab** — a simplified business case estimating whether a retention offer is financially worth it for this customer

**📁 Batch Prediction**
- Upload a CSV of multiple customers and get risk scores for all of them at once
- Summary counts by risk level, sortable results table, and a downloadable CSV of results

**📊 Model Insights**
- A chart showing which features most strongly increase or decrease churn risk across the whole model

---

## 🚀 Running Locally

```bash
git clone https://github.com/Faridaqaisar/telco-churn-app.git
cd telco-churn-app
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure
