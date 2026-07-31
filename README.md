# Retail Sales Forecasting & Inventory Planning System

A machine learning web application that predicts daily store revenue and converts that prediction into practical, data-driven inventory recommendations (safety stock, reorder point, and recommended weekly order value).

**Live App:** [https://retail-sales-forecasting-2vj6ysbp3ldtdkg9a8mfnj.streamlit.app/]
**Author:** Muhammad Sufyan | [LinkedIn](https://linkedin.com/in/sufyan30) | sufyan30rsk@gmail.com

---

## Business Problem

Retailers rarely know in advance how much a store will sell on a given day. Without a reliable forecast, inventory planning becomes reactive rather than proactive, leading to two costly outcomes: stockouts that lose sales, or excess inventory that ties up working capital. This project addresses that gap by forecasting daily revenue per store and translating the forecast directly into an actionable restocking plan.

## What This Project Does

1. Predicts a store's expected daily revenue based on store attributes, promotions, holidays, seasonality, and nearby competition.
2. Converts that prediction into three inventory planning figures: a safety stock buffer, a reorder point, and a recommended weekly order value, based on the user's own supplier lead time and risk tolerance.
3. Presents all of this through an interactive, business-friendly dashboard, not just a raw model output.

## Dataset

**Source:** Rossmann Store Sales dataset (Kaggle)
**Size used:** 844,392 daily sales records across 1,115 stores, after removing days the store was closed
**Target variable:** Daily store revenue (presented in USD for portfolio accessibility; the original dataset does not specify a currency)
**Key features:** Store type, product assortment level, promotions, state and school holidays, distance to nearest competitor, competitor age, and calendar features derived from the date (day of week, month, week of year)

## Modeling Approach

Three algorithms were trained and compared on identical train/validation/test splits:

| Model | Validation R2 |
|---|---|
| Random Forest Regressor | 0.86 (final, size-optimized) |
| XGBoost | Evaluated, underperformed Random Forest |
| LightGBM | Evaluated, tuned, underperformed Random Forest |

**Final model:** Random Forest Regressor, evaluated on a held-out test set never used during training or model selection (Test R2 approximately 0.86, MAE approximately $778). The model was deliberately depth and estimator constrained to keep the saved file under GitHub's 100MB limit while preserving strong accuracy.

**A known limitation:** the model partially relies on Store ID as a proxy for that store's location and customer base, so accuracy may be lower for a store the model has not seen during training.

## Tech Stack

* **Language:** Python
* **Data processing:** Pandas, NumPy
* **Modeling:** scikit-learn (Random Forest), XGBoost, LightGBM
* **Visualization:** Plotly
* **Web app / deployment:** Streamlit, Streamlit Community Cloud
* **Version control:** Git, GitHub

## Application Features

* Store selection with automatic retrieval of that store's profile (type, assortment, competition data) so the user only enters what actually changes day to day
* Forecast tab with revenue prediction and inventory KPI cards, each explained in plain business language
* Model Insights tab showing feature importance and model accuracy in plain-language terms
* Prediction History tab logging each forecast run in the session, downloadable as CSV
* About This Model tab documenting the algorithm, training data, evaluation method, and known limitations

## Project Structure

```
retail-sales-forecasting/
├── app/
│   ├── app.py
│   ├── .streamlit/
│   │   └── config.toml
│   ├── data/
│   │   └── store_lookup.csv
│   └── model/
│       ├── rf_sales_model.pkl
│       └── feature_columns.pkl
├── notebooks/
│   └── 01_data_exploration.ipynb
├── requirements.txt
└── README.md
```

Note: the raw training data (`train.csv`, `store.csv` from Kaggle) is not included in this repository due to file size. See the Dataset section above for the source.

## Running Locally

```bash
git clone https://github.com/sufyan-30/Retail-Sales-Forecasting.git
cd Retail-Sales-Forecasting
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cd app
streamlit run app.py
```

## Author

**Muhammad Sufyan**
Finance professional (4+ years in Accounts Payable, Accounts Receivable, Reconciliation, and MIS Reporting) transitioning into Data Science and Machine Learning.

[LinkedIn](https://linkedin.com/in/sufyan30) | [GitHub](https://github.com/sufyan-30) | sufyan30rsk@gmail.com
