import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import io
import plotly.graph_objects as go
from zoneinfo import ZoneInfo

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Retail Sales Forecasting & Inventory Planner",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# STYLING - fixed light theme, larger type, high-contrast KPI cards
# (Colors are hardcoded on purpose: paired with .streamlit/config.toml
# which forces light mode, so this never collides with a dark browser theme.)
# ============================================================
st.markdown("""
<style>
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 0.1rem !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0.1rem !important;
    }
    .main { background-color: #F7F8FA; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }

    .app-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.2rem;
    }
    .app-subtitle {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.6rem;
    }
    .section-label {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6B7280;
        margin-top: 1.6rem;
        margin-bottom: 0.6rem;
    }
    .metric-help {
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: #4B5563 !important;
        margin-top: -0.6rem;
        margin-bottom: 0.6rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #EFF6FF;
        border-right: 1px solid #DBEAFE;
    }
    /* Section headings - e.g. "1. Store & Date" */
    section[data-testid="stSidebar"] .stMarkdown h3 {
        font-size: 1.15rem;
        font-weight: 800;
        color: #1D4ED8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 1.8rem;
        margin-bottom: 0.8rem;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #BFDBFE;
    }

    /* Field labels - e.g. "Store ID", "Store type" */
    section[data-testid="stSidebar"] label p,
    section[data-testid="stSidebar"] label {
        color: #111827 !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] > div {
        color: #374151 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #111827 !important;
        font-size: 1.9rem !important;
    }

    div[data-testid="stButton"] button, .stButton>button {
        background-color: #2563EB !important;
        background-image: linear-gradient(180deg, #3B82F6 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 0.8rem 1.4rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        letter-spacing: 0.03em;
        width: 100%;
        box-shadow: 0 6px 14px rgba(37, 99, 235, 0.45) !important;
        transition: all 0.15s ease-in-out;
    }
    div[data-testid="stButton"] button p, .stButton>button p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div[data-testid="stButton"] button:hover, .stButton>button:hover {
        background-image: linear-gradient(180deg, #2563EB 0%, #1E3A8A 100%) !important;
        box-shadow: 0 8px 18px rgba(30, 58, 138, 0.5) !important;
        transform: translateY(-2px);
    }

    .footer-note { font-size: 0.8rem; color: #9CA3AF; margin-top: 2rem; }
    .main p, .main li, .main .stMarkdown,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li {
        font-weight: 600 !important;
        color: #1F2937 !important;
        font-size: 1.02rem !important;
        line-height: 1.6 !important;
    }
    div[data-testid="stCaptionContainer"] p,
    .main .stCaption {
        font-weight: 600 !important;
        color: #374151 !important;
        font-size: 0.95rem !important;
    }
    .main table td, .main table th {
        font-weight: 600 !important;
        font-size: 0.98rem !important;
    }
    /* Checkbox - covers multiple Streamlit DOM versions */
    label[data-baseweb="checkbox"] span:first-child,
    [data-testid="stCheckbox"] label > div:first-child,
    [data-testid="stCheckbox"] span[role="checkbox"] {
        background-color: #FFFFFF !important;
        border: 3px solid #374151 !important;
        border-radius: 5px !important;
        width: 20px !important;
        height: 20px !important;
}
    label[data-baseweb="checkbox"] input:checked ~ span:first-child,
    [data-testid="stCheckbox"] span[role="checkbox"][aria-checked="true"] {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }
    [data-testid="stCheckbox"] svg,
    label[data-baseweb="checkbox"] svg {
        fill: #FFFFFF !important;
        stroke: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    div[data-testid="stSidebarCollapsedControl"] {
        position: fixed !important;
        top: 12px !important;
        left: 12px !important;
        z-index: 999999 !important;
        visibility: visible !important;
        opacity: 1 !important;
        background-color: #FFFFFF !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 10px rgba(0,0,0,0.2) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, 'model', 'rf_sales_model.pkl')
    columns_path = os.path.join(BASE_DIR, 'model', 'feature_columns.pkl')
    model = joblib.load(model_path)
    feature_columns = joblib.load(columns_path)
    return model, feature_columns

try:
    model, feature_columns = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

# ============================================================
# ENCODING MAPS (must match training-time LabelEncoder mapping)
# ============================================================
STATE_HOLIDAY_MAP = {"Regular day (no holiday)": 0, "Public holiday": 1, "Easter holiday": 2, "Christmas": 3}
STORE_TYPE_MAP = {"Type A": 0, "Type B": 1, "Type C": 2, "Type D": 3}
ASSORTMENT_MAP = {"Basic": 0, "Extra": 1, "Extended": 2}

FRIENDLY_NAMES = {
    "Store": "Store identity / location",
    "DayOfWeek": "Day of the week",
    "Promo": "Promotion running that day",
    "StateHoliday": "State holiday",
    "SchoolHoliday": "School holiday",
    "StoreType": "Store type",
    "Assortment": "Product assortment level",
    "CompetitionDistance": "Distance to nearest competitor",
    "CompetitionOpenSinceMonth": "Competitor's age (month opened)",
    "CompetitionOpenSinceYear": "Competitor's age (year opened)",
    "Promo2": "Enrolled in recurring promotion",
    "Promo2SinceWeek": "Recurring promo start week",
    "Promo2SinceYear": "Recurring promo start year",
    "PromoInterval": "Recurring promo cycle",
    "Year": "Year",
    "Month": "Month",
    "Day": "Day of month",
    "WeekOfYear": "Week of year",
}

if "history" not in st.session_state:
    st.session_state.history = []

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="app-title">Retail Sales Forecasting & Inventory Planning System</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Predict daily store revenue and get data-driven reorder recommendations</div>', unsafe_allow_html=True)

if not model_loaded:
    st.error(f"Model could not be loaded. Details: {load_error}")

with st.expander("New here? Read this quick guide before you start"):
    st.markdown("""
**What this tool does:** it predicts how much revenue a store is likely to make on a given day,
then converts that prediction into practical stock-ordering guidance.

**How to use it:**
1. In the sidebar, describe the store and the day you want to forecast (store type, promotions, holidays, competition).
2. Set your own business assumptions - how long your supplier takes to deliver (lead time), and how much safety buffer you want to keep.
3. Click **Run Forecast**.
4. Read the four result cards - each one is explained in plain language right below it.

**Important note on the numbers:** every value shown is in **Rupees (revenue value)**, not physical unit counts -
the training data only records how much money a store made per day, not how many items were sold.
So "Recommended Weekly Order: Rs. 46,000" means *"plan to restock roughly Rs. 46,000 worth of goods,"*
not a piece count. This is the correct way to use this model given the available data.
    """)

# ============================================================
# SIDEBAR - INPUTS
# ============================================================
with st.sidebar:
    st.markdown("### 1. Store & Date")
    store_id = st.number_input(
        "Store ID", min_value=1, max_value=1115, value=1, step=1,
        help="A number from 1 to 1115 identifying which store you're forecasting for (matches store IDs in the training data)."
    )
    date_input = st.date_input(
        "Date to forecast", value=datetime.today(),
        help="The day you want a revenue prediction for. The model uses the day of week, month, and season from this date."
    )
    store_type_label = st.selectbox(
        "Store type",
        options=[None] + list(STORE_TYPE_MAP.keys()),
        index=0,
        format_func=lambda x: "Select Store Type" if x is None else x,
        help="The store's format category, as classified in the original retail chain's records (A-D)."
    )
    assortment_label = st.selectbox(
        "Product assortment level",
        options=[None] + list(ASSORTMENT_MAP.keys()),
        index=0,
        format_func=lambda x: "Select Product Assortment" if x is None else x,
        help="How wide the product range is: Basic (limited range), Extra (wider range), Extended (widest range)."
    )

    st.markdown("### 2. Promotions & Holidays")
    promo = st.checkbox("A promotion is running on this day", value=False,
                         help="Check this if the store is running a short-term sale or discount on the forecast date.")
    promo2 = st.checkbox("Store takes part in a recurring promotion cycle", value=False,
                          help="Some stores run the same promotion repeatedly (e.g. every quarter). Check this if that applies.")
    
    if promo2:
        with st.container(border=True):
            promo2_start_date = st.date_input(
                "Recurring promo started on",
                value=datetime(2020, 1, 1),
                help="The date this store first joined the recurring promotion cycle."
            )
        promo2_since_week = promo2_start_date.isocalendar()[1]
        promo2_since_year = promo2_start_date.year
    else:
        promo2_since_week = 0
        promo2_since_year = 0
    
    state_holiday_label = st.selectbox(
        "State holiday",
        options=[None] + list(STATE_HOLIDAY_MAP.keys()),
        index=0,
        format_func=lambda x: "Select State Holiday" if x is None else x,
        help="Is the forecast date a public holiday, Easter, or Christmas?"
    )
    school_holiday = st.checkbox("Schools are closed on this day", value=False,
                                  help="School holidays can change local shopping patterns.")

    st.markdown("### 3. Nearby Competition")
    competition_distance = st.slider(
        "Distance to nearest competitor (meters)", 0, 50000, 1000, step=50,
        help="How far away the closest competing store is. Closer competitors tend to reduce sales."
    )
    competition_date_unknown = st.checkbox("I don't know when the competitor opened", value=True)

    if not competition_date_unknown:
        competition_open_date = st.date_input(
            "Competitor opened on",
            value=datetime(2015, 1, 1),
            help="The approximate date the nearest competitor store opened."
        )
        competition_since_month = competition_open_date.month
        competition_since_year = competition_open_date.year
    else:
        competition_since_month = 0
        competition_since_year = 0

    st.markdown("### 4. Your Inventory Planning Assumptions")
    lead_time_days = st.slider(
        "Supplier delivery time (days)", 1, 14, 2,
        help="How many days it usually takes for new stock to arrive after you place an order with your supplier. "
             "Longer lead time means you need to reorder earlier."
    )
    safety_stock_days = st.slider(
        "Safety buffer (days of extra stock)", 1, 14, 3,
        help="Extra stock you want to hold on top of expected demand, in case sales are higher than predicted "
             "or a delivery is delayed."
    )

    predict_clicked = st.button("Run Forecast", use_container_width=True)

# ============================================================
# BUILD INPUT ROW
# ============================================================
def build_input_row():
    day_of_week = date_input.isoweekday()
    row = {
        "Store": store_id,
        "DayOfWeek": day_of_week,
        "Promo": 1 if promo else 0,
        "StateHoliday": STATE_HOLIDAY_MAP[state_holiday_label],
        "SchoolHoliday": 1 if school_holiday else 0,
        "StoreType": STORE_TYPE_MAP[store_type_label],
        "Assortment": ASSORTMENT_MAP[assortment_label],
        "CompetitionDistance": competition_distance,
        "CompetitionOpenSinceMonth": competition_since_month,
        "CompetitionOpenSinceYear": competition_since_year,
        "Promo2": 1 if promo2 else 0,
        "Promo2SinceWeek": promo2_since_week,
        "Promo2SinceYear": promo2_since_year,
        "PromoInterval": 1 if promo2 else 0,
        "Year": date_input.year,
        "Month": date_input.month,
        "Day": date_input.day,
        "WeekOfYear": date_input.isocalendar()[1],
    }
    df_row = pd.DataFrame([row]).reindex(columns=feature_columns)
    return df_row

def calculate_inventory_recommendation(predicted_sales, safety_stock_days, lead_time_days):
    safety_stock_value = predicted_sales * safety_stock_days
    reorder_point_value = (predicted_sales * lead_time_days) + safety_stock_value
    recommended_order_value = predicted_sales * 7
    return {
        "safety_stock_value_rs": round(safety_stock_value, 0),
        "reorder_point_value_rs": round(reorder_point_value, 0),
        "recommended_weekly_order_value_rs": round(recommended_order_value, 0),
    }

# ============================================================
# MAIN PANEL - TABS
# ============================================================
tab_predict, tab_insights, tab_history, tab_about = st.tabs(
    ["Forecast", "Model Insights", "Prediction History", "About This Model"]
)

with tab_predict:
    if predict_clicked:
        if store_type_label is None or assortment_label is None or state_holiday_label is None:
            st.warning("Please complete all required fields before running the forecast.")
            st.stop()

        missing_important_info = []
        if competition_distance == 1000 and competition_since_year == 0:
            missing_important_info.append("competitor distance/age")
        if not promo and not promo2:
            missing_important_info.append("promotion status")

        if missing_important_info:
            st.warning(
                "You're using default values for: " + ", ".join(missing_important_info) +
                ". These strongly affect the prediction - for a more accurate forecast, "
                "set them to match the real store if you know them."
            )

        input_row = build_input_row()
        predicted_sales = float(model.predict(input_row)[0])
        inv = calculate_inventory_recommendation(predicted_sales, safety_stock_days, lead_time_days)

        st.markdown('<div class="section-label">Forecast Result</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Predicted Daily Revenue", f"Rs. {predicted_sales:,.0f}")
            st.markdown('<div class="metric-help">Expected total sales for this store on this day.</div>', unsafe_allow_html=True)
        with c2:
            st.metric("Safety Stock Value", f"Rs. {inv['safety_stock_value_rs']:,.0f}")
            st.markdown(f'<div class="metric-help">Extra buffer stock to hold: predicted revenue × {safety_stock_days} buffer day(s) you set.</div>', unsafe_allow_html=True)
        with c3:
            st.metric("Reorder Point Value", f"Rs. {inv['reorder_point_value_rs']:,.0f}")
            st.markdown(f'<div class="metric-help">Stock level at which to place a new order: covers {lead_time_days} day(s) of delivery time, plus the safety buffer.</div>', unsafe_allow_html=True)
        with c4:
            st.metric("Recommended Weekly Order", f"Rs. {inv['recommended_weekly_order_value_rs']:,.0f}")
            st.markdown('<div class="metric-help">Suggested value of stock to order for the next 7 days, based on today\'s predicted pace of sales.</div>', unsafe_allow_html=True)

        st.info(
            "All figures are **revenue values in Rupees**, not item counts - the model predicts money earned per day, "
            "since that is what the underlying sales data records."
        )

        record = {
            "Timestamp": datetime.now(ZoneInfo("Asia/Karachi")).strftime("%Y-%m-%d %H:%M"),
            "Store": store_id,
            "Date": date_input.strftime("%Y-%m-%d"),
            "Predicted_Revenue_Rs": round(predicted_sales, 0),
            "Safety_Stock_Rs": inv["safety_stock_value_rs"],
            "Reorder_Point_Rs": inv["reorder_point_value_rs"],
            "Recommended_Weekly_Order_Rs": inv["recommended_weekly_order_value_rs"],
        }
        st.session_state.history.append(record)

        st.markdown('<div class="section-label">Download This Forecast</div>', unsafe_allow_html=True)
        report_df = pd.DataFrame([record])
        csv_buffer = io.StringIO()
        report_df.to_csv(csv_buffer, index=False)
        st.download_button(
            "Download report (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"forecast_store{store_id}_{date_input}.csv",
            mime="text/csv"
        )
    else:
        st.info("Set the inputs in the sidebar and click **Run Forecast** to generate a prediction.")

with tab_insights:
    st.markdown('<div class="section-label">What Drives Sales Predictions</div>', unsafe_allow_html=True)

    importances = pd.Series(model.feature_importances_, index=feature_columns)
    importances.index = [FRIENDLY_NAMES.get(i, i) for i in importances.index]
    importances = importances.sort_values(ascending=True).tail(10)

    percent_values = (importances.values / importances.values.sum()) * 100

    fig = go.Figure(go.Bar(
        x=importances.values,
        y=importances.index,
        orientation='h',
        marker_color='#2563EB',
        text=[f"{p:.1f}%" for p in percent_values],
        textposition='outside',
        textfont=dict(size=10, color='#111827', family='Arial Black'),
        cliponaxis=False
    ))
    fig.update_layout(
        xaxis_title="<b>Relative Importance (%)</b>",
        yaxis_title="",
        xaxis=dict(range=[0, importances.values.max() * 1.25]),
        height=420,
        margin=dict(l=10, r=60, t=10, b=10),
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(size=17, color='#111827')
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "This ranks which inputs most strongly influence the model's revenue prediction, from most to least influential. "
        "For this dataset, distance to competitors, the store's own identity, and active promotions matter most."
    )

    st.markdown('<div class="section-label">How Accurate Is This Model</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Average Error (MAE)", "Rs. 778")
        st.markdown('<div class="metric-help">On a typical day, the prediction is off by about Rs. 778 in either direction.</div>', unsafe_allow_html=True)
    with m2:
        st.metric("Typical Error Size (RMSE)", "Rs. 1,167")
        st.markdown('<div class="metric-help">Similar to average error, but penalizes rare, larger mistakes more heavily.</div>', unsafe_allow_html=True)
    with m3:
        st.metric("Prediction Reliability (R²)", "86%")
        st.markdown('<div class="metric-help">The model explains about 86% of the day-to-day variation in sales - considered a strong result.</div>', unsafe_allow_html=True)

with tab_history:
    st.markdown('<div class="section-label">Session Prediction Log</div>', unsafe_allow_html=True)
    if len(st.session_state.history) == 0:
        st.info("No predictions yet in this session. Run a forecast to see it logged here.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        csv_buffer = io.StringIO()
        hist_df.to_csv(csv_buffer, index=False)
        st.download_button(
            "Download full session history (CSV)",
            data=csv_buffer.getvalue(),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

with tab_about:
    st.markdown('<div class="section-label">Model & Data Summary</div>', unsafe_allow_html=True)
    st.markdown("""
| | |
|---|---|
| **Algorithm** | Random Forest Regressor (scikit-learn) |
| **Trained on** | Rossmann Store Sales dataset (Kaggle) |
| **Training data size** | 844,392 daily sales records, across 1,115 stores, after removing closed-store days |
| **Target predicted** | Daily store revenue (Rupees) |
| **Evaluation method** | 70% train / 15% validation / 15% test split; final metrics measured on the untouched test set |
| **Models compared** | Random Forest, XGBoost, LightGBM - Random Forest performed best |
    """)
    st.markdown('<div class="section-label">Known Limitations</div>', unsafe_allow_html=True)
    st.markdown("""
- Predictions are **revenue values**, not unit/item counts, because the source data does not include per-item pricing.
- The model relies partly on **Store ID** as a stand-in for that store's location and customer base. It has not
  seen brand-new stores that weren't in the training data, so accuracy for an entirely new store may be lower.
- Inventory figures (safety stock, reorder point, weekly order) are a **planning guideline** built on top of the
  revenue forecast, not a replacement for a full inventory management system.
    """)

st.markdown(
    '<div class="footer-note">Retail Sales Forecasting & Inventory Planning System - built with a '
    'Random Forest model trained on the Rossmann Store Sales dataset.</div>',
    unsafe_allow_html=True
)
