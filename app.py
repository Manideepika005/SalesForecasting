import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from statsmodels.tsa.seasonal import seasonal_decompose
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")


# HELPER FUNCTIONS
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

@st.cache_data
def load_data():
    df = pd.read_csv('train.csv', encoding='latin1')
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True, errors='coerce')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Quarter'] = df['Order Date'].dt.quarter
    df['Season'] = df['Month'].apply(get_season)
    return df

def get_monthly_series(data, filter_col=None, filter_val=None):
    if filter_col is not None:
        subset = data[data[filter_col] == filter_val]
    else:
        subset = data
    daily = subset.groupby('Order Date')['Sales'].sum().reset_index()
    daily = daily.set_index('Order Date').asfreq('D').fillna(0).reset_index()
    monthly = daily.set_index('Order Date')['Sales'].resample('ME').sum().reset_index()
    monthly.columns = ['ds', 'y']
    return monthly

@st.cache_data
def xgb_forecast_pipeline(monthly_df, steps=3):
    d = monthly_df.copy().sort_values('ds').reset_index(drop=True)
    d['lag1'] = d['y'].shift(1)
    d['lag2'] = d['y'].shift(2)
    d['lag3'] = d['y'].shift(3)
    d['rolling_mean_3'] = d['y'].shift(1).rolling(window=3).mean()
    d['Month'] = d['ds'].dt.month
    d['Quarter'] = d['ds'].dt.quarter
    d['Season'] = d['Month'].apply(get_season)
    d = pd.get_dummies(d, columns=['Season'], drop_first=True)
    d = d.dropna().reset_index(drop=True)

    feat_cols = [c for c in d.columns if c not in ['ds', 'y']]
    train_d = d.iloc[:-steps]
    test_d = d.iloc[-steps:]

    model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                          subsample=0.8, random_state=42)
    model.fit(train_d[feat_cols], train_d['y'])
    preds = model.predict(test_d[feat_cols])

    mae = mean_absolute_error(test_d['y'].values, preds)
    rmse = np.sqrt(mean_squared_error(test_d['y'].values, preds))

    return {
        'test_dates': test_d['ds'].values,
        'actual': test_d['y'].values,
        'forecast': preds,
        'mae': mae,
        'rmse': rmse
    }

@st.cache_data
def run_anomaly_detection(df):
    df_daily = df.groupby('Order Date')['Sales'].sum().reset_index()
    df_daily = df_daily.set_index('Order Date').asfreq('D').fillna(0).reset_index()
    weekly = df_daily.set_index('Order Date')['Sales'].resample('W').sum().reset_index()
    weekly.columns = ['ds', 'y']

    iso_model = IsolationForest(contamination=0.07, random_state=42)
    weekly['anomaly'] = iso_model.fit_predict(weekly[['y']])
    weekly['anomaly'] = weekly['anomaly'].map({1: 0, -1: 1})
    return weekly

@st.cache_data
def run_clustering(df):
    subcat_features = []
    full_month_range = pd.period_range(df['Order Date'].min(), df['Order Date'].max(), freq='M')

    for subcat in df['Sub-Category'].unique():
        sub_df = df[df['Sub-Category'] == subcat]
        total_volume = sub_df['Sales'].sum()

        monthly_sub = sub_df.groupby(sub_df['Order Date'].dt.to_period('M'))['Sales'].sum()
        monthly_sub = monthly_sub.reindex(full_month_range, fill_value=0)
        volatility = monthly_sub.std()

        yearly_sub = sub_df.groupby('Year')['Sales'].sum()
        growth_rate = ((yearly_sub.iloc[-1] - yearly_sub.iloc[0]) / yearly_sub.iloc[0]) * 100 if len(yearly_sub) >= 2 else 0

        avg_order_value = sub_df.groupby('Order ID')['Sales'].sum().mean()

        subcat_features.append({
            'Sub-Category': subcat, 'Total_Sales_Volume': total_volume,
            'Growth_Rate_Pct': growth_rate, 'Volatility': volatility,
            'Avg_Order_Value': avg_order_value
        })

    cluster_df = pd.DataFrame(subcat_features)
    feature_cols = ['Total_Sales_Volume', 'Growth_Rate_Pct', 'Volatility', 'Avg_Order_Value']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_df[feature_cols])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_df['Cluster'] = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    cluster_df['PCA1'] = coords[:, 0]
    cluster_df['PCA2'] = coords[:, 1]

    cluster_labels = {
        0: 'Low Volume, Stable Demand',
        1: 'High Volume, Declining/Volatile',
        2: 'High Volume, Growing Demand',
        3: 'High-Value, Explosive Growth'
    }
    return cluster_df, cluster_labels


# LOAD DATA
df = load_data()


# SIDEBAR NAVIGATION
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"])


# PAGE 1 — SALES OVERVIEW DASHBOARD

if page == "Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Total Sales by Year")
        yearly = df.groupby('Year')['Sales'].sum()
        fig, ax = plt.subplots()
        yearly.plot(kind='bar', color='teal', ax=ax)
        ax.set_ylabel("Sales")
        st.pyplot(fig)

    with col2:
        st.subheader("Monthly Sales Trend")
        monthly = get_monthly_series(df)
        fig, ax = plt.subplots()
        ax.plot(monthly['ds'], monthly['y'], marker='o', color='navy')
        ax.set_ylabel("Sales")
        st.pyplot(fig)

    st.subheader("Sales by Region & Category (Interactive Filters)")
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        selected_region = st.multiselect("Filter by Region", options=df['Region'].unique(), default=list(df['Region'].unique()))
    with fcol2:
        selected_category = st.multiselect("Filter by Category", options=df['Category'].unique(), default=list(df['Category'].unique()))

    filtered = df[(df['Region'].isin(selected_region)) & (df['Category'].isin(selected_category))]
    pivot = filtered.groupby(['Region', 'Category'])['Sales'].sum().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind='bar', stacked=True, ax=ax)
    ax.set_ylabel("Sales")
    st.pyplot(fig)


# PAGE 2 — FORECAST EXPLORER

elif page == "Forecast Explorer":
    st.title("Forecast Explorer")

    dim_type = st.selectbox("Select dimension", ["Category", "Region"])
    dim_value = st.selectbox("Select value", df[dim_type].unique())
    horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    monthly_seg = get_monthly_series(df, filter_col=dim_type, filter_val=dim_value)
    result = xgb_forecast_pipeline(monthly_seg, steps=3)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly_seg['ds'], monthly_seg['y'], color='steelblue', label='Historical')
    ax.plot(result['test_dates'][:horizon], result['forecast'][:horizon], color='green', marker='o', label='Forecast (XGBoost)')
    ax.plot(result['test_dates'][:horizon], result['actual'][:horizon], color='black', marker='x', linestyle='--', label='Actual (holdout)')
    ax.set_title(f"{horizon}-Month Forecast: {dim_value} ({dim_type})")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Model Performance")
    mcol1, mcol2 = st.columns(2)
    mcol1.metric("MAE", f"{result['mae']:,.2f}")
    mcol2.metric("RMSE", f"{result['rmse']:,.2f}")


# PAGE 3 — ANOMALY REPORT

elif page == "Anomaly Report":
    st.title("Anomaly Report")

    weekly = run_anomaly_detection(df)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly['ds'], weekly['y'], color='steelblue', label='Weekly Sales')
    anomalies = weekly[weekly['anomaly'] == 1]
    ax.scatter(anomalies['ds'], anomalies['y'], color='red', s=80, marker='X', label='Anomaly', zorder=5)
    ax.set_title("Anomaly Detection (Isolation Forest)")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Detected Anomaly Dates")
    st.dataframe(anomalies[['ds', 'y']].rename(columns={'ds': 'Date', 'y': 'Sales'}).reset_index(drop=True))


# PAGE 4 — PRODUCT DEMAND SEGMENTS

elif page == "Product Demand Segments":
    st.title("Product Demand Segments")

    cluster_df, cluster_labels = run_clustering(df)
    cluster_df['Cluster_Label'] = cluster_df['Cluster'].map(cluster_labels)

    fig, ax = plt.subplots(figsize=(10, 7))
    palette = sns.color_palette('Set2', cluster_df['Cluster'].nunique())
    for cid in sorted(cluster_df['Cluster'].unique()):
        subset = cluster_df[cluster_df['Cluster'] == cid]
        ax.scatter(subset['PCA1'], subset['PCA2'], s=150, color=palette[cid], label=cluster_labels[cid])
    for _, row in cluster_df.iterrows():
        ax.annotate(row['Sub-Category'], (row['PCA1'], row['PCA2']), fontsize=8, xytext=(5, 5), textcoords='offset points')
    ax.set_title("Product Sub-Category Demand Segments (PCA-reduced)")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(cluster_df[['Sub-Category', 'Cluster_Label', 'Total_Sales_Volume', 'Growth_Rate_Pct', 'Volatility', 'Avg_Order_Value']].sort_values('Cluster_Label').reset_index(drop=True))