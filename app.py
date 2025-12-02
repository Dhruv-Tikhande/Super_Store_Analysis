# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
from prophet.plot import plot_plotly
import plotly.express as px
import plotly.graph_objects as go
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide", page_title="Store Analytics (Python Only)")

@st.cache_data
def load_data():
    df = pd.read_csv("data/clean_superstore.csv", parse_dates=['Order Date', 'Ship Date'])
    return df

@st.cache_data
def load_models():
    models = {}
    try:
        models['kmeans'] = joblib.load("models/kmeans_customers.joblib")
        models['kmeans_scaler'] = joblib.load("models/kmeans_scaler.joblib")
    except:
        models['kmeans'] = None
    try:
        models['apriori'] = pickle.load(open("models/apriori_rules.pkl", "rb"))
    except:
        models['apriori'] = None
    try:
        models['prophet'] = joblib.load("models/sales_forecast.joblib")
    except:
        models['prophet'] = None
    try:
        models['profit'] = joblib.load("models/profit_model.joblib")
    except:
        models['profit'] = None
    return models

df = load_data()
models = load_models()

# Sidebar
st.sidebar.title("Controls")
section = st.sidebar.radio("Go to", ["Overview", "Customer Segmentation", "Product Association", "Forecasting", "Profit Predictor"])

# Filters
regions = df['Region'].unique().tolist()
selected_region = st.sidebar.multiselect("Region", options=regions, default=regions)

categories = df['Category'].unique().tolist()
selected_cat = st.sidebar.multiselect("Category", options=categories, default=categories)

df_filtered = df[df['Region'].isin(selected_region) & df['Category'].isin(selected_cat)]

# Overview
if section == "Overview":
    st.title("Store Analytics - Overview")
    col1, col2, col3, col4 = st.columns(4)
    total_sales = df_filtered['Sales'].sum()
    total_profit = df_filtered['Profit'].sum()
    total_orders = df_filtered['Order ID'].nunique()
    avg_discount = df_filtered['Discount'].mean()

    col1.metric("Total Sales", f"{total_sales:,.2f}")
    col2.metric("Total Profit", f"{total_profit:,.2f}")
    col3.metric("Total Orders", total_orders)
    col4.metric("Avg Discount", f"{avg_discount:.2%}")

    st.markdown("### Sales over time")
    daily = df_filtered.groupby(df_filtered['Order Date'].dt.date).agg({'Sales':'sum'}).reset_index()
    daily.columns = ['date','sales']
    fig = px.line(daily, x='date', y='sales', title='Daily Sales')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Top products by sales")
    product_sales = df_filtered.groupby('Product Name').agg({'Sales':'sum'}).sort_values('Sales', ascending=False).head(10).reset_index()
    fig2 = px.bar(product_sales, x='Sales', y='Product Name', orientation='h', title='Top 10 Products')
    st.plotly_chart(fig2, use_container_width=True)

# Customer Segmentation
elif section == "Customer Segmentation":
    st.title("Customer Segmentation (K-Means)")
    st.markdown("Segments are based on total sales, profit, quantity, and avg discount.")

    if models['kmeans'] is None:
        st.warning("KMeans model not found. Please run scripts/02_train_clustering.py")
    else:
        cust = pd.read_csv("data/customer_summary.csv")
        X = cust[['total_sales','total_profit','total_qty','avg_discount']].fillna(0)
        Xs = models['kmeans_scaler'].transform(X)
        labels = models['kmeans'].predict(Xs)
        cust['cluster'] = labels
        fig = px.scatter(cust, x='total_sales', y='total_profit', color='cluster', hover_data=['Customer ID'], title='Customer Clusters')
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(cust.sort_values('total_sales', ascending=False).head(20))

# Product Association
elif section == "Product Association":
    st.title("Product Association (Apriori)")
    if models['apriori'] is None:
        st.warning("Apriori rules not found. Please run scripts/03_train_apriori.py")
    else:
        data = models['apriori']
        rules = data['rules']
        
        # Debug information
        st.markdown(f"**Total Rules Found:** {len(rules)}")
        st.markdown(f"**Frequent Itemsets:** {len(data['freq'])}")
        
        if len(rules) > 0:
            # show top rules
            st.markdown("**Top association rules by confidence**")
            display = rules.sort_values('confidence', ascending=False)[['antecedents','consequents','support','confidence','lift']].head(20)
            # convert sets to strings for display
            display['antecedents'] = display['antecedents'].apply(lambda s: ', '.join(list(s)))
            display['consequents'] = display['consequents'].apply(lambda s: ', '.join(list(s)))
            st.dataframe(display)
        else:
            st.warning("No association rules found. Try lowering the confidence threshold.")

# Forecasting
elif section == "Forecasting":
    st.title("Sales Forecasting (Prophet)")
    if models['prophet'] is None:
        st.warning("Forecast model not found. Run scripts/04_train_forecast.py")
    else:
        m = models['prophet']
        periods = st.slider("Days to forecast", min_value=7, max_value=365, value=30)
        future = m.make_future_dataframe(periods=periods)
        forecast = m.predict(future)
        fig = px.line(forecast, x='ds', y='yhat', title='Forecasted Sales')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("Forecast head")
        st.dataframe(forecast[['ds','yhat','yhat_lower','yhat_upper']].tail(periods))

# Profit Predictor
elif section == "Profit Predictor":
    st.title("Profit Prediction (Random Forest)")
    if models['profit'] is None:
        st.warning("Profit model not found. Run scripts/05_train_profit_regression.py")
    else:
        mf = joblib.load("models/profit_model.joblib")
        model = mf['model']
        ohe = mf['ohe']
        num_cols = mf['num_cols']

        st.markdown("Enter order/product features to predict profit")
        sales_val = st.number_input("Sales (Rs)", value=1000.0)
        qty = st.number_input("Quantity", value=1)
        discount = st.number_input("Discount (0-1)", value=0.0)
        cat = st.selectbox("Category", df['Category'].unique())
        subcat = st.selectbox("Sub-Category", df[df['Category']==cat]['Sub-Category'].unique())
        region = st.selectbox("Region", df['Region'].unique())

        import numpy as np
        num_arr = np.array([[sales_val, qty, discount]])
        cat_arr = ohe.transform(pd.DataFrame([[cat, subcat, region]]))
        X_in = np.hstack([num_arr, cat_arr])
        pred = model.predict(X_in)[0]
        st.metric("Predicted Profit", f"{pred:.2f}")

st.sidebar.markdown("---")
st.sidebar.markdown("Models loaded: " + ", ".join([k for k,v in models.items() if v is not None]))
