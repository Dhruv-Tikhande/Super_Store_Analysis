# scripts/01_clean_and_prep.py
import pandas as pd
import numpy as np
import os

DATA_IN = "data/SampleSuperstore.csv"   # path when running from project root
DATA_OUT = "data/clean_superstore.csv"

def clean_and_prep(in_path=DATA_IN, out_path=DATA_OUT):
    df = pd.read_csv(in_path)
    # Parse dates with the correct format (DD-MM-YYYY)
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d-%m-%Y')

    # Standardize column names (strip)
    df.columns = [c.strip() for c in df.columns]

    # Drop exact duplicates
    df = df.drop_duplicates()

    # Fill/verify missing values - your dataset has no nulls, but safe checks:
    df['Sales'] = df['Sales'].astype(float)
    df['Profit'] = df['Profit'].astype(float)
    df['Quantity'] = df['Quantity'].astype(int)
    df['Discount'] = df['Discount'].astype(float)

    # Add derived columns
    df['OrderYear'] = df['Order Date'].dt.year
    df['OrderMonth'] = df['Order Date'].dt.month
    df['OrderWeek'] = df['Order Date'].dt.isocalendar().week.astype(int)
    df['OrderDay'] = df['Order Date'].dt.day
    df['OrderDayOfWeek'] = df['Order Date'].dt.dayofweek

    # Shipping lag
    df['ShipLag'] = (df['Ship Date'] - df['Order Date']).dt.days

    # Monetary derived
    df['ProfitMargin'] = df['Profit'] / (df['Sales'].replace(0, np.nan))
    df['ProfitMargin'] = df['ProfitMargin'].fillna(0)

    # Aggregate helper tables
    # Customer summary
    customer_df = df.groupby('Customer ID').agg(
        total_sales=('Sales', 'sum'),
        total_profit=('Profit', 'sum'),
        total_qty=('Quantity', 'sum'),
        avg_discount=('Discount', 'mean'),
        orders=('Order ID', 'nunique')
    ).reset_index()

    # Product summary
    product_df = df.groupby('Product ID').agg(
        product_name=('Product Name', 'first'),
        total_sales=('Sales', 'sum'),
        total_profit=('Profit', 'sum'),
        total_qty=('Quantity', 'sum')
    ).reset_index()

    # Daily time series
    daily = df.groupby(df['Order Date'].dt.date).agg(daily_sales=('Sales', 'sum')).reset_index()
    daily.columns = ['date', 'daily_sales']
    daily['date'] = pd.to_datetime(daily['date'])

    # Save cleaned and derived datasets
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    customer_df.to_csv("data/customer_summary.csv", index=False)
    product_df.to_csv("data/product_summary.csv", index=False)
    daily.to_csv("data/daily_sales.csv", index=False)
    print("Saved cleaned CSVs to data/")

if __name__ == "__main__":
    clean_and_prep()