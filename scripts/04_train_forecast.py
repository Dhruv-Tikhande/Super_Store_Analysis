# scripts/04_train_forecast.py
import pandas as pd
import joblib
import os
from prophet import Prophet   # pip install prophet

DAILY_CSV = "data/daily_sales.csv"
MODEL_OUT = "models/sales_forecast.joblib"

def train_forecast():
    df = pd.read_csv(DAILY_CSV, parse_dates=['date'])
    df = df.rename(columns={'date': 'ds', 'daily_sales': 'y'})
    # Prophet requires no missing days — fill missing dates with 0
    ds = pd.date_range(df['ds'].min(), df['ds'].max())
    df = df.set_index('ds').reindex(ds).fillna(0).rename_axis('ds').reset_index()
    df['y'] = df['y'].astype(float)

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df)
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(m, MODEL_OUT)
    print("Saved Prophet forecast model.")

if __name__ == "__main__":
    train_forecast()
