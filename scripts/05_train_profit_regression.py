# scripts/05_train_profit_regression.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

DF_IN = "data/clean_superstore.csv"
MODEL_OUT = "models/profit_model.joblib"
SCALER_OUT = "models/profit_scaler.joblib"  # if using scaling

def train_profit_model():
    df = pd.read_csv(DF_IN, parse_dates=['Order Date'])
    # Select features and simple OHE for categorical
    # Use Category, Sub-Category, Region as categorical
    cat_cols = ['Category', 'Sub-Category', 'Region']
    num_cols = ['Sales', 'Quantity', 'Discount']
    X_num = df[num_cols].fillna(0)
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_cat = ohe.fit_transform(df[cat_cols].fillna('NA'))
    import numpy as np
    X = np.hstack([X_num.values, X_cat])
    y = df['Profit'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump({'model': rf, 'ohe': ohe, 'num_cols': num_cols}, MODEL_OUT)
    print("Saved profit regression model")

if __name__ == "__main__":
    train_profit_model()
