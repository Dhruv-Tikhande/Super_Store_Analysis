# scripts/02_train_clustering.py
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

CUSTOMER_CSV = "data/customer_summary.csv"
MODEL_OUT = "models/kmeans_customers.joblib"
SCALER_OUT = "models/kmeans_scaler.joblib"

def train_kmeans(n_clusters=4):
    df = pd.read_csv(CUSTOMER_CSV)
    features = ['total_sales', 'total_profit', 'total_qty', 'avg_discount']
    X = df[features].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(Xs)

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(kmeans, MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)
    df.to_csv("data/customer_summary_with_clusters.csv", index=False)
    print("Saved kmeans model and scaler.")

if __name__ == "__main__":
    train_kmeans(4)
