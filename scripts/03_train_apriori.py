# scripts/03_train_apriori.py
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import pickle
import os

DF_IN = "data/clean_superstore.csv"
OUT_RULES = "models/apriori_rules.pkl"

def train_apriori(min_support=0.01, min_confidence=0.1):
    df = pd.read_csv(DF_IN, parse_dates=['Order Date'])
    # Create basket matrix: rows = Order ID, columns = Sub-Category (more meaningful than individual products)
    basket = (df.groupby(['Order ID', 'Sub-Category'])['Quantity']
                .sum().unstack().fillna(0))
    basket_sets = basket.map(lambda x: x > 0).astype(bool)

    frequent = apriori(basket_sets, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    os.makedirs(os.path.dirname(OUT_RULES), exist_ok=True)
    with open(OUT_RULES, "wb") as f:
        pickle.dump({'rules': rules, 'freq': frequent}, f)
    print("Saved apriori rules (count=%d)" % len(rules))

if __name__ == "__main__":
    train_apriori()
