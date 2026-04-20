import argparse
import os

import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)


parser = argparse.ArgumentParser()
parser.add_argument("--n_rows", type=int, default=1000)
parser.add_argument("--fraud_rate", type=float, default=0.1)
parser.add_argument("--negative_count", type=int, default=50)
args = parser.parse_args()

data = {
    "transaction_id": range(1, args.n_rows+1),
    "amount": np.random.normal(loc=150, scale=80, size=args.n_rows),
    "is_fraud": np.random.choice([0, 1], p=[1 - args.fraud_rate, args.fraud_rate], size=args.n_rows)
}

df = pd.DataFrame(data)

indices = df[df['is_fraud'] == 0].index
random_indices = np.random.choice(indices, size=args.negative_count, replace=False)
df.loc[random_indices, 'amount'] = np.random.uniform(-100, -10, size=args.negative_count)

df.to_csv("data/raw.csv", index=False)

print(f"Generated data/raw.csv with {args.n_rows} rows with {args.negative_count} negative samples.")
