import pandas as pd

df = pd.read_csv('data/raw.csv')

clean_df = df[df['amount'] >= 0]

clean_df.to_csv('data/clean.csv', index=False)
print(f"Cleaned data saved. Kept {len(clean_df)} out of {len(df)} rows.")
