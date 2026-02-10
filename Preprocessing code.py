# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np

file_path = "/content/traffic dataset.csv"
df = pd.read_csv(file_path)

print("Initial Shape:", df.shape)
print(df.info())

# 0. Drop Trip_ID as it's a unique identifier and not a feature
df = df.drop('Trip_ID', axis=1)

# 1. Remove duplicate rows
df = df.drop_duplicates()

# 2. Handle missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# 3. Convert date/time columns (if present) - Removed for this dataset as 'time_of_day' is categorical.
# If there were actual datetime columns, this section would be refined to parse them correctly.

# 4. Remove outliers using IQR method
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

# 5. Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# 6. Reset index
df.reset_index(drop=True, inplace=True)

print("Final Shape:", df.shape)
print(df.head())

# 7. Save cleaned dataset
df.to_csv("/content/delhi_traffic_features_cleaned.csv", index=False)