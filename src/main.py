import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


# Get the folder where this script is saved
BASE_DIR = Path(__file__).resolve().parent

# Try a few common locations for the dataset
possible_data_paths = [
    BASE_DIR / "customer_data.csv",
    BASE_DIR / "2911780-customer_data.csv",
    BASE_DIR / "data" / "customer_data.csv",
    BASE_DIR.parent / "data" / "customer_data.csv",
]

DATA_PATH = next((path for path in possible_data_paths if path.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError(
        "Dataset file was not found. Put customer_data.csv in the same folder "
        "as main.py, or inside a data folder."
    )

# Save the cleaned file in the same folder as this script
OUTPUT_PATH = BASE_DIR / "df_cleaned.csv"

print(f"Reading data from: {DATA_PATH}")

# Load the dataset
df = pd.read_csv(DATA_PATH)


# Show basic information about the dataset
print("Information about columns\n")
print(df.info())


# Check missing values in each column
print("\nMissing values in every column\n")
print(df.isnull().sum())


# Check duplicated rows
print("\nNumber of duplicated rows:", df.duplicated().sum())


# Fill missing values.
# Numeric columns are filled with the median because it is safer with outliers.
# Non-numeric columns are filled with the most common value.
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in [np.float64, np.int64]:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val}")
        else:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in '{col}' with mode: {mode_val}")


# Select numeric columns for outlier checking
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print("\nNumeric columns:")
print(numeric_cols)


# Calculate z-scores to get an idea about extreme values
z_scores = np.abs(stats.zscore(df[numeric_cols]))
outliers = (z_scores > 3).sum(axis=0)

print("\nNumber of outliers using Z-score greater than 3:")
print(pd.Series(outliers, index=numeric_cols))


# Cap outliers using the 1st and 99th percentiles.
# This keeps the rows but limits very extreme values.
for col in numeric_cols:
    lower = df[col].quantile(0.01)
    upper = df[col].quantile(0.99)

    df[col] = np.where(df[col] < lower, lower, df[col])
    df[col] = np.where(df[col] > upper, upper, df[col])

    print(f"Capped outliers in '{col}' between {lower} and {upper}")


# Convert any text columns into numeric codes
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].astype("category").cat.codes
        print(f"Encoded column '{col}' successfully")


# Save the cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print(f"\nCleaned data saved successfully in: {OUTPUT_PATH}")


# Income distribution
plt.figure(figsize=(6, 4))
plt.hist(df["Income"], bins=30, color="skyblue")
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# Tenure compared with churn status
plt.figure(figsize=(6, 4))
sns.boxplot(x="ChurnStatus", y="Tenure", data=df)
plt.title("Tenure vs ChurnStatus")
plt.xlabel("ChurnStatus")
plt.ylabel("Tenure")
plt.tight_layout()
plt.show()


# Product type count
plt.figure(figsize=(6, 4))
df["ProductType"].value_counts().plot(kind="bar", color="orange")
plt.title("Product Type Counts")
plt.xlabel("ProductType")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# Correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()