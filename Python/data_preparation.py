
import pandas as pd
import os

# Load dataset
file_path = "../Dataset/Sample - Superstore.csv"
df = pd.read_csv(file_path, encoding="latin1")

print("INITIAL DATASET")
print("Shape:", df.shape)

# Inspect dataset
print("\nFirst 5 records:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Convert date columns
df["Order Date"] = pd.to_datetime(
    df["Order Date"], errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"], errors="coerce"
)

# Remove duplicate rows
df = df.drop_duplicates()

# Handle missing values if present
categorical_cols = df.select_dtypes(
    include="object"
).columns

for col in categorical_cols:
    df[col] = df[col].fillna("Unknown")

numeric_cols = df.select_dtypes(
    include="number"
).columns

for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# Validate records
invalid_records = (
    df["Order Date"].isna()
    | df["Ship Date"].isna()
    | (df["Sales"] <= 0)
    | (df["Quantity"] <= 0)
    | (df["Discount"] < 0)
    | (df["Discount"] > 1)
    | (df["Ship Date"] < df["Order Date"])
)

print("\nInvalid records:", invalid_records.sum())

# Remove invalid records, if any
df = df.loc[~invalid_records].copy()

# Create useful analytical columns
df["Order Year"] = df["Order Date"].dt.year
df["Order Month"] = df["Order Date"].dt.month
df["Order Month Name"] = df["Order Date"].dt.strftime("%B")

df["Shipping Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

# Save cleaned dataset
output_path = "../Dataset/cleaned_dataset.csv"

df.to_csv(output_path, index=False)

print("\nFINAL DATASET")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

print("Total Sales:", round(df["Sales"].sum(), 2))
print("Total Profit:", round(df["Profit"].sum(), 2))

print("\nCleaned dataset saved successfully!")
