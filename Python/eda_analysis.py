
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv(
    "../Dataset/cleaned_dataset.csv",
    parse_dates=["Order Date", "Ship Date"]
)

# Create output folder
os.makedirs("../Visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------
# 1. DESCRIPTIVE STATISTICS
# --------------------------------

print("\nDESCRIPTIVE STATISTICS")
print(df[["Sales", "Quantity", "Discount", "Profit"]].describe())

print("\nTotal Sales:", df["Sales"].sum())
print("Total Profit:", df["Profit"].sum())
print("Total Orders:", df["Order ID"].nunique())
print("Total Customers:", df["Customer ID"].nunique())

# --------------------------------
# 2. MONTHLY SALES TREND
# --------------------------------

monthly_sales = (
    df.groupby(df["Order Date"].dt.to_period("M"))["Sales"]
    .sum()
)

plt.figure(figsize=(12, 5))
monthly_sales.index = monthly_sales.index.astype(str)

monthly_sales.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig("../Visualizations/monthly_sales_trend.png")
plt.show()

# --------------------------------
# 3. CATEGORY-WISE SALES
# --------------------------------

category_sales = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8, 5))
category_sales.plot(kind="bar")
plt.title("Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../Visualizations/category_sales.png")
plt.show()

# --------------------------------
# 4. REGIONAL SALES
# --------------------------------

region_sales = df.groupby("Region")["Sales"].sum()

plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../Visualizations/regional_sales.png")
plt.show()

# --------------------------------
# 5. CUSTOMER SEGMENT ANALYSIS
# --------------------------------

segment_sales = df.groupby("Segment")["Sales"].sum()

plt.figure(figsize=(7, 7))
plt.pie(
    segment_sales,
    labels=segment_sales.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Sales Distribution by Customer Segment")
plt.tight_layout()
plt.savefig("../Visualizations/customer_segments.png")
plt.show()

# --------------------------------
# 6. SUB-CATEGORY PROFIT ANALYSIS
# --------------------------------

subcategory_profit = (
    df.groupby("Sub-Category")["Profit"]
    .sum()
    .sort_values()
)

plt.figure(figsize=(11, 6))
subcategory_profit.plot(kind="bar")
plt.title("Profit by Product Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Total Profit")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../Visualizations/subcategory_profit.png")
plt.show()

# --------------------------------
# 7. CORRELATION ANALYSIS
# --------------------------------

correlation = df[
    ["Sales", "Quantity", "Discount", "Profit"]
].corr()

print("\nCORRELATION MATRIX")
print(correlation)

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Sales, Profit, Quantity and Discount")
plt.tight_layout()
plt.savefig("../Visualizations/correlation_heatmap.png")
plt.show()

# --------------------------------
# 8. OUTLIER DETECTION
# --------------------------------

print("\nOUTLIER DETECTION USING IQR")

for col in ["Sales", "Quantity", "Discount", "Profit"]:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print(f"\n{col}:")
    print("Lower limit:", round(lower_limit, 2))
    print("Upper limit:", round(upper_limit, 2))
    print("Outlier count:", len(outliers))

# Boxplot for outlier visualization
plt.figure(figsize=(10, 6))
sns.boxplot(data=df[["Sales", "Quantity", "Discount", "Profit"]])
plt.title("Outlier Detection Using Boxplots")
plt.tight_layout()
plt.savefig("../Visualizations/outlier_boxplots.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All charts saved in Visualizations folder.")
