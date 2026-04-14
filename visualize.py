import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("Housing.csv")

print("First 5 rows")
print(df.head())

print("\nDataset Info")
print(df.info())

print("\nMissing values")
print(df.isnull().sum())


# -----------------------------
# 2. Handle missing values
# -----------------------------
# numerical columns → median
num_cols = df.select_dtypes(include=np.number).columns
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# categorical columns → mode
cat_cols = df.select_dtypes(include="object").columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)


# -----------------------------
# 3. Remove duplicates
# -----------------------------
df.drop_duplicates(inplace=True)


# -----------------------------
# 4. Fix categorical values
# -----------------------------
for col in cat_cols:
    df[col] = df[col].str.lower()


# -----------------------------
# 5. Detect outliers (optional)
# -----------------------------
plt.figure()
sns.boxplot(y=df["price"])
plt.title("Price Outliers")
plt.show()


# -----------------------------
# 6. Price Distribution
# -----------------------------
plt.figure()
plt.hist(df["price"], bins=30)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()


# -----------------------------
# 7. Area vs Price
# -----------------------------
plt.figure()
plt.scatter(df["area"], df["price"])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.show()


# -----------------------------
# 8. Bedrooms vs Price
# -----------------------------
plt.figure()
sns.boxplot(x="bedrooms", y="price", data=df)
plt.title("Bedrooms vs Price")
plt.show()


# -----------------------------
# 9. Bathrooms vs Price
# -----------------------------
plt.figure()
sns.boxplot(x="bathrooms", y="price", data=df)
plt.title("Bathrooms vs Price")
plt.show()


# -----------------------------
# 10. Furnishingstatus vs Price
# -----------------------------
plt.figure()
sns.boxplot(x="furnishingstatus", y="price", data=df)
plt.title("Furnishing Status vs Price")
plt.show()


# -----------------------------
# 11. Airconditioning vs Price
# -----------------------------
plt.figure()
sns.boxplot(x="airconditioning", y="price", data=df)
plt.title("Airconditioning vs Price")
plt.show()


# -----------------------------
# 12. Parking vs Price
# -----------------------------
plt.figure()
sns.boxplot(x="parking", y="price", data=df)
plt.title("Parking vs Price")
plt.show()


# -----------------------------
# 13. Correlation Heatmap
# -----------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()


# -----------------------------
# 14. Pairplot (full relationship)
# -----------------------------
sns.pairplot(df)
plt.show()


# -----------------------------
# 15. Meaningful Insights (mean price)
# -----------------------------
print("\nPrice by furnishing status")
print(df.groupby("furnishingstatus")["price"].mean())

print("\nPrice by airconditioning")
print(df.groupby("airconditioning")["price"].mean())

print("\nPrice by bedrooms")
print(df.groupby("bedrooms")["price"].mean())

print("\nPrice by bathrooms")
print(df.groupby("bathrooms")["price"].mean())