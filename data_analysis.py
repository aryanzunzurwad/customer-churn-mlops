
import pandas as pd
from pathlib import Path

# 1. Dataset ka path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

# 2. CSV file read karna
df = pd.read_csv(DATA_PATH)

# 3. Dataset ki basic information
print("\n========== DATASET OVERVIEW ==========")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# 4. Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 5. First 5 records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# 6. Data types and non-null values
print("\n========== DATA INFORMATION ==========")
df.info()

# 7. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 8. Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

# 9. Churn distribution
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

# 10. Churn percentage
print("\n========== CHURN PERCENTAGE ==========")
print(df["Churn"].value_counts(normalize=True) * 100)
# 11. TotalCharges ko numeric mein convert karna
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 12. Missing TotalCharges ko 0 se fill karna
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 13. Final validation
print("\n========== AFTER PREPROCESSING ==========")
print("Missing values:", df["TotalCharges"].isnull().sum())
print("TotalCharges data type:", df["TotalCharges"].dtype)
print("Total records:", df.shape[0])

# 14. Cleaned dataset save karna
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved at:", OUTPUT_PATH)