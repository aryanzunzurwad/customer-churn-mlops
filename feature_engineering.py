
import pandas as pd
from pathlib import Path

# 1. Project folder ka path
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Cleaned dataset load karna
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco.csv"
df = pd.read_csv(DATA_PATH)

# 3. Customer ID remove karna
df = df.drop(columns=["customerID"])

# 4. Features aur target separate karna
X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\n========== FEATURE ENGINEERING ==========")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# 5. Categorical Encoding
X_encoded = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# 6. Encoding validation
print("\n========== AFTER ENCODING ==========")
print("Original features:", X.shape)
print("Encoded features:", X_encoded.shape)

print("\nEncoded columns:")
print(X_encoded.columns.tolist())

print("\nData types:")
print(X_encoded.dtypes.value_counts())


# 7. Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
