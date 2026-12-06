
import pandas as pd
import mlflow
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ----------------------------------
# 1. Load dataset
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco.csv"

df = pd.read_csv(DATA_PATH)

df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})


# ----------------------------------
# 2. Save categorical information
# ----------------------------------

categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

categorical_categories = {
    column: sorted(X[column].dropna().unique().tolist())
    for column in categorical_columns
}

# Apply the same known categories to the complete dataset
for column in categorical_columns:
    X[column] = pd.Categorical(
        X[column],
        categories=categorical_categories[column]
    )

# Convert categorical columns into numerical columns
X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)


# ----------------------------------
# 3. Split dataset
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ----------------------------------
# 4. Create models
# ----------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}


# ----------------------------------
# 5. MLflow experiment
# ----------------------------------

mlflow.set_experiment("Customer Churn Prediction")


# ----------------------------------
# 6. Train and evaluate models
# ----------------------------------

for name, model in models.items():

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    with mlflow.start_run(run_name=name):

        if name == "Logistic Regression":

            mlflow.log_params({
                "model": "LogisticRegression",
                "max_iter": 1000,
                "class_weight": "balanced",
                "scaler": "StandardScaler"
            })

        else:

            mlflow.log_params({
                "model": "RandomForestClassifier",
                "n_estimators": 200,
                "random_state": 42,
                "class_weight": "balanced"
            })

        # Train model
        model.fit(X_train, y_train)

        # Save Logistic Regression model
        if name == "Logistic Regression":

            MODEL_DIR = BASE_DIR / "models"
            MODEL_DIR.mkdir(parents=True, exist_ok=True)

            model_bundle = {
                "model": model,
                "feature_columns": X_train.columns.tolist(),
                "categorical_categories": categorical_categories,
                "threshold": 0.5
            }

            joblib.dump(
                model_bundle,
                MODEL_DIR / "churn_model.joblib"
            )

            print("\nLogistic Regression model saved successfully!")

        # Predictions
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Log metrics in MLflow
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print("\nAccuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))


# ----------------------------------
# 7. Threshold tuning
# ----------------------------------

print("\n" + "=" * 40)
print("THRESHOLD TUNING - LOGISTIC REGRESSION")
print("=" * 40)

lr_model = models["Logistic Regression"]

y_probability = lr_model.predict_proba(X_test)[:, 1]

for threshold_value in [0.3, 0.4, 0.5]:

    y_threshold_pred = (y_probability >= threshold_value).astype(int)

    precision = precision_score(
        y_test,
        y_threshold_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_threshold_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_threshold_pred,
        zero_division=0
    )

    print("\nThreshold:", threshold_value)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


print("\nModel training and saving completed!")
