
import joblib
from pathlib import Path
from pydantic import BaseModel
import pandas as pd
from fastapi import FastAPI

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
threshold = model_bundle["threshold"]

print("Churn model loaded successfully!")

# Create API
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API to predict customer churn",
    version="1.0"
)

# Home endpoint
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }

# Prediction endpoint
@app.post("/predict")
def predict(data: CustomerData):

    input_df = pd.DataFrame([data.model_dump()])

    input_df = pd.get_dummies(
        input_df,
        drop_first=True,
        dtype=int
    )

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    probability = model.predict_proba(input_df)[0][1]

    prediction = int(probability >= threshold)

    return {
        "churn_prediction": prediction,
        "churn_probability": round(float(probability), 4),
        "result": "Customer will churn" if prediction == 1 else "Customer will not churn"
    }
