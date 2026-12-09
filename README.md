## 🚀 Live Dashboard

**Explore the Customer Churn Analytics Dashboard here:**

👉 [Open Live Dashboard](https://aryanzunzurwad-customer-churn-mlops-dashboard-ho7pww.streamlit.app/)

The dashboard provides interactive churn analytics, customer insights, and visualizations to understand customer retention patterns.
# Customer Churn Prediction & Analytics

This project is about understanding why telecom customers leave a service and using machine learning to predict which customers may be likely to leave.

I built this project using the Telco Customer Churn dataset. Along with training machine learning models, I also worked on an API and an interactive dashboard to make the results easier to understand.

## What I worked on

- Cleaned and prepared the customer dataset using Pandas.
- Explored customer information to understand churn patterns.
- Trained Logistic Regression and Random Forest models.
- Compared the models using accuracy, precision, recall and F1-score.
- Used MLflow to track model experiments.
- Created a prediction API using FastAPI.
- Used Docker to run the API in a container.
- Built an interactive dashboard using Streamlit and Plotly.
- Added filters and charts to explore customer churn from different angles.
- Wrote API tests using Pytest.

## Dashboard Preview

I created an interactive dashboard to explore customer churn patterns and understand which customer segments have higher churn rates.

### Dashboard Overview

![Dashboard Overview](churn-dashboard-screenshots/dashboard-overview.png)

### Churn Analysis

![Churn Analysis](churn-dashboard-screenshots/churn-analysis.png)

### Churn Insights

![Churn Insights](churn-dashboard-screenshots/churn-insights.png)

## Dashboard Features

- Total customers and churned customers
- Overall churn rate
- Average monthly charges
- Churn distribution
- Churn based on contract type
- Churn based on payment method
- Monthly charges comparison
- Customer tenure analysis
- Churn patterns based on internet service and tech support
- Business recommendations based on the analysis

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- MLflow
- Docker
- Streamlit
- Plotly
- Pytest

## Dataset

I used the IBM Telco Customer Churn dataset, which contains information about 7,043 telecom customers.

The dataset includes details such as customer tenure, contract type, payment method, monthly charges, internet service and churn status.

## Run the Project Locally

Clone the repository:

```bash
git clone https://github.com/aryanzunzurwad/customer-churn-mlops.git
cd customer-churn-mlops
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run src/dashboard.py
```

To start the FastAPI application:

```bash
uvicorn src.api:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## What I Learned

While building this project, I got practical experience with data cleaning, exploratory data analysis, model training, model evaluation, API development, experiment tracking, Docker and dashboard development.

It also helped me understand how different parts of a machine learning project can work together.

---

**Project Status:** Built as a hands-on machine learning and analytics project.
