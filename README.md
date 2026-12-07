Customer Churn Prediction

I built this project to see what it takes to go from a messy dataset to something that actually runs as a service. It predicts whether a telecom customer is likely to leave, and wraps the model in an API you can send requests to.

Why I made it

Losing customers is expensive, and companies would rather spot the ones at risk early than find out after they've gone. I wanted to try solving that problem end to end instead of stopping at a notebook: clean the data, train a model, serve it, and package it so it runs the same on any machine.

Dataset

I used the IBM Telco Customer Churn dataset (7,043 customers, 21 columns). It covers demographics, the services each person has, contract type, and billing details. The target is Churn.

What I did
Cleaned the data and explored it to see what correlated with churn (contract type and tenure stood out)
Built a few extra features during preparation
Trained Logistic Regression and Random Forest and compared them
Tracked the experiments with MLflow so I could compare runs
Built a FastAPI endpoint with Pydantic validation for the inputs
Wrote Pytest tests for the API
Packaged everything in Docker
Results
Model	Accuracy	Recall	F1
Logistic Regression	74.02%	78.61%	61.64%
Random Forest	78.71%	48.66%	54.82%

Random Forest had the better accuracy, but I didn't pick it by that number alone. For churn, missing a customer who actually leaves is the costly mistake, so recall matters more. Logistic Regression caught about 79% of churners compared to about 49% for Random Forest, which made it the more useful model here despite the lower accuracy.

Using the API

Send a POST request to /predict with a customer's details and you get back a churn prediction along with a probability. Once the app is running, the interactive docs are at /docs.

Running it

The app is containerized, so you can build and run it with Docker instead of setting up the environment by hand.

Files
api.py: the FastAPI app
data_analysis.py: cleaning and EDA
feature_engineering.py: feature preparation
train_model.py: training and evaluation
test_api.py: API tests
churn_model.joblib: the saved model
Dockerfile and requirements.txt: setup
What I'd like to add next
A Power BI dashboard for the churn analysis
Monitoring to catch the model getting worse over time
Cloud deployment
Automatic retraining
About me

I'm Aryan Zunzurwad, a B.Tech Computer Science student. This is a personal project for learning and my portfolio.
