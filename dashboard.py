
import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/cleaned_telco.csv")

df = load_data()

# Dashboard title
st.title("📊 Customer Churn Analytics Dashboard")
st.markdown("### Telecom Customer Retention & Churn Analysis")

# Sidebar filters
st.sidebar.header("Dashboard Filters")

contract_options = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
selected_contract = st.sidebar.selectbox(
    "Contract Type", contract_options
)

payment_options = ["All"] + sorted(df["PaymentMethod"].dropna().unique().tolist())
selected_payment = st.sidebar.selectbox(
    "Payment Method", payment_options
)

filtered_df = df.copy()

if selected_contract != "All":
    filtered_df = filtered_df[
        filtered_df["Contract"] == selected_contract
    ]

if selected_payment != "All":
    filtered_df = filtered_df[
        filtered_df["PaymentMethod"] == selected_payment
    ]

# KPI calculations
total_customers = len(filtered_df)
churned_customers = (filtered_df["Churn"] == "Yes").sum()
churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)
avg_monthly_charges = filtered_df["MonthlyCharges"].mean()

# KPI cards
st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned_customers:,}")
col3.metric("Churn Rate", f"{churn_rate:.2f}%")
col4.metric(
    "Avg Monthly Charges",
    f"${avg_monthly_charges:.2f}" if total_customers else "$0.00"
)

st.divider()

# Churn distribution
st.subheader("Customer Churn Distribution")

churn_data = (
    filtered_df["Churn"]
    .value_counts()
    .rename_axis("Churn Status")
    .reset_index(name="Customers")
)

fig_churn = px.pie(
    churn_data,
    names="Churn Status",
    values="Customers",
    hole=0.5,
    title="Churn vs Retained Customers"
)

st.plotly_chart(fig_churn, use_container_width=True)

# Contract analysis
col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn by Contract")

    contract_data = (
        filtered_df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig_contract = px.bar(
        contract_data,
        x="Contract",
        y="Churn Rate",
        color="Contract",
        title="Churn Rate by Contract (%)"
    )

    st.plotly_chart(fig_contract, use_container_width=True)

with col2:
    st.subheader("Churn by Payment Method")

    payment_data = (
        filtered_df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig_payment = px.bar(
        payment_data,
        x="PaymentMethod",
        y="Churn Rate",
        color="PaymentMethod",
        title="Churn Rate by Payment Method (%)"
    )

    st.plotly_chart(fig_payment, use_container_width=True)

# Monthly charges analysis
st.subheader("Monthly Charges vs Churn")

fig_charges = px.box(
    filtered_df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges Distribution"
)

st.plotly_chart(fig_charges, use_container_width=True)

# Customer tenure analysis
st.subheader("Customer Tenure Analysis")

tenure_data = (
    filtered_df.groupby("Churn")["tenure"]
    .mean()
    .reset_index()
    .rename(columns={"tenure": "Average Tenure"})
)

fig_tenure = px.bar(
    tenure_data,
    x="Churn",
    y="Average Tenure",
    color="Churn",
    title="Average Customer Tenure by Churn Status"
)

st.plotly_chart(fig_tenure, use_container_width=True)

# Customer data preview
with st.expander("View Customer Dataset"):
    st.dataframe(filtered_df, use_container_width=True)

st.caption("Customer Churn Prediction Platform | Built with Python, Streamlit & Plotly")


# Churn Risk Insights
st.divider()
st.header("Churn Risk Insights")

if not filtered_df.empty:

    col1, col2 = st.columns(2)

    # Churn by Internet Service
    internet_risk = (
        filtered_df.groupby("InternetService")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    with col1:
        st.subheader("Churn by Internet Service")
        fig_internet = px.bar(
            internet_risk,
            x="InternetService",
            y="Churn Rate",
            color="InternetService",
            title="Churn Rate by Internet Service (%)",
            text_auto=".1f"
        )
        st.plotly_chart(fig_internet, use_container_width=True)

    # Churn by Tech Support
    support_risk = (
        filtered_df.groupby("TechSupport")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    with col2:
        st.subheader("Churn by Tech Support")
        fig_support = px.bar(
            support_risk,
            x="TechSupport",
            y="Churn Rate",
            color="TechSupport",
            title="Churn Rate by Tech Support (%)",
            text_auto=".1f"
        )
        st.plotly_chart(fig_support, use_container_width=True)

    st.info(
        "Business Insight: Compare churn rates across customer "
        "segments to identify groups that may need better retention strategies."
    )

else:
    st.warning("No customer records available for the selected filters.")

# Business Recommendations
st.divider()
st.header("Business Recommendations")

st.markdown("""
1. **Fiber Optic Customers:** Investigate service quality,
   pricing and customer complaints to improve retention.

2. **Customers Without Tech Support:** Promote technical
   support plans and improve customer assistance.

3. **Customer Retention:** Prioritize retention campaigns
   for customer segments with higher historical churn rates.

4. **Monitor Churn:** Track churn rates regularly across
   contract types, payment methods and service categories.
""")

