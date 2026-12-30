
import streamlit as st
import pandas as pd
import plotly.express as px

from dashboard.db_connection import (
    test_database_connection,
    get_prediction_records,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Real-Time Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Real-Time Credit Card Fraud Detection")
st.caption("Live monitoring dashboard powered by PostgreSQL and XGBoost.")


# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------

st.sidebar.header("Dashboard Controls")

auto_refresh = st.sidebar.checkbox(
    "Auto-refresh",
    value=False,
)

refresh_interval = st.sidebar.selectbox(
    "Refresh interval (seconds)",
    [5, 10, 30, 60],
    index=1,
)

if st.sidebar.button("Refresh Now"):
    st.rerun()


# --------------------------------------------------
# DASHBOARD RENDERING
# --------------------------------------------------

@st.fragment(
    run_every=refresh_interval if auto_refresh else None
)
def render_dashboard():

    # DATABASE CONNECTION
    try:
        if not test_database_connection():
            st.error("PostgreSQL connection failed.")
            return

        df = get_prediction_records()

    except Exception as error:
        st.error(f"Database error: {error}")
        return

    if df.empty:
        st.warning("No prediction records found.")
        return

    # DATA PREPARATION
    current_time = pd.Timestamp.now().strftime("%H:%M:%S")

    st.info(
    f"🔄 Last dashboard refresh: {current_time}"
    )

    df["created_at"] = pd.to_datetime(df["created_at"])

    total_transactions = len(df)

    fraud_count = int(
        (df["prediction_label"] == "fraud").sum()
    )

    legitimate_count = int(
        (df["prediction_label"] == "legitimate").sum()
    )

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions > 0
        else 0
    )

    average_fraud_probability = (
        df["fraud_probability"].mean() * 100
    )

    # SUMMARY METRICS
    st.subheader("Transaction Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}",
    )

    col2.metric(
        "Fraud Detected",
        f"{fraud_count:,}",
    )

    col3.metric(
        "Legitimate",
        f"{legitimate_count:,}",
    )

    col4.metric(
        "Fraud Rate",
        f"{fraud_rate:.2f}%",
    )

    st.divider()

    # CHARTS
    st.subheader("Fraud Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Fraud vs Legitimate Transactions**")

        label_counts = pd.DataFrame({
            "Prediction": ["Fraud", "Legitimate"],
            "Count": [fraud_count, legitimate_count],
        })

        fig_pie = px.pie(
            label_counts,
            names="Prediction",
            values="Count",
            hole=0.45,
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True,
        )

    with chart_col2:
        st.markdown("**Fraud Probability Distribution**")

        fig_hist = px.histogram(
            df,
            x="fraud_probability",
            color="prediction_label",
            nbins=20,
            labels={
                "fraud_probability": "Fraud Probability",
                "prediction_label": "Prediction",
            },
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True,
        )

    # RECENT TRANSACTIONS
    st.divider()

    st.subheader("Recent Transactions")

    display_columns = [
        "transaction_id",
        "model_name",
        "model_version",
        "fraud_probability",
        "decision_threshold",
        "prediction_label",
        "created_at",
    ]

    st.dataframe(
        df[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    # HIGH-RISK TRANSACTIONS
    st.divider()

    st.subheader("🚨 High-Risk Transactions")

    high_risk = df[
        df["prediction_label"] == "fraud"
    ].copy()

    high_risk = high_risk.sort_values(
        "fraud_probability",
        ascending=False,
    )

    if high_risk.empty:
        st.success("No fraud predictions found.")

    else:
        st.dataframe(
            high_risk[
                [
                    "transaction_id",
                    "fraud_probability",
                    "decision_threshold",
                    "created_at",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    # FOOTER
    st.divider()

    st.caption(
        f"Model: {df['model_name'].iloc[0]} | "
        f"Version: {df['model_version'].iloc[0]} | "
        f"Average fraud probability: "
        f"{average_fraud_probability:.2f}%"
    )


# Run the dashboard fragment
render_dashboard()
