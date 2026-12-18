
import streamlit as st
import pandas as pd
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BearingGuard AI",
    page_icon="⚙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

ALERT_LEVELS = ["Normal", "Warning", "Critical"]


# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    file_path = DATA_DIR / "bearing3_alert_results.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Alert results not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        format="%Y.%m.%d.%H.%M.%S",
        errors="coerce"
    )

    data = data.sort_values(
        "timestamp",
        na_position="last"
    ).reset_index(drop=True)

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


if df.empty:
    st.error("The alert results file contains no observations.")
    st.stop()


required_columns = [
    "timestamp",
    "ch5_rms",
    "ch6_rms",
    "IF_prediction",
    "AE_prediction",
    "IF_score",
    "AE_error",
    "alert_level"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        f"Missing columns in alert results: {missing_columns}"
    )
    st.stop()


# ==================================================
# 3. COMMON CALCULATIONS
# ==================================================

total = len(df)

normal = int((df["alert_level"] == "Normal").sum())
warning = int((df["alert_level"] == "Warning").sum())
critical = int((df["alert_level"] == "Critical").sum())

latest = df.iloc[-1]
latest_status = latest["alert_level"]

if_anomalies = int((df["IF_prediction"] == -1).sum())
ae_anomalies = int((df["AE_prediction"] == -1).sum())

agreement = (
    df["IF_prediction"] == df["AE_prediction"]
).mean() * 100

both_anomaly = int(
    (
        (df["IF_prediction"] == -1) &
        (df["AE_prediction"] == -1)
    ).sum()
)

if_only = int(
    (
        (df["IF_prediction"] == -1) &
        (df["AE_prediction"] == 1)
    ).sum()
)

ae_only = int(
    (
        (df["IF_prediction"] == 1) &
        (df["AE_prediction"] == -1)
    ).sum()
)

both_normal = int(
    (
        (df["IF_prediction"] == 1) &
        (df["AE_prediction"] == 1)
    ).sum()
)


# ==================================================
# 4. HEADER
# ==================================================

st.title("⚙️ BearingGuard AI")

st.subheader(
    "AI-Based Industrial Bearing Anomaly Detection System"
)

st.caption(
    "NASA IMS Bearing Dataset | Bearing 3 | "
    "Isolation Forest + Deep Learning Autoencoder"
)

st.divider()


# ==================================================
# 5. SIDEBAR
# ==================================================

st.sidebar.title("⚙️ BearingGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Vibration Trends",
        "Anomaly Timeline",
        "Model Comparison",
        "Anomaly Alerts"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")

st.sidebar.write("Dataset: NASA IMS")
st.sidebar.write("Bearing: Bearing 3")
st.sidebar.write("Models: Isolation Forest + Autoencoder")
st.sidebar.write(f"Observations: {total}")

st.sidebar.divider()

st.sidebar.info(
    "This dashboard uses unsupervised machine learning "
    "to identify unusual bearing vibration patterns."
)


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.header("Bearing Health Overview")

    # Main metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Observations", total)
    col2.metric("Normal", normal)
    col3.metric("Warning", warning)
    col4.metric("Critical", critical)

    st.divider()

    # Latest bearing status

    st.subheader("Latest Bearing Health Status")

    if latest_status == "Normal":
        st.success("BEARING STATUS: NORMAL")

    elif latest_status == "Warning":
        st.warning("BEARING STATUS: WARNING")

    else:
        st.error("BEARING STATUS: CRITICAL")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Channel 5 RMS",
        f"{latest['ch5_rms']:.4f}"
    )

    col2.metric(
        "Channel 6 RMS",
        f"{latest['ch6_rms']:.4f}"
    )

    col3.metric(
        "Latest Alert",
        str(latest_status)
    )

    if pd.notna(latest["timestamp"]):
        st.caption(
            f"Latest observation: {latest['timestamp']}"
        )

    st.info(
        "Critical means both models detected an anomaly. "
        "It indicates unusual vibration behaviour, "
        "not confirmed mechanical failure."
    )

    st.divider()

    # Alert distribution

    st.subheader("Alert Distribution")

    alert_counts = (
        df["alert_level"]
        .value_counts()
        .reindex(ALERT_LEVELS, fill_value=0)
    )

    st.bar_chart(alert_counts)

    # Recent observations

    st.subheader("Recent Bearing Observations")

    st.dataframe(
        df[
            [
                "timestamp",
                "ch5_rms",
                "ch6_rms",
                "IF_prediction",
                "AE_prediction",
                "alert_level"
            ]
        ].tail(10).sort_values(
            "timestamp",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )


# ==================================================
# PAGE 2: VIBRATION TRENDS
# ==================================================

elif page == "Vibration Trends":

    st.header("Bearing Vibration Analysis")

    st.write(
        "Monitor vibration RMS values across "
        "the chronological test observations."
    )

    # Channel RMS

    st.subheader("Channel 5 and Channel 6 RMS")

    vibration = df.set_index("timestamp")[
        ["ch5_rms", "ch6_rms"]
    ]

    st.line_chart(
        vibration,
        height=400
    )

    st.caption(
        "RMS (Root Mean Square) represents the "
        "overall vibration signal magnitude."
    )

    st.divider()

    # Isolation Forest score

    st.subheader("Isolation Forest Anomaly Score")

    st.line_chart(
        df.set_index("timestamp")[["IF_score"]],
        height=300
    )

    st.caption(
        "Negative Isolation Forest scores indicate "
        "observations classified as anomalies by "
        "the fitted model's decision rule."
    )

    st.divider()

    # Autoencoder error

    st.subheader("Autoencoder Reconstruction Error")

    st.line_chart(
        df.set_index("timestamp")[["AE_error"]],
        height=300
    )

    st.caption(
        "Higher reconstruction error means the "
        "observation differs more from patterns "
        "learned by the Autoencoder."
    )


# ==================================================
# PAGE 3: ANOMALY TIMELINE
# ==================================================

elif page == "Anomaly Timeline":

    st.header("Chronological Anomaly Timeline")

    st.write(
        "Observe how Normal, Warning and Critical "
        "alerts are distributed across the test period."
    )

    # Divide observations into 10 chronological sections

    timeline_data = df.copy().reset_index(drop=True)

    timeline_data["Period"] = (
        timeline_data.index * 10 // len(timeline_data)
    ) + 1

    timeline_counts = (
        timeline_data
        .groupby(["Period", "alert_level"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ALERT_LEVELS, fill_value=0)
    )

    timeline_counts.index = [
        f"Section {i}" for i in timeline_counts.index
    ]

    st.subheader("Alert Counts Across Test Period")

    st.line_chart(
        timeline_counts,
        height=400
    )

    st.caption(
        "Each section represents approximately 10% "
        "of the observations in chronological order."
    )

    st.divider()

    # Alert percentage

    st.subheader("Alert Percentage by Section")

    timeline_percentage = (
        timeline_counts.div(
            timeline_counts.sum(axis=1),
            axis=0
        ) * 100
    )

    st.line_chart(
        timeline_percentage,
        height=350
    )

    st.caption(
        "Percentages show the share of observations "
        "in each section assigned to each alert level."
    )

    st.divider()

    # Timeline table

    st.subheader("Timeline Summary")

    st.dataframe(
        timeline_counts,
        width="stretch"
    )

    st.info(
        "An increase in anomaly alerts indicates that "
        "the observed vibration patterns differ from "
        "the learned baseline. It does not independently "
        "prove physical bearing failure."
    )


# ==================================================
# PAGE 4: MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    st.write(
        "Compare the anomaly predictions generated "
        "by Isolation Forest and the Autoencoder."
    )

    # Model metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Isolation Forest Anomalies",
        if_anomalies
    )

    col2.metric(
        "Autoencoder Anomalies",
        ae_anomalies
    )

    col3.metric(
        "Model Agreement",
        f"{agreement:.2f}%"
    )

    st.divider()

    # Anomaly comparison

    st.subheader("Anomaly Detection Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Isolation Forest",
            "Autoencoder"
        ],
        "Anomalies": [
            if_anomalies,
            ae_anomalies
        ]
    }).set_index("Model")

    st.bar_chart(comparison)

    st.divider()

    # Agreement categories

    st.subheader("Prediction Agreement")

    agreement_table = pd.DataFrame({
        "Category": [
            "Both Anomaly",
            "Isolation Forest Only",
            "Autoencoder Only",
            "Both Normal"
        ],
        "Observations": [
            both_anomaly,
            if_only,
            ae_only,
            both_normal
        ]
    })

    st.dataframe(
        agreement_table,
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        agreement_table.set_index("Category")
    )

    st.caption(
        "Model agreement measures matching predictions. "
        "It is not the same as accuracy because "
        "verified ground-truth labels are unavailable."
    )


# ==================================================
# PAGE 5: ANOMALY ALERTS
# ==================================================

elif page == "Anomaly Alerts":

    st.header("Bearing Anomaly Alerts")

    st.write(
        "Filter and inspect individual bearing observations."
    )

    # Alert filter

    selected_alert = st.selectbox(
        "Filter by Alert Level",
        [
            "All",
            "Normal",
            "Warning",
            "Critical"
        ]
    )

    if selected_alert == "All":

        filtered = df.copy()

    else:

        filtered = df[
            df["alert_level"] == selected_alert
        ].copy()

    st.write(
        f"Showing {len(filtered)} observations"
    )

    # Alert records

    st.dataframe(
        filtered[
            [
                "timestamp",
                "ch5_rms",
                "ch6_rms",
                "IF_score",
                "AE_error",
                "alert_level"
            ]
        ].sort_values(
            "timestamp",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # CSV download

    st.subheader("Export Alert Report")

    st.download_button(
        label="Download Alert Report (CSV)",
        data=filtered.to_csv(index=False),
        file_name="bearingguard_alert_report.csv",
        mime="text/csv"
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "BearingGuard AI | Predictive Maintenance "
    "Research Project | AI & Data Science"
)

st.caption(
    "Research prototype using the NASA IMS dataset. "
    "Model-generated alerts are not verified failure diagnoses."
)
