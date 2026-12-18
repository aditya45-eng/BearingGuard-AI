
import pandas as pd
import numpy as np
from pathlib import Path

data_dir = Path("data/processed")

# Load both model outputs
if_results = pd.read_csv(
    data_dir / "bearing3_test_if_results.csv"
)

ae_results = pd.read_csv(
    data_dir / "bearing3_test_ae_results.csv"
)

original = pd.read_csv(
    data_dir / "1st_test_features.csv"
)

test_start = int(len(original) * 0.80)
test_data = original.iloc[test_start:].reset_index(drop=True)

# Compare predictions
df = pd.DataFrame({
    "timestamp": test_data["timestamp"],
    "ch5_rms": test_data["ch5_rms"],
    "ch6_rms": test_data["ch6_rms"],
    "IF_prediction": if_results["prediction"],
    "AE_prediction": ae_results["prediction"],
    "IF_score": if_results["anomaly_score"],
    "AE_error": ae_results["reconstruction_error"]
})

# Agreement analysis
if_anomalies = df["IF_prediction"] == -1
ae_anomalies = df["AE_prediction"] == -1

both_anomaly = if_anomalies & ae_anomalies
if_only = if_anomalies & ~ae_anomalies
ae_only = ~if_anomalies & ae_anomalies
both_normal = ~if_anomalies & ~ae_anomalies

print("=" * 65)
print("ISOLATION FOREST VS AUTOENCODER")
print("=" * 65)

print("Total test observations:", len(df))
print("\nPREDICTION AGREEMENT")
print("Both detect anomaly:", int(both_anomaly.sum()))
print("Only Isolation Forest:", int(if_only.sum()))
print("Only Autoencoder:", int(ae_only.sum()))
print("Both detect normal:", int(both_normal.sum()))

agreement = (df["IF_prediction"] == df["AE_prediction"]).mean() * 100

print("\nOverall agreement:", round(agreement, 2), "%")

print("\nANOMALY RATES")
print("Isolation Forest:", round(if_anomalies.mean() * 100, 2), "%")
print("Autoencoder:", round(ae_anomalies.mean() * 100, 2), "%")

# Save comparison
df["agreement"] = np.where(
    df["IF_prediction"] == df["AE_prediction"],
    "Agree",
    "Disagree"
)

df.to_csv(
    data_dir / "bearing3_model_comparison.csv",
    index=False
)

print("\nFIRST 10 DISAGREEMENTS")

print(
    df[df["agreement"] == "Disagree"]
    .head(10)
    .to_string(index=False)
)

print("\nComparison saved successfully!")
