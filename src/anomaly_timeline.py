
import pandas as pd
import numpy as np

from pathlib import Path

data_dir = Path("data/processed")

results = pd.read_csv(
    data_dir / "bearing3_test_if_results.csv"
)

features = pd.read_csv(
    data_dir / "bearing3_test_scaled.csv"
)

# Combine results with original RMS values
original = pd.read_csv(
    data_dir / "1st_test_features.csv"
)

test_start = int(len(original) * 0.80)

test_original = original.iloc[test_start:].reset_index(drop=True)

df = pd.DataFrame({
    "timestamp": test_original["timestamp"],
    "ch5_rms": test_original["ch5_rms"],
    "ch6_rms": test_original["ch6_rms"],
    "anomaly_score": results["anomaly_score"],
    "prediction": results["prediction"]
})

# Divide test period into 10 chronological sections
df["section"] = np.minimum(
    df.index * 10 // len(df), 9
)

summary = df.groupby("section").agg(
    snapshots=("prediction", "count"),
    anomalies=("prediction", lambda x: (x == -1).sum()),
    average_ch5_rms=("ch5_rms", "mean"),
    average_ch6_rms=("ch6_rms", "mean"),
    average_score=("anomaly_score", "mean")
)

summary["anomaly_percentage"] = (
    summary["anomalies"] / summary["snapshots"] * 100
)

print("\nCHRONOLOGICAL ANOMALY DISTRIBUTION")
print("=" * 65)
print(summary.round(4).to_string())

# Find longest consecutive anomaly sequence
flags = (df["prediction"] == -1).to_numpy()

longest_run = 0
current_run = 0

for flag in flags:
    if flag:
        current_run += 1
        longest_run = max(longest_run, current_run)
    else:
        current_run = 0

print("\nLONGEST CONSECUTIVE ANOMALY RUN:", longest_run)

print("\nANOMALY TIMELINE ANALYSIS COMPLETED!")
