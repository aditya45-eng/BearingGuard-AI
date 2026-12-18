
import pandas as pd
from pathlib import Path

data_dir = Path("data/processed")

results = pd.read_csv(
    data_dir / "bearing3_test_if_results.csv"
)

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

# Find the first occurrence of 10 consecutive anomalies
required_run = 10
current_run = 0
onset_index = None

for i, prediction in enumerate(df["prediction"]):
    if prediction == -1:
        current_run += 1

        if current_run >= required_run:
            onset_index = i - required_run + 1
            break
    else:
        current_run = 0

print("=" * 65)
print("SUSTAINED ANOMALY DETECTION")
print("=" * 65)

if onset_index is not None:
    row = df.iloc[onset_index]

    print("First sustained anomaly run:")
    print("Starting test position:", onset_index)
    print("Timestamp:", row["timestamp"])
    print("Channel 5 RMS:", round(row["ch5_rms"], 6))
    print("Channel 6 RMS:", round(row["ch6_rms"], 6))
    print("Anomaly score:", round(row["anomaly_score"], 6))
    print("Required consecutive anomalies:", required_run)

    print("\nFirst 15 observations from this point:")
    print(
        df.iloc[onset_index:onset_index + 15]
        .to_string(index=False)
    )
else:
    print("No sustained anomaly run found.")

print("\nDETECTION ONSET ANALYSIS COMPLETED!")
