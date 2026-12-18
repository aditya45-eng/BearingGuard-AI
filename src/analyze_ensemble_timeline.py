
import pandas as pd
import numpy as np
from pathlib import Path

data_dir = Path("data/processed")

df = pd.read_csv(
    data_dir / "bearing3_model_comparison.csv"
)

# Assign observations to 10 chronological sections
df["section"] = np.minimum(
    df.index * 10 // len(df), 9
)

# Classify ensemble results
df["ensemble_status"] = np.select(
    [
        (df["IF_prediction"] == -1) &
        (df["AE_prediction"] == -1),

        (df["IF_prediction"] == -1) |
        (df["AE_prediction"] == -1)
    ],
    [
        "Consensus Anomaly",
        "Single Model Warning"
    ],
    default="Normal"
)

# Section-wise analysis
summary = df.groupby("section").agg(
    snapshots=("timestamp", "count"),

    consensus_anomalies=(
        "ensemble_status",
        lambda x: (x == "Consensus Anomaly").sum()
    ),

    single_model_warnings=(
        "ensemble_status",
        lambda x: (x == "Single Model Warning").sum()
    ),

    normal_observations=(
        "ensemble_status",
        lambda x: (x == "Normal").sum()
    )
)

summary["consensus_percentage"] = (
    summary["consensus_anomalies"] /
    summary["snapshots"] * 100
)

print("=" * 75)
print("ENSEMBLE ANOMALY TIMELINE")
print("=" * 75)

print(summary.round(2).to_string())

# Find first 10 consecutive consensus anomalies
required_run = 10
current_run = 0
onset_index = None

for i, status in enumerate(df["ensemble_status"]):
    if status == "Consensus Anomaly":
        current_run += 1

        if current_run >= required_run:
            onset_index = i - required_run + 1
            break
    else:
        current_run = 0

print("\n" + "=" * 75)
print("SUSTAINED CONSENSUS DETECTION")
print("=" * 75)

if onset_index is not None:
    print("Starting test position:", onset_index)
    print("Timestamp:", df.iloc[onset_index]["timestamp"])
    print("Consecutive consensus anomalies:", required_run)
else:
    print("No sustained consensus anomaly run found.")

print("\nOVERALL ENSEMBLE DISTRIBUTION")

print(
    df["ensemble_status"]
    .value_counts()
    .to_string()
)

# Save ensemble results
df.to_csv(
    data_dir / "bearing3_ensemble_results.csv",
    index=False
)

print("\nEnsemble results saved successfully!")
