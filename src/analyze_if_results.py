
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

data_dir = Path("data/processed")

# Load original dataset and test predictions
df = pd.read_csv(data_dir / "1st_test_features.csv")
results = pd.read_csv(data_dir / "bearing3_test_if_results.csv")

df = df.sort_values("file_index").reset_index(drop=True)

# Recover the chronological test period
test_start = int(len(df) * 0.80)
test_df = df.iloc[test_start:].copy().reset_index(drop=True)

# Attach model results
test_df["anomaly_score"] = results["anomaly_score"]
test_df["prediction"] = results["prediction"]
test_df["status"] = results["status"]

# Display anomaly summary
print("\nISOLATION FOREST TEST ANALYSIS")
print("=" * 50)

print("Total test snapshots:", len(test_df))
print("Anomalies:", (test_df["prediction"] == -1).sum())
print("Normal:", (test_df["prediction"] == 1).sum())

print("\nFirst 10 detected anomalies:")
print(
    test_df.loc[
        test_df["prediction"] == -1,
        ["timestamp", "ch5_rms", "ch6_rms", "anomaly_score"]
    ].head(10).to_string(index=False)
)

print("\nFirst detected anomaly position in test:",
      test_df.index[test_df["prediction"] == -1].min())

# Plot anomaly scores
plt.figure(figsize=(14, 6))

plt.plot(
    test_df.index,
    test_df["anomaly_score"],
    label="Isolation Forest anomaly score"
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    label="Current decision threshold"
)

plt.xlabel("Chronological test snapshot")
plt.ylabel("Decision score")
plt.title("Bearing 3 - Isolation Forest Anomaly Scores")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "bearing3_isolation_forest_test.png",
    dpi=300
)

plt.show()

print("\nChart saved successfully!")
