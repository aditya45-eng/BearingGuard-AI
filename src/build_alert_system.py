
import pandas as pd
import numpy as np
from pathlib import Path

data_dir = Path("data/processed")

df = pd.read_csv(
    data_dir / "bearing3_model_comparison.csv"
)

# Create alert levels
conditions = [
    (df["IF_prediction"] == 1) &
    (df["AE_prediction"] == 1),

    (df["IF_prediction"] == -1) &
    (df["AE_prediction"] == -1),

    (df["IF_prediction"] == -1) |
    (df["AE_prediction"] == -1)
]

choices = [
    "Normal",
    "Critical",
    "Warning"
]

df["alert_level"] = np.select(
    conditions,
    choices,
    default="Normal"
)

# Alert summary
print("=" * 65)
print("BEARINGGUARD AI - ALERT SUMMARY")
print("=" * 65)

summary = df["alert_level"].value_counts()

for level in ["Normal", "Warning", "Critical"]:
    count = int(summary.get(level, 0))
    percentage = count / len(df) * 100

    print(
        f"{level:12} : {count:4} observations "
        f"({percentage:.2f}%)"
    )

# Show most recent observations
print("\nLATEST 15 OBSERVATIONS")

print(
    df[[
        "timestamp",
        "ch5_rms",
        "ch6_rms",
        "IF_prediction",
        "AE_prediction",
        "alert_level"
    ]].tail(15).to_string(index=False)
)

# Save alert output
df.to_csv(
    data_dir / "bearing3_alert_results.csv",
    index=False
)

print("\nAlert results saved successfully!")
