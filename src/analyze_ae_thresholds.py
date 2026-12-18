
import pandas as pd
import numpy as np
from pathlib import Path

data_dir = Path("data/processed")

# Load reconstruction errors
train = pd.read_csv(
    data_dir / "bearing3_train_ae_results.csv"
)

validation = pd.read_csv(
    data_dir / "bearing3_validation_ae_results.csv"
)

test = pd.read_csv(
    data_dir / "bearing3_test_ae_results.csv"
)

# Load Isolation Forest test predictions
if_test = pd.read_csv(
    data_dir / "bearing3_test_if_results.csv"
)

val_errors = validation["reconstruction_error"].values
test_errors = test["reconstruction_error"].values

if_predictions = if_test["prediction"].values

percentiles = [95, 97, 98, 99, 99.5]

results = []

print("=" * 85)
print("AUTOENCODER THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 85)

for percentile in percentiles:

    # Calibrate threshold using validation data
    threshold = np.percentile(val_errors, percentile)

    # Generate predictions
    val_predictions = np.where(
        val_errors > threshold, -1, 1
    )

    test_predictions = np.where(
        test_errors > threshold, -1, 1
    )

    # Compare with Isolation Forest
    ae_anomaly = test_predictions == -1
    if_anomaly = if_predictions == -1

    consensus = ae_anomaly & if_anomaly

    results.append({
        "percentile": percentile,
        "threshold": threshold,
        "validation_anomalies": int(
            np.sum(val_predictions == -1)
        ),
        "validation_anomaly_pct": (
            np.mean(val_predictions == -1) * 100
        ),
        "test_anomalies": int(
            np.sum(ae_anomaly)
        ),
        "test_anomaly_pct": (
            np.mean(ae_anomaly) * 100
        ),
        "consensus_anomalies": int(
            np.sum(consensus)
        )
    })

summary = pd.DataFrame(results)

print(summary.round(4).to_string(index=False))

print("\n" + "=" * 85)
print("CURRENT CONFIGURATION")
print("=" * 85)

current_threshold = np.percentile(val_errors, 99)

print("Current threshold (99th percentile):",
      round(current_threshold, 8))

print("Current test anomalies:",
      int(np.sum(test_errors > current_threshold)))

print("\nANALYSIS COMPLETED!")
