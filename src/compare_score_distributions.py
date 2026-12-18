
import pandas as pd
from pathlib import Path

data_dir = Path("data/processed")

datasets = {
    "TRAINING": "bearing3_train_if_results.csv",
    "VALIDATION": "bearing3_validation_if_results.csv",
    "TESTING": "bearing3_test_if_results.csv"
}

percentiles = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]

for name, filename in datasets.items():
    df = pd.read_csv(data_dir / filename)
    scores = df["anomaly_score"]

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Total observations:", len(df))
    print("Anomalies:", (df["prediction"] == -1).sum())
    print("Anomaly percentage:",
          round((df["prediction"] == -1).mean() * 100, 2), "%")

    print("\nAnomaly score percentiles:")
    print(scores.quantile(
        [p / 100 for p in percentiles]
    ).round(5).to_string())

    print("\nScore below zero:",
          round((scores < 0).mean() * 100, 2), "%")

print("\nSCORE DISTRIBUTION ANALYSIS COMPLETED!")
