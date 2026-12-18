
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

experiments = ["1st_test", "2nd_test", "3rd_test"]

for experiment in experiments:

    print(f"\nAnalyzing {experiment}...")

    file_path = DATA_DIR / f"{experiment}_features.csv"
    df = pd.read_csv(file_path)

    # Convert timestamp into datetime
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="%Y.%m.%d.%H.%M.%S"
    )

    # Identify all sensor RMS columns
    rms_columns = [
        col for col in df.columns
        if col.endswith("_rms")
    ]

    # Calculate average RMS across available channels
    df["average_rms"] = df[rms_columns].mean(axis=1)
    print("\nFirst 10 RMS values:")
    print(df["average_rms"].head(10).round(5).to_list())

    print("\nLast 10 RMS values:")
    print(df["average_rms"].tail(10).round(5).to_list())

    print("\nFirst and last RMS:")
    print("First:", round(df["average_rms"].iloc[0], 5))
    print("Last:", round(df["average_rms"].iloc[-1], 5))

    # Plot overall RMS trend
    plt.figure(figsize=(14, 5))

    plt.plot(
        df["timestamp"],
        df["average_rms"],
        linewidth=0.8
    )

    plt.title(f"{experiment} - Average Vibration RMS")
    plt.xlabel("Timestamp")
    plt.ylabel("Average RMS")
    plt.xticks(rotation=30)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{experiment}_average_rms.png",
        dpi=150
    )

    plt.close()

    # Plot individual sensor RMS trends
    plt.figure(figsize=(14, 6))

    for column in rms_columns:
        plt.plot(
            df["timestamp"],
            df[column],
            label=column,
            linewidth=0.7
        )

    plt.title(f"{experiment} - Sensor RMS Comparison")
    plt.xlabel("Timestamp")
    plt.ylabel("RMS")
    plt.legend()
    plt.xticks(rotation=30)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{experiment}_sensor_rms.png",
        dpi=150
    )

    plt.close()

    print("Average RMS:", round(df["average_rms"].mean(), 5))
    print("Maximum RMS:", round(df["average_rms"].max(), 5))
    print("Minimum RMS:", round(df["average_rms"].min(), 5))

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved in reports/figures/")
