
import pandas as pd
from pathlib import Path

experiments = ["1st_test", "2nd_test", "3rd_test"]

for experiment in experiments:
    file_path = Path("data/processed") / f"{experiment}_features.csv"
    df = pd.read_csv(file_path)

    df = df.sort_values("file_index")

    rms_columns = [col for col in df.columns if col.endswith("_rms")]

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment}")
    print("=" * 60)

    print("\nLast 8 snapshots:")
    print(df[["file_index", "timestamp"] + rms_columns].tail(8).to_string(index=False))

    average_rms = df[rms_columns].mean(axis=1)

    print("\nSnapshots with average RMS below 0.01:")
    print((average_rms < 0.01).sum())
