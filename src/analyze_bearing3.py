
import pandas as pd
from pathlib import Path

file_path = Path("data/processed/1st_test_features.csv")
df = pd.read_csv(file_path)

df = df.sort_values("file_index").reset_index(drop=True)

# Bearing 3 uses channels 5 and 6
columns = ["ch5_rms", "ch6_rms"]

print("\nBEARING 3 - RMS ANALYSIS")
print("=" * 55)

print("\nInitial 10 snapshots:")
print(df[["timestamp"] + columns].head(10).to_string(index=False))

print("\nFinal 10 snapshots:")
print(df[["timestamp"] + columns].tail(10).to_string(index=False))

print("\nRMS statistics:")
print(df[columns].describe().round(5))

# Divide the timeline into 10 chronological sections
df["time_section"] = pd.qcut(
    df["file_index"],
    q=10,
    labels=False
)

print("\nRMS trend across chronological sections:")
summary = df.groupby("time_section")[columns].mean().round(5)
print(summary)

print("\nBEARING 3 ANALYSIS COMPLETED!")
