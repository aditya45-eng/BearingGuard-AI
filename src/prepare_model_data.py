
import pandas as pd
import numpy as np
from pathlib import Path

# Load Bearing 3 feature data
file_path = Path("data/processed/1st_test_features.csv")
df = pd.read_csv(file_path)

# Preserve chronological order
df = df.sort_values("file_index").reset_index(drop=True)

# Select only Bearing 3 sensor features
feature_columns = [
    col for col in df.columns
    if col.startswith(("ch5_", "ch6_"))
]

X = df[feature_columns].copy()

# Check for missing and infinite values
X = X.replace([np.inf, -np.inf], np.nan)

print("Total snapshots:", len(df))
print("Selected features:", len(feature_columns))
print("Missing values:", X.isna().sum().sum())

if X.isna().sum().sum() > 0:
    raise ValueError("Missing values detected. Investigate before training.")

# Chronological 60/20/20 split
n = len(df)

train_end = int(n * 0.60)
val_end = int(n * 0.80)

train = X.iloc[:train_end].copy()
validation = X.iloc[train_end:val_end].copy()
test = X.iloc[val_end:].copy()

# Save datasets with metadata for traceability
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

train.to_csv(output_dir / "bearing3_train.csv", index=False)
validation.to_csv(output_dir / "bearing3_validation.csv", index=False)
test.to_csv(output_dir / "bearing3_test.csv", index=False)

print("\nCHRONOLOGICAL SPLIT COMPLETED")
print("--------------------------------")
print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))
print("Total:", len(train) + len(validation) + len(test))

print("\nFeature columns:")
print(feature_columns)

print("\nSaved all three datasets successfully!")
