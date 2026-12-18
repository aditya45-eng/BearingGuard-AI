
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Project directories
data_dir = Path("data/processed")
model_dir = Path("models")

model_dir.mkdir(parents=True, exist_ok=True)

# Load chronological datasets
train = pd.read_csv(data_dir / "bearing3_train.csv")
validation = pd.read_csv(data_dir / "bearing3_validation.csv")
test = pd.read_csv(data_dir / "bearing3_test.csv")

# Initialize scaler
scaler = StandardScaler()

# IMPORTANT: Fit only on training data
X_train = scaler.fit_transform(train)

# Transform validation and testing using training statistics
X_validation = scaler.transform(validation)
X_test = scaler.transform(test)

# Convert back to DataFrames
train_scaled = pd.DataFrame(
    X_train, columns=train.columns
)

validation_scaled = pd.DataFrame(
    X_validation, columns=validation.columns
)

test_scaled = pd.DataFrame(
    X_test, columns=test.columns
)

# Save scaled datasets
train_scaled.to_csv(
    data_dir / "bearing3_train_scaled.csv", index=False
)

validation_scaled.to_csv(
    data_dir / "bearing3_validation_scaled.csv", index=False
)

test_scaled.to_csv(
    data_dir / "bearing3_test_scaled.csv", index=False
)

# Save fitted scaler for future predictions
joblib.dump(scaler, model_dir / "bearing3_scaler.pkl")

print("FEATURE SCALING COMPLETED!")
print("--------------------------------")
print("Training shape:", X_train.shape)
print("Validation shape:", X_validation.shape)
print("Testing shape:", X_test.shape)

print("\nTraining scaled mean:")
print(train_scaled.mean().round(4))

print("\nTraining scaled standard deviation:")
print(train_scaled.std(ddof=0).round(4))

print("\nScaler saved successfully!")
