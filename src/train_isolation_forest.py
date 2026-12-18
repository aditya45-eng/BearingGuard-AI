
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest

# Project paths
data_dir = Path("data/processed")
model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

# Load scaled datasets
X_train = pd.read_csv(data_dir / "bearing3_train_scaled.csv")
X_validation = pd.read_csv(data_dir / "bearing3_validation_scaled.csv")
X_test = pd.read_csv(data_dir / "bearing3_test_scaled.csv")

print("DATA LOADED")
print("------------------------------")
print("Training:", X_train.shape)
print("Validation:", X_validation.shape)
print("Testing:", X_test.shape)

# Create Isolation Forest model
model = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

# Train using training data only
print("\nTraining Isolation Forest...")
model.fit(X_train)

# Predict anomalies
# 1 = Normal, -1 = Anomaly
train_predictions = model.predict(X_train)
validation_predictions = model.predict(X_validation)
test_predictions = model.predict(X_test)

# Decision scores: lower values indicate more anomalous observations
train_scores = model.decision_function(X_train)
validation_scores = model.decision_function(X_validation)
test_scores = model.decision_function(X_test)

# Display results
def show_results(name, predictions, scores):
    anomaly_count = (predictions == -1).sum()
    total = len(predictions)

    print(f"\n{name} RESULTS")
    print("------------------------------")
    print("Total snapshots:", total)
    print("Normal snapshots:", (predictions == 1).sum())
    print("Anomalous snapshots:", anomaly_count)
    print("Anomaly percentage:", round(anomaly_count / total * 100, 2), "%")
    print("Minimum anomaly score:", round(scores.min(), 5))
    print("Maximum anomaly score:", round(scores.max(), 5))

show_results("TRAINING", train_predictions, train_scores)
show_results("VALIDATION", validation_predictions, validation_scores)
show_results("TESTING", test_predictions, test_scores)

# Save trained model
joblib.dump(model, model_dir / "isolation_forest.pkl")

# Save anomaly detection results
for name, predictions, scores in [
    ("train", train_predictions, train_scores),
    ("validation", validation_predictions, validation_scores),
    ("test", test_predictions, test_scores)
]:
    results = pd.DataFrame({
        "anomaly_score": scores,
        "prediction": predictions,
        "status": [
            "Anomaly" if p == -1 else "Normal"
            for p in predictions
        ]
    })

    results.to_csv(
        data_dir / f"bearing3_{name}_if_results.csv",
        index=False
    )

print("\nISOLATION FOREST TRAINING COMPLETED!")
print("Model saved in models/isolation_forest.pkl")
