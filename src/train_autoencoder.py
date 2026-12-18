
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path

Dense = tf.keras.layers.Dense
Input = tf.keras.layers.Input
Sequential = tf.keras.Sequential
EarlyStopping = tf.keras.callbacks.EarlyStopping

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

data_dir = Path("data/processed")
model_dir = Path("models")

# Load scaled datasets
X_train = pd.read_csv(
    data_dir / "bearing3_train_scaled.csv"
).values.astype("float32")

X_val = pd.read_csv(
    data_dir / "bearing3_validation_scaled.csv"
).values.astype("float32")

X_test = pd.read_csv(
    data_dir / "bearing3_test_scaled.csv"
).values.astype("float32")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

# Build Autoencoder
model = Sequential([
    Input(shape=(X_train.shape[1],)),

    Dense(8, activation="relu"),
    Dense(4, activation="relu"),
    Dense(2, activation="relu"),

    Dense(4, activation="relu"),
    Dense(8, activation="relu"),
    Dense(X_train.shape[1], activation="linear")
])

model.compile(
    optimizer="adam",
    loss="mse"
)

print("\nAUTOENCODER ARCHITECTURE")
model.summary()

# Stop training when validation loss stops improving
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# Train only on the training period
history = model.fit(
    X_train,
    X_train,
    validation_data=(X_val, X_val),
    epochs=100,
    batch_size=32,
    shuffle=True,
    callbacks=[early_stopping],
    verbose=1
)

# Calculate reconstruction errors
train_reconstructed = model.predict(X_train, verbose=0)
val_reconstructed = model.predict(X_val, verbose=0)
test_reconstructed = model.predict(X_test, verbose=0)

train_errors = np.mean(
    np.square(X_train - train_reconstructed), axis=1
)

val_errors = np.mean(
    np.square(X_val - val_reconstructed), axis=1
)

test_errors = np.mean(
    np.square(X_test - test_reconstructed), axis=1
)

# Calibrate threshold using the 99th percentile
threshold = np.percentile(val_errors, 99)

print("\n" + "=" * 60)
print("AUTOENCODER RESULTS")
print("=" * 60)

print("Training epochs:", len(history.history["loss"]))
print("Final training loss:", round(history.history["loss"][-1], 6))
print("Final validation loss:", round(history.history["val_loss"][-1], 6))
print("Reconstruction error threshold:", round(threshold, 8))

# Save model
model.save(model_dir / "bearing3_autoencoder.keras")

# Save reconstruction errors and predictions
for name, errors in [
    ("train", train_errors),
    ("validation", val_errors),
    ("test", test_errors)
]:
    predictions = np.where(errors > threshold, -1, 1)

    output = pd.DataFrame({
        "reconstruction_error": errors,
        "prediction": predictions,
        "status": np.where(
            predictions == -1, "Anomaly", "Normal"
        )
    })

    output.to_csv(
        data_dir / f"bearing3_{name}_ae_results.csv",
        index=False
    )

    print(f"\n{name.upper()}")
    print("Total observations:", len(errors))
    print("Anomalies:", int(np.sum(predictions == -1)))
    print(
        "Anomaly percentage:",
        round(np.mean(predictions == -1) * 100, 2),
        "%"
    )

print("\nAutoencoder training completed successfully!")
