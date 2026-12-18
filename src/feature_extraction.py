
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

DATA_DIR = Path("data/extracted")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_features(file_path):
    signal = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    ).values

    features = {}

    for channel in range(signal.shape[1]):
        values = signal[:, channel]

        prefix = f"ch{channel + 1}_"

        features[prefix + "mean"] = np.mean(values)
        features[prefix + "std"] = np.std(values)
        features[prefix + "rms"] = np.sqrt(np.mean(values ** 2))
        features[prefix + "peak_to_peak"] = (
            np.max(values) - np.min(values)
        )
        features[prefix + "kurtosis"] = kurtosis(values)
        features[prefix + "skewness"] = skew(values)

    return features


def process_experiment(experiment):
    folder = DATA_DIR / experiment

    files = sorted(
        p for p in folder.rglob("*") if p.is_file()
    )

    records = []

    for index, file_path in enumerate(files):
        features = extract_features(file_path)

        features["timestamp"] = file_path.name
        features["experiment"] = experiment

        records.append(features)

        if (index + 1) % 500 == 0:
            print(f"{experiment}: {index + 1}/{len(files)}")

    df = pd.DataFrame(records)

    df.insert(0, "file_index", range(len(df)))

    output_file = OUTPUT_DIR / f"{experiment}_features.csv"
    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file}")
    print("Feature dataset shape:", df.shape)


if __name__ == "__main__":
    for experiment in ["1st_test", "2nd_test", "3rd_test"]:
        print(f"\nProcessing {experiment}...")
        process_experiment(experiment)

    print("\nFEATURE EXTRACTION COMPLETED!")
