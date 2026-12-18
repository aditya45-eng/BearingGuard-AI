from pathlib import Path
import pandas as pd

experiments = ["1st_test", "2nd_test", "3rd_test"]

for experiment in experiments:
    folder = Path("data/extracted") / experiment
    files = sorted(p for p in folder.rglob("*") if p.is_file())

    if not files:
        print(f"\nNo files found in {experiment}")
        continue

    file = files[0]
    df = pd.read_csv(file, sep=r"\s+", header=None)

    print("\n" + "=" * 55)
    print("EXPERIMENT:", experiment)
    print("Sample file:", file.name)
    print("Total files:", len(files))
    print("Data shape:", df.shape)
    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False, header=False))
    print("\nStatistical summary:")
    print(df.describe().round(4).to_string())
