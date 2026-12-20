from pathlib import Path

import pandas as pd


SENSOR_COLUMNS = [f"US{i}" for i in range(1, 25)]
TARGET_COLUMN = "target"


def load_dataset():
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "dataset" / "sensor_readings_24.data"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    columns = SENSOR_COLUMNS + [TARGET_COLUMN]

    data = pd.read_csv(
        dataset_path,
        header=None,
        names=columns,
        skipinitialspace=True
    )

    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str).str.strip()

    for column in SENSOR_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data.shape[1] != 25:
        raise ValueError(
            f"Expected 25 columns, but found {data.shape[1]}"
        )

    if data.isnull().values.any():
        raise ValueError("Dataset contains missing or invalid values.")

    if (data[SENSOR_COLUMNS] < 0).any().any():
        raise ValueError("Sensor readings cannot be negative.")

    return data


if __name__ == "__main__":
    df = load_dataset()

    print("\n========== DATASET INFORMATION ==========")
    print(f"Total samples: {len(df)}")
    print(f"Number of sensors: {len(SENSOR_COLUMNS)}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nFirst 5 samples:")
    print(df.head())

    print("\nMovement classes:")
    print(df[TARGET_COLUMN].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDataset loaded successfully!")
