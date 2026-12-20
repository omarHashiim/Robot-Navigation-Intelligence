import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import SENSOR_COLUMNS, TARGET_COLUMN


def prepare_data(data, test_size=0.20, random_state=42):
    """
    Separate sensor readings and movement labels,
    then split and scale the data.
    """

    X = data[SENSOR_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    )


if __name__ == "__main__":
    from src.data_loader import load_dataset

    df = load_dataset()

    X_train, X_test, y_train, y_test, scaler = prepare_data(df)

    print("\n========== PREPROCESSING RESULTS ==========")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    print("\nScaling completed successfully!")