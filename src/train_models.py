from pathlib import Path
import time
import joblib

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.neural_network import MLPClassifier

from src.data_loader import load_dataset
from src.preprocessing import prepare_data


def train_all_models():
    project_root = Path(__file__).resolve().parents[1]
    models_dir = project_root / "models"
    results_dir = project_root / "results"

    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    data = load_dataset()

    X_train, X_test, y_train, y_test, scaler = prepare_data(data)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ),

        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            early_stopping=True,
            random_state=42
        )
    }

    training_results = []

    print("\n========== MODEL TRAINING ==========")

    for name, model in models.items():
        print(f"\nTraining: {name} ...")

        start_time = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        model_filename = name.lower().replace(" ", "_") + ".joblib"
        model_path = models_dir / model_filename

        joblib.dump(model, model_path)

        training_results.append({
            "Model": name,
            "Training Time (seconds)": round(training_time, 3),
            "Status": "Completed"
        })

        print(f"Completed in {training_time:.3f} seconds")
        print(f"Saved: {model_path.name}")

    joblib.dump(scaler, models_dir / "scaler.joblib")

    results_df = pd.DataFrame(training_results)
    results_df.to_csv(
        results_dir / "training_results.csv",
        index=False
    )

    print("\n========== TRAINING SUMMARY ==========")
    print(results_df.to_string(index=False))
    print("\nAll models trained and saved successfully!")


if __name__ == "__main__":
    train_all_models()