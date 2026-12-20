from pathlib import Path
import time

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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

from src.data_loader import (
    load_dataset,
    SENSOR_COLUMNS,
    TARGET_COLUMN
)


def evaluate_temporally():

    root = Path(__file__).resolve().parents[1]

    results_dir = root / "results"
    reports_dir = root / "reports"

    results_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    data = load_dataset()

    X = data[SENSOR_COLUMNS]
    y = data[TARGET_COLUMN]

    split_index = int(len(data) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "KNN": KNeighborsClassifier(n_neighbors=5),

        "SVM": SVC(
            kernel="rbf",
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

    results = []
    reports = []

    print("\n========== TEMPORAL MODEL EVALUATION ==========")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    for name, model in models.items():

        print(f"\nTraining and evaluating: {name}")

        start = time.perf_counter()
        model.fit(X_train_scaled, y_train)
        training_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_test_scaled)
        prediction_time = time.perf_counter() - start

        accuracy = accuracy_score(y_test, predictions)

        weighted_precision = precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        weighted_recall = recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Weighted Precision": weighted_precision,
            "Weighted Recall": weighted_recall,
            "Weighted F1": weighted_f1,
            "Macro F1": macro_f1,
            "Training Time": training_time,
            "Prediction Time": prediction_time
        })

        report = classification_report(
            y_test,
            predictions,
            zero_division=0
        )

        reports.append(
            f"\n{'=' * 60}\n{name}\n{'=' * 60}\n{report}"
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        )

        plt.figure(figsize=(9, 7))

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=model.classes_,
            yticklabels=model.classes_
        )

        plt.title(f"Temporal Confusion Matrix - {name}")
        plt.xlabel("Predicted Movement")
        plt.ylabel("Actual Movement")
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")

        plt.savefig(
            results_dir / f"temporal_{filename}_confusion_matrix.png",
            dpi=300
        )

        plt.close()

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Macro F1",
        ascending=False
    )

    results_df.to_csv(
        results_dir / "temporal_model_comparison.csv",
        index=False
    )

    with open(
        reports_dir / "temporal_classification_reports.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(reports))

    print("\n========== TEMPORAL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n========== BEST TEMPORAL MODEL ==========")
    print(f"Model: {results_df.iloc[0]['Model']}")
    print(f"Macro F1: {results_df.iloc[0]['Macro F1']:.4f}")

    print("\nTemporal evaluation completed successfully!")


if __name__ == "__main__":
    evaluate_temporally()