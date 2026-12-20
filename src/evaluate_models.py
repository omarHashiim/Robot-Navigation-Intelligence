from pathlib import Path
import time
import joblib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_loader import load_dataset
from src.preprocessing import prepare_data


def evaluate_all_models():
    project_root = Path(__file__).resolve().parents[1]

    models_dir = project_root / "models"
    results_dir = project_root / "results"
    reports_dir = project_root / "reports"

    results_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    data = load_dataset()

    X_train, X_test, y_train, y_test, scaler = prepare_data(data)

    model_files = sorted(models_dir.glob("*.joblib"))
    model_files = [
        file for file in model_files
        if file.name != "scaler.joblib"
    ]

    if not model_files:
        raise FileNotFoundError("No trained models found.")

    results = []
    class_reports = {}

    print("\n========== MODEL EVALUATION ==========")

    for model_file in model_files:
        model_name = model_file.stem.replace("_", " ").title()

        print(f"\nEvaluating: {model_name}")

        model = joblib.load(model_file)

        start_time = time.perf_counter()
        predictions = model.predict(X_test)
        prediction_time = time.perf_counter() - start_time

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results.append({
            "Model": model_name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4),
            "Prediction Time (seconds)": round(prediction_time, 5)
        })

        class_reports[model_name] = classification_report(
            y_test,
            predictions,
            zero_division=0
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

        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted Movement")
        plt.ylabel("Actual Movement")
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        figure_name = model_file.stem + "_confusion_matrix.png"

        plt.savefig(
            results_dir / figure_name,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Prediction Time: {prediction_time:.5f} seconds")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1-Score",
        ascending=False
    )

    results_df.to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

    with open(
        reports_dir / "classification_reports.txt",
        "w",
        encoding="utf-8"
    ) as report_file:

        for model_name, report in class_reports.items():
            report_file.write(f"\n{'=' * 60}\n")
            report_file.write(f"{model_name}\n")
            report_file.write(f"{'=' * 60}\n")
            report_file.write(report + "\n")

    print("\n========== FINAL MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    best_model = results_df.iloc[0]

    print("\n========== BEST MODEL ==========")
    print(f"Model: {best_model['Model']}")
    print(f"F1-Score: {best_model['F1-Score']}")
    print(f"Accuracy: {best_model['Accuracy']}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate_all_models()