from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_dataset, TARGET_COLUMN


def generate_visualizations():

    root = Path(__file__).resolve().parents[1]

    results_dir = root / "results"
    assets_dir = root / "assets"

    assets_dir.mkdir(exist_ok=True)

    results_file = results_dir / "temporal_model_comparison.csv"

    if not results_file.exists():
        raise FileNotFoundError(
            "Temporal results not found. Run temporal evaluation first."
        )

    results = pd.read_csv(results_file)

    sns.set_theme(style="whitegrid")

    # 1. Accuracy Comparison
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="Accuracy"
    )

    plt.title("Algorithm Accuracy Comparison")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(assets_dir / "accuracy_comparison.png", dpi=300)
    plt.close()

    # 2. Macro F1 Comparison
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="Macro F1"
    )

    plt.title("Macro F1-Score Comparison")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel("Macro F1-Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(assets_dir / "macro_f1_comparison.png", dpi=300)
    plt.close()

    # 3. Training Time Comparison
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="Training Time"
    )

    plt.title("Model Training Time Comparison")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel("Training Time (seconds)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(assets_dir / "training_time_comparison.png", dpi=300)
    plt.close()

    # 4. Prediction Time Comparison
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="Prediction Time"
    )

    plt.title("Model Prediction Time Comparison")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel("Prediction Time (seconds)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(assets_dir / "prediction_time_comparison.png", dpi=300)
    plt.close()

    # 5. Movement Distribution
    data = load_dataset()

    plt.figure(figsize=(10, 6))

    order = data[TARGET_COLUMN].value_counts().index

    sns.countplot(
        data=data,
        x=TARGET_COLUMN,
        order=order
    )

    plt.title("Robot Movement Class Distribution")
    plt.xlabel("Movement Class")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(assets_dir / "movement_distribution.png", dpi=300)
    plt.close()

    print("\n========== VISUALIZATION RESULTS ==========")

    for image_file in assets_dir.glob("*.png"):
        print(f"Generated: {image_file.name}")

    print("\nAll visualizations generated successfully!")


if __name__ == "__main__":
    generate_visualizations()