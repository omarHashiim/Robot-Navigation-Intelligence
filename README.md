# Robot Navigation Intelligence System

An ML-based robot movement prediction system that uses readings from 24 ultrasonic sensors to predict the robot's next movement.

The project includes data validation, preprocessing, training and evaluation of eight machine-learning algorithms, temporal evaluation, saved model artifacts, visual reports, and an interactive Streamlit dashboard.

## Project Overview

The system uses the UCI Wall-Following Robot Navigation dataset. Each sample contains 24 ultrasonic sensor readings (`US1` to `US24`) and one movement label.

The model predicts one of four movement classes:

- `Move-Forward`
- `Slight-Right-Turn`
- `Sharp-Right-Turn`
- `Slight-Left-Turn`

The dashboard lets users inspect sensor readings, select a dataset sample, view the predicted movement and class probabilities, and compare the evaluated algorithms.

## Dashboard Screenshots

### 1. Overview
![Dashboard Overview](assets/overview.png)

### 2. Robot Control
![Robot Control](assets/robot_control.png)

### 3. Model Comparison
![Model Comparison](assets/model_comparison.png)

### 4. Performance Analytics
![Performance Analytics](assets/performance_analytics.png)

### 5. About Project
![About Project](assets/About%20Project.png)

## Dataset

- **Dataset:** Wall-Following Robot Navigation Data
- **Source:** UCI Machine Learning Repository
- **Dataset ID:** 194
- **Samples:** 5,456
- **Input features:** 24 ultrasonic sensor readings
- **Target classes:** 4
- **Data file:** `dataset/sensor_readings_24.data`

Dataset reference: https://doi.org/10.24432/C57C8W

## Machine-Learning Models

The project trains and evaluates these eight algorithms:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest
6. Extra Trees
7. Gradient Boosting
8. Multi-Layer Perceptron (MLP)

### Evaluation Strategy

Two evaluation approaches are included:

- **Stratified random split:** used for an initial model comparison.
- **Chronological 80/20 split:** the first 80% of the ordered samples are used for training, and the final 20% are held out for testing.

The chronological evaluation is treated as the main comparison because the dataset contains sequential samples. The scaler is fitted on the training portion only, then applied to the test portion.

### Selected Model

Gradient Boosting was selected based on the chronological evaluation:

| Metric | Result |
|---|---:|
| Test accuracy | 99.45% |
| Macro F1-score | 99.55% |

**Important evaluation note:** The chronological test portion comes from the same dataset recording/trajectory. These results do not establish generalization to a different robot, environment, or independent recording.

## Project Structure

```text
Robot-Navigation-Intelligence/
├── assets/                 # Dashboard and report visualizations
├── dataset/                # Source dataset
├── frontend/
│   └── app.py              # Streamlit dashboard
├── models/                 # Trained models and scalers
├── notebooks/              # Notebook workspace (if used)
├── reports/                # Classification reports
├── results/                # CSV comparisons and confusion matrices
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── temporal_evaluation.py
│   └── visualization.py
├── save_temporal_model.py  # Saves the final temporal model and scaler
└── requirements.txt
```

## Requirements

- Python 3.10 or later recommended
- Packages listed in `requirements.txt`

## Installation

Open PowerShell in the project root directory.

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Dashboard

From the project root directory:

```powershell
streamlit run frontend/app.py
```

Streamlit will print a local address in the terminal. Open that address in your browser.

The dashboard loads the saved temporal Gradient Boosting model and its matching scaler from the `models/` directory. Keep these files in place:

- `models/gradient_boosting_temporal.joblib`
- `models/scaler_temporal.joblib`

## Reproduce the Experiments

Run these commands from the project root with the virtual environment activated.

### Validate and inspect the dataset

```powershell
python -m src.data_loader
```

### Train the models using the random split workflow

```powershell
python -m src.train_models
```

### Evaluate the trained models

```powershell
python -m src.evaluate_models
```

### Run chronological evaluation

```powershell
python -m src.temporal_evaluation
```

### Save the final temporal model and scaler

```powershell
python save_temporal_model.py
```

Running the training and evaluation scripts may overwrite generated model and result files.

## Results and Reports

- `results/model_comparison.csv` — random-split model comparison.
- `results/temporal_model_comparison.csv` — chronological model comparison.
- `results/*confusion_matrix.png` — confusion matrices for the evaluated models.
- `reports/classification_reports.txt` — random-split classification reports.
- `reports/temporal_classification_reports.txt` — chronological classification reports.
- `assets/` — charts used by the dashboard and project presentation.

## Notes

- Run commands from the project root directory so that project-relative paths resolve correctly.
- Do not remove the final temporal model or its matching scaler if you want to run the dashboard without retraining.
- The `venv/` and `__pycache__/` directories are local/generated files and do not need to be included in a submission archive.
- The dataset is provided by the UCI Machine Learning Repository; refer to its dataset page and license terms when redistributing it.

## Author

Robot Navigation Intelligence System — Machine Learning and Robotics project.
