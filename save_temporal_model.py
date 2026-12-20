from pathlib import Path
import joblib

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_dataset

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Load dataset
data = load_dataset()

X = data.drop(columns=["target"])
y = data["target"]

# Chronological 80/20 split
split_index = int(len(data) * 0.80)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

# Fit scaler on training data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train Gradient Boosting
model = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Save model and scaler
joblib.dump(model, MODELS_DIR / "gradient_boosting_temporal.joblib")
joblib.dump(scaler, MODELS_DIR / "scaler_temporal.joblib")

print("Temporal model and scaler saved successfully!")