"""
Customer Churn Prediction — ML Training Pipeline
=================================================
Generates a realistic synthetic Telco-style dataset, trains four classifiers,
selects the best by F1-score, and persists the artefacts to models/.
"""

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

CSV_PATH = DATA_DIR / "telco_churn.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
ENCODERS_PATH = MODEL_DIR / "label_encoders.joblib"
META_PATH = MODEL_DIR / "model_meta.json"

# ── Feature definitions ────────────────────────────────────────────────────────
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERICAL_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"


# ── Synthetic dataset generator ────────────────────────────────────────────────
def generate_dataset(n_samples: int = 7043, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic Telco churn dataset."""
    rng = np.random.default_rng(random_state)

    tenure = rng.integers(1, 73, n_samples)
    monthly_charges = rng.uniform(18, 118, n_samples).round(2)
    total_charges = (tenure * monthly_charges * rng.uniform(0.85, 1.05, n_samples)).round(2)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples, p=[0.55, 0.24, 0.21]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        n_samples, p=[0.34, 0.44, 0.22]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_samples, p=[0.34, 0.23, 0.22, 0.21]
    )

    def dep_bool(base_prob, n):
        return rng.choice(["Yes", "No"], n, p=[base_prob, 1 - base_prob])

    df = pd.DataFrame({
        "customerID": [f"TLC-{i:05d}" for i in range(1, n_samples + 1)],
        "gender": rng.choice(["Male", "Female"], n_samples),
        "SeniorCitizen": rng.choice([0, 1], n_samples, p=[0.84, 0.16]),
        "Partner": dep_bool(0.48, n_samples),
        "Dependents": dep_bool(0.30, n_samples),
        "tenure": tenure,
        "PhoneService": dep_bool(0.90, n_samples),
        "MultipleLines": dep_bool(0.42, n_samples),
        "InternetService": internet_service,
        "OnlineSecurity": dep_bool(0.29, n_samples),
        "OnlineBackup": dep_bool(0.34, n_samples),
        "DeviceProtection": dep_bool(0.34, n_samples),
        "TechSupport": dep_bool(0.29, n_samples),
        "StreamingTV": dep_bool(0.38, n_samples),
        "StreamingMovies": dep_bool(0.39, n_samples),
        "Contract": contract,
        "PaperlessBilling": dep_bool(0.59, n_samples),
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    })

    # Simulate churn with realistic business logic
    churn_prob = np.zeros(n_samples)
    churn_prob += np.where(contract == "Month-to-month", 0.30, 0)
    churn_prob += np.where(contract == "One year", 0.08, 0)
    churn_prob += np.where(contract == "Two year", 0.02, 0)
    churn_prob += np.where(internet_service == "Fiber optic", 0.12, 0)
    churn_prob += np.where(payment_method == "Electronic check", 0.10, 0)
    churn_prob += np.where(tenure < 12, 0.15, 0)
    churn_prob += np.where(tenure > 48, -0.10, 0)
    churn_prob += np.where(monthly_charges > 70, 0.08, 0)
    churn_prob += np.where(df["TechSupport"] == "No", 0.05, 0)
    churn_prob += np.where(df["OnlineSecurity"] == "No", 0.05, 0)
    churn_prob = np.clip(churn_prob, 0.01, 0.95)

    df[TARGET] = np.where(rng.uniform(0, 1, n_samples) < churn_prob, "Yes", "No")
    return df


# ── Preprocessing ──────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    label_encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Encode target
    target_le = LabelEncoder()
    y = target_le.fit_transform(df[TARGET])  # No=0, Yes=1
    label_encoders["__target__"] = target_le

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, label_encoders, feature_cols


# ── Model comparison ───────────────────────────────────────────────────────────
def train_and_compare(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        print(f"  {name:25s} | Acc: {results[name]['accuracy']:.4f} | "
              f"F1: {results[name]['f1']:.4f} | AUC: {results[name]['roc_auc']:.4f}")

    best_name = max(results, key=lambda k: results[k]["f1"])
    return results, best_name


# ── Feature importance ─────────────────────────────────────────────────────────
def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return {}
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return {k: float(v) for k, v in pairs}


# ── Main entry point ───────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Customer Churn ML Training Pipeline")
    print("=" * 60)

    # 1. Data
    if CSV_PATH.exists():
        print(f"\n[1/5] Loading dataset from {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
    else:
        print("\n[1/5] Generating synthetic Telco dataset ...")
        df = generate_dataset()
        df.to_csv(CSV_PATH, index=False)
        print(f"      Saved {len(df):,} rows -> {CSV_PATH}")

    print(f"      Shape: {df.shape}  |  Churn rate: {(df[TARGET]=='Yes').mean():.1%}")

    # 2. Preprocess
    print("\n[2/5] Preprocessing ...")
    X, y, scaler, label_encoders, feature_cols = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

    # 3. Train models
    print("\n[3/5] Training & comparing models ...")
    results, best_name = train_and_compare(X_train, X_test, y_train, y_test)
    best_model = results[best_name]["model"]
    print(f"\n  [OK] Best model: {best_name} (F1={results[best_name]['f1']:.4f})")

    # 4. Save artefacts
    print("\n[4/5] Saving artefacts ...")
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoders, ENCODERS_PATH)

    feature_importance = get_feature_importance(best_model, feature_cols)
    meta = {
        "model_name": best_name,
        "feature_columns": feature_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "accuracy": results[best_name]["accuracy"],
        "precision": results[best_name]["precision"],
        "recall": results[best_name]["recall"],
        "f1": results[best_name]["f1"],
        "roc_auc": results[best_name]["roc_auc"],
        "feature_importance": feature_importance,
        "all_model_results": {
            k: {m: v for m, v in r.items() if m != "model"}
            for k, r in results.items()
        },
        "dataset_size": len(df),
        "churn_rate": float((df[TARGET] == "Yes").mean()),
        "trained_at": pd.Timestamp.now().isoformat(),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"      Model  -> {MODEL_PATH}")
    print(f"      Scaler -> {SCALER_PATH}")
    print(f"      Encoders -> {ENCODERS_PATH}")
    print(f"      Meta   -> {META_PATH}")

    # 5. Final report
    print("\n[5/5] Final classification report:")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print("=" * 60)
    print("  Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
