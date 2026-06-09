"""
Step 4, 5, 6: Model Training + Prediction + Evaluation
- Trains Decision Tree and Random Forest classifiers
- Evaluates with accuracy, precision, recall, confusion matrix
- Saves model to disk for API use
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report
)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────
# CONSTANTS & ENCODING MAPS
# ─────────────────────────────────────────

EMPLOYMENT_MAP = {"Unemployed": 0, "Part-Time": 1, "Self-Employed": 2, "Full-Time": 3}
EDUCATION_MAP  = {"No Education": 0, "Primary": 1, "Secondary": 2, "Undergraduate": 3, "Postgraduate": 4}
DISABILITY_MAP = {"No": 0, "Yes": 1}
ELIGIBILITY_MAP = {"Eligible": 0, "Not Eligible": 1}
ELIGIBILITY_REVERSE = {v: k for k, v in ELIGIBILITY_MAP.items()}

FEATURE_COLS = ["Age", "Family Income", "Family Members",
                "Employment Status", "Education Level", "Disability Status"]


# ─────────────────────────────────────────
# STEP 4: LOAD & PREPARE DATA
# ─────────────────────────────────────────

def load_and_encode(csv_path="ngo_eligibility/data/beneficiaries.csv"):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["ID", "Applicant Name"])

    # Apply fixed encoding maps (consistent between training and prediction)
    df["Employment Status"] = df["Employment Status"].map(EMPLOYMENT_MAP)
    df["Education Level"]   = df["Education Level"].map(EDUCATION_MAP)
    df["Disability Status"] = df["Disability Status"].map(DISABILITY_MAP)
    df["Eligibility Status"] = df["Eligibility Status"].map(ELIGIBILITY_MAP)

    df.dropna(inplace=True)
    return df


def train_models(df):
    X = df[FEATURE_COLS]
    y = df["Eligibility Status"]

    # Split: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTraining samples : {len(X_train)}")
    print(f"Testing  samples : {len(X_test)}")

    results = {}

    for name, model in [
        ("Decision Tree",  DecisionTreeClassifier(max_depth=6, random_state=42)),
        ("Random Forest",  RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))
    ]:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        proba  = model.predict_proba(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)

        results[name] = {
            "model": model, "accuracy": acc,
            "precision": prec, "recall": rec,
            "confusion_matrix": cm, "y_test": y_test, "y_pred": y_pred
        }

        print(f"\n{'='*40}")
        print(f"  {name}")
        print(f"{'='*40}")
        print(f"  Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nDetailed Report:")
        print(classification_report(y_test, y_pred,
              target_names=["Eligible", "Not Eligible"]))

    # Pick best model
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {results[best_name]['accuracy']*100:.1f}%)")

    return results, best_name, best_model, X_test, y_test


def save_model(model, name):
    path = "models/best_model.pkl"
    joblib.dump(model, path)
    meta = {
        "model_name": name,
        "feature_columns": FEATURE_COLS,
        "employment_map": EMPLOYMENT_MAP,
        "education_map": EDUCATION_MAP,
        "disability_map": DISABILITY_MAP,
        "eligibility_reverse": ELIGIBILITY_REVERSE
    }
    with open("models/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n✅ Model saved: {path}")
    print("✅ Metadata saved: models/model_meta.json")


def plot_evaluation(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, (name, r) in enumerate(results.items()):
        sns.heatmap(
            r["confusion_matrix"], annot=True, fmt="d",
            cmap="Blues", ax=axes[i],
            xticklabels=["Eligible", "Not Eligible"],
            yticklabels=["Eligible", "Not Eligible"]
        )
        axes[i].set_title(f"{name}\nAccuracy: {r['accuracy']*100:.1f}%")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 Confusion matrices saved: outputs/confusion_matrices.png")


# ─────────────────────────────────────────
# STEP 5: PREDICTION FUNCTION
# ─────────────────────────────────────────

def predict_eligibility(age, income, family_members, employment, education, disability):
    """
    Makes a single prediction given raw user inputs.
    Returns: (prediction_label, confidence_score)
    """
    model = joblib.load("models/best_model.pkl")

    # Encode exactly as during training
    emp_enc = EMPLOYMENT_MAP.get(employment, 0)
    edu_enc = EDUCATION_MAP.get(education, 0)
    dis_enc = DISABILITY_MAP.get(disability, 0)

    features = np.array([[age, income, family_members, emp_enc, edu_enc, dis_enc]])
    prediction = model.predict(features)[0]
    confidence = model.predict_proba(features)[0][prediction]

    label = ELIGIBILITY_REVERSE[prediction]
    return label, round(confidence, 4)


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Loading and encoding dataset...")
    df = load_and_encode()

    print("\nTraining models...")
    results, best_name, best_model, X_test, y_test = train_models(df)

    save_model(best_model, best_name)
    plot_evaluation(results)

    # Test prediction
    print("\n" + "="*40)
    print("  SAMPLE PREDICTION TEST")
    print("="*40)
    label, conf = predict_eligibility(
        age=22, income=120000, family_members=5,
        employment="Unemployed", education="Undergraduate", disability="No"
    )
    print(f"  Prediction : {label}")
    print(f"  Confidence : {conf*100:.1f}%")
