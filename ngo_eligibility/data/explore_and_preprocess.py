"""
Step 2 & 3: Dataset Exploration + Data Preprocessing
- Explores the dataset with stats and visualizations
- Cleans and prepares data for machine learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import os

os.makedirs("outputs", exist_ok=True)


# ─────────────────────────────────────────
# STEP 2: DATASET EXPLORATION
# ─────────────────────────────────────────

def explore_dataset(df: pd.DataFrame):
    print("=" * 50)
    print("       DATASET EXPLORATION")
    print("=" * 50)

    print(f"\n📋 Total Records         : {len(df)}")
    print(f"📊 Columns               : {list(df.columns)}")
    print(f"💰 Avg Family Income     : ₹{df['Family Income'].mean():,.0f}")
    print(f"✅ Eligible Applicants   : {(df['Eligibility Status'] == 'Eligible').sum()}")
    print(f"❌ Not Eligible          : {(df['Eligibility Status'] == 'Not Eligible').sum()}")

    print("\n🔍 Missing Values:")
    print(df.isnull().sum())

    print("\n📈 Data Types:")
    print(df.dtypes)

    # Plot 1: Income Distribution
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    sns.histplot(df["Family Income"], bins=20, color="steelblue", kde=True)
    plt.title("Income Distribution")
    plt.xlabel("Family Income (₹)")
    plt.ylabel("Count")

    # Plot 2: Eligibility Distribution
    plt.subplot(1, 3, 2)
    counts = df["Eligibility Status"].value_counts()
    colors = ["#4CAF50", "#F44336"]
    plt.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=colors, startangle=140)
    plt.title("Eligibility Distribution")

    # Plot 3: Education Level Distribution
    plt.subplot(1, 3, 3)
    edu_order = ["No Education", "Primary", "Secondary", "Undergraduate", "Postgraduate"]
    edu_counts = df["Education Level"].value_counts().reindex(edu_order)
    sns.barplot(x=edu_counts.values, y=edu_counts.index, palette="Blues_r")
    plt.title("Education Level Distribution")
    plt.xlabel("Count")

    plt.tight_layout()
    plt.savefig("outputs/exploration_charts.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n📊 Charts saved to: outputs/exploration_charts.png")


# ─────────────────────────────────────────
# STEP 3: DATA PREPROCESSING
# ─────────────────────────────────────────

def preprocess_dataset(df: pd.DataFrame):
    """
    WHY PREPROCESSING?
    - ML models only understand numbers, not text like "Unemployed" or "Yes"
    - Missing values cause errors during training
    - Inconsistent formats lead to wrong predictions

    WHAT HAPPENS WITHOUT CLEANING?
    - Model crashes or gives garbage predictions
    - Biased results from messy data
    """

    print("\n" + "=" * 50)
    print("       DATA PREPROCESSING")
    print("=" * 50)

    df = df.copy()

    # 1. Drop non-feature columns
    df.drop(columns=["ID", "Applicant Name"], inplace=True)
    print("✅ Dropped ID and Name columns (not useful for prediction)")

    # 2. Handle missing values (fill with mode for categoricals, median for numerics)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    print("✅ Missing values handled")

    # 3. Label Encoding — converts text categories to numbers
    #    Example: "Unemployed"→0, "Part-Time"→1, "Self-Employed"→2, "Full-Time"→3
    le = LabelEncoder()
    categorical_cols = ["Employment Status", "Education Level", "Disability Status", "Eligibility Status"]

    encoders = {}
    for col in categorical_cols:
        df[col] = le.fit(df[col]).transform(df[col])
        encoders[col] = le.classes_.tolist()
        print(f"   Encoded '{col}': {le.classes_.tolist()} → {list(range(len(le.classes_)))}")

    print("\n✅ Label Encoding complete")
    print("\nProcessed Data Sample:")
    print(df.head(3).to_string(index=False))

    return df, encoders


if __name__ == "__main__":
    df = pd.read_csv("ngo_eligibility/data/beneficiaries.csv")
    
    explore_dataset(df)
    processed_df, encoders = preprocess_dataset(df)
    processed_df.to_csv("ngo_eligibility/data/processed_beneficiaries.csv", index=False)
    print("\n✅ Processed dataset saved: data/processed_beneficiaries.csv")
