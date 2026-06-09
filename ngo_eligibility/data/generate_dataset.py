"""
Step 1: Dataset Creation
This script generates a realistic beneficiary dataset for NGO eligibility analysis.
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# Define possible values for categorical fields
EDUCATION_LEVELS = ["No Education", "Primary", "Secondary", "Undergraduate", "Postgraduate"]
EMPLOYMENT_STATUSES = ["Unemployed", "Self-Employed", "Part-Time", "Full-Time"]
NAMES = [
    "Ravi Kumar", "Priya Sharma", "Arjun Nair", "Meena Pillai", "Suresh Menon",
    "Anitha Das", "Rajesh Patel", "Kavitha Reddy", "Vijay Singh", "Lakshmi Iyer",
    "Deepak Joshi", "Sunita Rao", "Arun Verma", "Pooja Gupta", "Kiran Bose",
    "Nalini Krishnan", "Manoj Tiwari", "Rekha Nambiar", "Sanjay Mishra", "Divya Menon",
    "Harish Nair", "Geeta Sharma", "Prakash Kumar", "Sindhu Pillai", "Vinod Rao",
    "Anjali Das", "Ramesh Patel", "Latha Reddy", "Sunil Singh", "Radha Iyer",
    "Biju Joseph", "Saritha Thomas", "Anil Mathew", "Bindu Varghese", "George Kurian",
    "Sheeba Antony", "Thomas Chacko", "Mary Paulose", "Jose Alias", "Anu Baby"
]

def determine_eligibility(row):
    """
    Rule-based eligibility logic:
    - Eligible if income is low, unemployed/part-time, large family, low education, or disabled
    """
    score = 0

    # Income scoring (lower income = higher score)
    if row["Family Income"] < 100000:
        score += 3
    elif row["Family Income"] < 200000:
        score += 2
    elif row["Family Income"] < 300000:
        score += 1

    # Employment scoring
    if row["Employment Status"] == "Unemployed":
        score += 3
    elif row["Employment Status"] == "Part-Time":
        score += 2
    elif row["Employment Status"] == "Self-Employed":
        score += 1

    # Family size scoring (more members = more need)
    if row["Family Members"] >= 6:
        score += 2
    elif row["Family Members"] >= 4:
        score += 1

    # Education scoring (less education = more need)
    edu_map = {"No Education": 3, "Primary": 2, "Secondary": 1, "Undergraduate": 0, "Postgraduate": 0}
    score += edu_map[row["Education Level"]]

    # Disability bonus
    if row["Disability Status"] == "Yes":
        score += 2

    # Age scoring (young or elderly = more need)
    if row["Age"] < 18 or row["Age"] > 60:
        score += 1

    # Eligible if score is above threshold (add some randomness to avoid perfect linearity)
    threshold = 5
    return "Eligible" if score >= threshold else "Not Eligible"


def generate_dataset(n=300):
    records = []
    used_names = []

    for i in range(n):
        # Generate a unique name
        name = random.choice(NAMES) + f" {random.randint(1, 99)}"

        age = random.randint(16, 70)
        income = int(np.random.exponential(scale=200000))
        income = max(10000, min(income, 800000))  # clamp between 10k and 8L
        family_members = random.randint(1, 9)
        employment = random.choice(EMPLOYMENT_STATUSES)
        education = random.choice(EDUCATION_LEVELS)
        disability = random.choice(["Yes", "No", "No", "No"])  # 25% disabled

        row = {
            "ID": i + 1,
            "Applicant Name": name,
            "Age": age,
            "Family Income": income,
            "Family Members": family_members,
            "Employment Status": employment,
            "Education Level": education,
            "Disability Status": disability,
        }
        row["Eligibility Status"] = determine_eligibility(row)
        records.append(row)

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    df = generate_dataset(300)
    df.to_csv("ngo_eligibility/data/beneficiaries.csv", index=False)
    print("✅ Dataset created: data/beneficiaries.csv")
    print(f"\nTotal Records     : {len(df)}")
    print(f"Eligible          : {(df['Eligibility Status'] == 'Eligible').sum()}")
    print(f"Not Eligible      : {(df['Eligibility Status'] == 'Not Eligible').sum()}")
    print(f"Avg Family Income : ₹{df['Family Income'].mean():,.0f}")
    print("\nSample Records:")
    print(df.head(5).to_string(index=False))
