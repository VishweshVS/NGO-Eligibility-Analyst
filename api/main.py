"""
FastAPI Backend — NGO Beneficiary Eligibility Analyzer
Endpoints:
  GET    /beneficiaries          — list all records
  GET    /beneficiaries/{id}     — get one record
  POST   /beneficiaries          — add a record
  PUT    /beneficiaries/{id}     — update a record
  DELETE /beneficiaries/{id}     — delete a record
  POST   /train                  — train the ML model
  POST   /predict                — predict eligibility
  POST   /upload-csv             — (bonus) upload CSV
  GET    /analytics              — (bonus) dashboard stats
"""

import os, sys, json
import pandas as pd
import numpy as np
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import io

# Allow imports from parent dirs
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.train_model import (
    load_and_encode, train_models, save_model, plot_evaluation,
    predict_eligibility, EMPLOYMENT_MAP, EDUCATION_MAP,
    DISABILITY_MAP, ELIGIBILITY_REVERSE
)

app = FastAPI(
    title="NGO Beneficiary Eligibility API",
    description="AI-powered API to determine NGO beneficiary eligibility",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

DATA_PATH = "ngo_eligibility/data/beneficiaries.csv"


# ─────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────

class BeneficiaryCreate(BaseModel):
    applicant_name: str
    age: int = Field(..., ge=1, le=120)
    family_income: float = Field(..., ge=0)
    family_members: int = Field(..., ge=1)
    employment_status: str
    education_level: str
    disability_status: str
    eligibility_status: Optional[str] = None

class PredictInput(BaseModel):
    age: int
    family_income: float
    family_members: int
    employment_status: str   # Unemployed | Part-Time | Self-Employed | Full-Time
    education_level: str     # No Education | Primary | Secondary | Undergraduate | Postgraduate
    disability_status: str   # Yes | No


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def load_df():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset not found. Please generate it first.")
    return pd.read_csv(DATA_PATH)

def save_df(df: pd.DataFrame):
    df.to_csv(DATA_PATH, index=False)


# ─────────────────────────────────────────
# CRUD ENDPOINTS
# ─────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "NGO Eligibility API is running!", "docs": "/docs"}

@app.get("/beneficiaries")
def get_all():
    df = load_df()
    return df.to_dict(orient="records")

@app.get("/beneficiaries/{id}")
def get_by_id(id: int):
    df = load_df()
    record = df[df["ID"] == id]
    if record.empty:
        raise HTTPException(status_code=404, detail=f"No beneficiary with ID {id}")
    return record.iloc[0].to_dict()

@app.post("/beneficiaries", status_code=201)
def create_beneficiary(data: BeneficiaryCreate):
    df = load_df()
    new_id = int(df["ID"].max()) + 1 if not df.empty else 1
    new_row = {
        "ID": new_id,
        "Applicant Name": data.applicant_name,
        "Age": data.age,
        "Family Income": data.family_income,
        "Family Members": data.family_members,
        "Employment Status": data.employment_status,
        "Education Level": data.education_level,
        "Disability Status": data.disability_status,
        "Eligibility Status": data.eligibility_status or "Unknown"
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_df(df)
    return {"message": "Beneficiary created", "id": new_id, "data": new_row}

@app.put("/beneficiaries/{id}")
def update_beneficiary(id: int, data: BeneficiaryCreate):
    df = load_df()
    idx = df.index[df["ID"] == id].tolist()
    if not idx:
        raise HTTPException(status_code=404, detail=f"No beneficiary with ID {id}")
    i = idx[0]
    df.at[i, "Applicant Name"]    = data.applicant_name
    df.at[i, "Age"]               = data.age
    df.at[i, "Family Income"]     = data.family_income
    df.at[i, "Family Members"]    = data.family_members
    df.at[i, "Employment Status"] = data.employment_status
    df.at[i, "Education Level"]   = data.education_level
    df.at[i, "Disability Status"] = data.disability_status
    if data.eligibility_status:
        df.at[i, "Eligibility Status"] = data.eligibility_status
    save_df(df)
    return {"message": "Beneficiary updated", "id": id}

@app.delete("/beneficiaries/{id}")
def delete_beneficiary(id: int):
    df = load_df()
    if id not in df["ID"].values:
        raise HTTPException(status_code=404, detail=f"No beneficiary with ID {id}")
    df = df[df["ID"] != id]
    save_df(df)
    return {"message": f"Beneficiary {id} deleted"}


# ─────────────────────────────────────────
# ML ENDPOINTS
# ─────────────────────────────────────────

@app.post("/train")
def train_endpoint():
    """Train the ML model on the current dataset."""
    try:
        df = load_and_encode(DATA_PATH)
        results, best_name, best_model, _, _ = train_models(df)
        save_model(best_model, best_name)
        plot_evaluation(results)

        summary = {}
        for name, r in results.items():
            summary[name] = {
                "accuracy":  round(r["accuracy"], 4),
                "precision": round(r["precision"], 4),
                "recall":    round(r["recall"], 4)
            }

        best = summary[best_name]
        return {
            "message": "Model trained successfully",
            "best_model": best_name,
            "accuracy": best["accuracy"],
            "precision": best["precision"],
            "recall": best["recall"],
            "all_models": summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def predict_endpoint(data: PredictInput):
    """Predict eligibility for a new applicant."""
    if not os.path.exists("models/best_model.pkl"):
        raise HTTPException(status_code=400, detail="Model not trained yet. Call POST /train first.")

    label, confidence = predict_eligibility(
        age=data.age,
        income=data.family_income,
        family_members=data.family_members,
        employment=data.employment_status,
        education=data.education_level,
        disability=data.disability_status
    )
    return {
        "prediction": label,
        "confidence": confidence,
        "confidence_percent": f"{confidence*100:.1f}%"
    }


# ─────────────────────────────────────────
# BONUS: ANALYTICS + CSV UPLOAD
# ─────────────────────────────────────────

@app.get("/analytics")
def analytics():
    df = load_df()
    return {
        "total_applicants": len(df),
        "eligible": int((df["Eligibility Status"] == "Eligible").sum()),
        "not_eligible": int((df["Eligibility Status"] == "Not Eligible").sum()),
        "average_income": round(df["Family Income"].mean(), 2),
        "average_age": round(df["Age"].mean(), 2),
        "average_family_size": round(df["Family Members"].mean(), 2),
        "disability_count": int((df["Disability Status"] == "Yes").sum())
    }

@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """Upload a CSV file with beneficiary data."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")

    content = await file.read()
    new_df = pd.read_csv(io.StringIO(content.decode("utf-8")))

    required_cols = {"Applicant Name", "Age", "Family Income",
                     "Family Members", "Employment Status",
                     "Education Level", "Disability Status"}
    missing = required_cols - set(new_df.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

    existing_df = load_df()
    start_id = int(existing_df["ID"].max()) + 1 if not existing_df.empty else 1
    new_df["ID"] = range(start_id, start_id + len(new_df))
    if "Eligibility Status" not in new_df.columns:
        new_df["Eligibility Status"] = "Unknown"

    combined = pd.concat([existing_df, new_df], ignore_index=True)
    save_df(combined)
    return {"message": f"{len(new_df)} records uploaded successfully", "total": len(combined)}
