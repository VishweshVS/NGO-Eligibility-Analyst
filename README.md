# 🤝 NGO Beneficiary Eligibility Analyzer

An AI-powered application that helps NGOs determine whether an applicant is eligible for support programs such as educational scholarships, food assistance, medical aid, and skill development.

---

## 📁 Project Structure

```
ngo_eligibility/
├── data/
│   ├── generate_dataset.py        # Step 1: Creates the CSV dataset
│   ├── explore_and_preprocess.py  # Step 2 & 3: Exploration + Preprocessing
│   └── beneficiaries.csv          # Generated dataset (after running Step 1)
├── models/
│   ├── train_model.py             # Step 4, 5, 6: Training + Prediction + Evaluation
│   ├── best_model.pkl             # Saved ML model (after training)
│   └── model_meta.json            # Encoding maps used during training
├── api/
│   └── main.py                    # FastAPI backend (all endpoints)
├── ui/
│   └── app.py                     # Streamlit frontend
├── outputs/
│   ├── exploration_charts.png     # Charts from Step 2
│   └── confusion_matrices.png     # Model evaluation charts
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Install Dependencies

```bash
pip install fastapi uvicorn pandas numpy scikit-learn matplotlib seaborn joblib python-multipart streamlit
```

### 2. Generate the Dataset

```bash
cd ngo_eligibility
python data/generate_dataset.py
```

### 3. Explore & Preprocess the Dataset

```bash
python data/explore_and_preprocess.py
```

### 4. Train the ML Model (standalone)

```bash
python models/train_model.py
```

### 5. Start the FastAPI Backend

```bash
uvicorn api.main:app --reload --port 8000
```

Open API docs at: http://127.0.0.1:8000/docs

### 6. Start the Streamlit UI (optional)

```bash
streamlit run ui/app.py
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/beneficiaries` | List all beneficiaries |
| GET | `/beneficiaries/{id}` | Get record by ID |
| POST | `/beneficiaries` | Add a new record |
| PUT | `/beneficiaries/{id}` | Update a record |
| DELETE | `/beneficiaries/{id}` | Delete a record |
| POST | `/train` | Train the ML model |
| POST | `/predict` | Predict eligibility |
| GET | `/analytics` | Dashboard statistics |
| POST | `/upload-csv` | Upload CSV file |

### Sample: Predict Eligibility

**Request:**
```json
POST /predict
{
  "age": 22,
  "family_income": 120000,
  "family_members": 5,
  "employment_status": "Unemployed",
  "education_level": "Undergraduate",
  "disability_status": "No"
}
```

**Response:**
```json
{
  "prediction": "Eligible",
  "confidence": 0.89,
  "confidence_percent": "89.0%"
}
```

---

## 🧠 Machine Learning

### Algorithm Used
- **Decision Tree**: Simple, interpretable tree of if-else rules
- **Random Forest**: Ensemble of 100 decision trees (typically more accurate)

### Features Used for Prediction
| Feature | Type | Description |
|---------|------|-------------|
| Age | Numeric | Applicant's age |
| Family Income | Numeric | Annual household income (₹) |
| Family Members | Numeric | Number of people in household |
| Employment Status | Categorical | Unemployed / Part-Time / Self-Employed / Full-Time |
| Education Level | Categorical | No Education → Postgraduate |
| Disability Status | Categorical | Yes / No |

### Label Encoding
Categorical text values are converted to numbers before training:
- Employment: Unemployed=0, Part-Time=1, Self-Employed=2, Full-Time=3
- Education: No Education=0, Primary=1, Secondary=2, Undergraduate=3, Postgraduate=4
- Disability: No=0, Yes=1

### Evaluation Metrics Explained
- **Accuracy**: % of all predictions that were correct
- **Precision**: Of all "Eligible" predictions, how many were actually eligible?
- **Recall**: Of all actually eligible applicants, how many did we correctly identify?
- **Confusion Matrix**: Grid showing correct vs incorrect predictions

---

## 📊 Features Implemented

- [x] Dataset creation (300 realistic records)
- [x] Data exploration with statistics and charts
- [x] Data preprocessing (label encoding, missing value handling)
- [x] Decision Tree + Random Forest model training
- [x] Eligibility prediction with confidence score
- [x] Model evaluation (accuracy, precision, recall, confusion matrix)
- [x] Full REST API with FastAPI
- [x] Streamlit UI dashboard
- [x] Bonus: Analytics dashboard
- [x] Bonus: CSV upload endpoint
- [x] Bonus: Model comparison (Decision Tree vs Random Forest)

---

## 📚 Learning Outcomes

- **Dataset Creation**: Synthetic but realistic data generation
- **Preprocessing**: Why encoding and cleaning are essential before ML
- **Model Training**: How classifiers learn patterns from labeled data
- **Prediction**: How a trained model makes decisions on new inputs
- **Evaluation**: Why we need multiple metrics beyond accuracy
- **FastAPI**: How to expose ML models as REST APIs
- **Streamlit**: How to build a UI for AI applications
