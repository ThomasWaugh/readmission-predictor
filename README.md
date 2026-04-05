# Readmission Risk Predictor

A machine learning tool that predicts the likelihood of a diabetic patient being readmitted to hospital within 30 days of discharge, based on admission details, diagnoses, medications, and prior visit history.

Built with FastAPI, XGBoost, and scikit-learn. Designed to demonstrate end-to-end ML engineering — from messy real-world data to a deployed, interactive clinical risk tool.

**[Live demo →](https://readmission-predictor.onrender.com)**

![Python](https://img.shields.io/badge/Python-3.13-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-latest-green) ![XGBoost](https://img.shields.io/badge/XGBoost-3.2-orange) ![Docker](https://img.shields.io/badge/Docker-containerised-blue) ![Deployed on Render](https://img.shields.io/badge/Deployed-Render-purple)

---

## What it does

Hospital readmission within 30 days is a key quality metric in healthcare — it is costly, often preventable, and frequently used as a proxy for care quality. Identifying high-risk patients at the point of discharge allows clinical teams to intervene: closer follow-up, medication reconciliation, community support referrals.

This tool accepts patient data at the point of admission or discharge and returns:

- **Risk label** — High Risk or Low Risk of 30-day readmission
- **Probability score** — the raw model output, expressed as a percentage
- **Visual indicator** — a probability bar scaled to the prediction confidence

The model was trained on the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), a real-world dataset of 101,766 diabetic inpatient encounters from 130 US hospitals between 1999 and 2008.

---

## Who would use this

- **Clinical teams** reviewing patients flagged for early discharge who want an objective readmission risk signal alongside their clinical judgement
- **Ward pharmacists** identifying patients where medication complexity may be driving readmission risk
- **Discharge coordinators** prioritising community follow-up resources for high-risk patients
- **Healthcare data scientists** exploring how ML can be integrated into clinical decision support workflows

---

## How it works

```
Patient data (demographics, diagnoses, medications, visit history)
        │
        ▼
   FastAPI endpoint (/predict)
        │
        ▼
   scikit-learn preprocessing pipeline
   ┌─────────────────────────────────┐
   │ StandardScaler (numeric)         │
   │ OneHotEncoder (categorical)      │
   │ Feature engineering:             │
   │   - num_diabetes_meds            │
   │   - total_visits                 │
   │   - lab_procedures_per_day       │
   └─────────────────────────────────┘
        │
        ▼
   XGBoost classifier
   (scale_pos_weight to handle 89/11 class imbalance)
        │
        ▼
   JSON response
   (risk_label, probability)
```

The preprocessing pipeline is saved alongside the model using joblib, ensuring that the exact transformations applied during training are reproduced at inference time. ICD-9 diagnosis codes are bucketed into 9 clinical categories (Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other) before encoding.

---

## Model performance

| Model | ROC-AUC |
|---|---|
| Logistic Regression (baseline) | 0.6446 |
| XGBoost | **0.6753** |

ROC-AUC is used rather than accuracy due to class imbalance — only 11.2% of encounters result in a 30-day readmission. Published literature on this dataset typically reports ROC-AUC in the range of 0.63–0.72.

---

## Example

Input:

```json
{
  "race": "Caucasian",
  "gender": "Female",
  "age": 7,
  "admission_type_id": 1,
  "discharge_disposition_id": 1,
  "admission_source_id": 7,
  "time_in_hospital": 5,
  "num_lab_procedures": 41,
  "num_procedures": 1,
  "num_medications": 12,
  "number_outpatient": 0,
  "number_emergency": 0,
  "number_inpatient": 1,
  "diag_1": "Circulatory",
  "diag_2": "Diabetes",
  "diag_3": "Other",
  "number_diagnoses": 9,
  "max_glu_serum": "None",
  "A1Cresult": "None",
  "insulin": "Steady",
  "num_diabetes_meds": 1,
  "total_visits": 1,
  "lab_procedures_per_day": 8.2
}
```

Output:

```json
{
  "risk_label": "High Risk",
  "probability": 0.533
}
```

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.13, FastAPI |
| ML | XGBoost, scikit-learn |
| Data | pandas, numpy |
| Data validation | Pydantic v2 |
| Frontend | Vanilla HTML/CSS/JS |
| Containerisation | Docker |
| Deployment | Render |

---

## Running locally

```bash
git clone https://github.com/ThomasWaugh/readmission-predictor.git
cd readmission-predictor
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the web interface, or http://localhost:8000/docs for the interactive API docs.

With Docker:

```bash
docker build -t readmission-predictor .
docker run -p 8000:8000 readmission-predictor
```

---

## Project structure

```
readmission-predictor/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + routes
│   ├── predict.py           # Model loading + inference logic
│   └── schema.py            # Pydantic request model
├── frontend/
│   └── index.html           # Clinical UI
├── model/
│   └── pipeline.joblib      # Trained XGBoost pipeline
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Limitations and responsible use

This tool is designed as a decision support aid, not a replacement for clinical judgement. There are important limitations to understand:

**Model performance is moderate.** A ROC-AUC of 0.68 means the model has meaningful predictive signal but is far from definitive. Roughly one in three high-risk predictions will be incorrect. It should inform, not determine, clinical decisions.

**The dataset is from 1999–2008.** Diabetes management, medications, and clinical protocols have changed significantly. The model reflects the patterns of a specific historical cohort and may not generalise to current practice.

**Features are limited.** The model sees only structured admission data — it has no access to the content of clinical notes, imaging, lab trends, social circumstances, or patient-reported outcomes, all of which are relevant to readmission risk.

**Class imbalance is a fundamental challenge.** Only 11.2% of encounters in the training data resulted in a 30-day readmission. Even with class weighting, the model trades precision for recall — casting a wide net to avoid missing high-risk patients, at the cost of more false positives.

**Not validated for clinical use.** This tool has not undergone clinical validation, regulatory review, or testing against established clinical decision support standards. It is a portfolio demonstration project, not a medical device.

---

## Background

Built by Tom Waugh as part of a health tech AI/ML portfolio. The feature engineering decisions — ICD-9 bucketing into clinical categories, treatment of missing A1C and glucose values as clinically meaningful rather than noise, use of ROC-AUC over accuracy for imbalanced medical data — reflect a biomedical background (Human Biology & Infectious Disease) applied to ML engineering, not generic data science.

---

## Licence

MIT
