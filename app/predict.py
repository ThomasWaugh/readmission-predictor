import joblib
import pandas as pd
import os

# Load the model pipeline once when the app starts
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'pipeline.joblib')
pipeline = joblib.load(MODEL_PATH)

def predict_readmission(data: dict) -> dict:
    # Rename underscore keys back to hyphenated column names the model expects
    rename_map = {
        'glyburide_metformin': 'glyburide-metformin',
        'glipizide_metformin': 'glipizide-metformin',
        'glimepiride_pioglitazone': 'glimepiride-pioglitazone',
        'metformin_rosiglitazone': 'metformin-rosiglitazone',
        'metformin_pioglitazone': 'metformin-pioglitazone',
    }
    for old_key, new_key in rename_map.items():
        if old_key in data:
            data[new_key] = data.pop(old_key)

    df = pd.DataFrame([data])
    probability = pipeline.predict_proba(df)[0][1]
    label = 'High Risk' if probability >= 0.5 else 'Low Risk'

    return {
        'risk_label': label,
        'probability': round(float(probability), 4)
    }