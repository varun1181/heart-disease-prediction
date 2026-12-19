import json
from pathlib import Path

import joblib
import pandas as pd
import tensorflow as tf

import monitoring

ROOT = Path(__file__).resolve().parent.parent

LOW_RISK_SAMPLE = {
    "BMI": 24.0, "PhysicalHealth": 0.0, "MentalHealth": 0.0, "SleepTime": 7.0,
    "Smoking": "No", "AlcoholDrinking": "No", "Stroke": "No",
    "DiffWalking": "No", "gender": "Female", "origin": "White",
    "Diabetic": "No", "PhysicalActivity": "Yes", "Asthma": "No",
    "KidneyDisease": "No", "SkinCancer": "No",
    "AgeCategory": "30-34", "GenHealth": "Very good",
}

HIGH_RISK_SAMPLE = {
    "BMI": 34.5, "PhysicalHealth": 20.0, "MentalHealth": 10.0, "SleepTime": 5.0,
    "Smoking": "Yes", "AlcoholDrinking": "No", "Stroke": "Yes",
    "DiffWalking": "Yes", "gender": "Male", "origin": "White",
    "Diabetic": "Yes", "PhysicalActivity": "No", "Asthma": "Yes",
    "KidneyDisease": "Yes", "SkinCancer": "No",
    "AgeCategory": "70-74", "GenHealth": "Poor",
}


def test_model_predicts_valid_probability():
    prep = joblib.load(ROOT / "preprocessor.pkl")
    model = tf.keras.models.load_model(ROOT / "model.keras")
    x = prep.transform(pd.DataFrame([LOW_RISK_SAMPLE, HIGH_RISK_SAMPLE]))
    assert x.shape == (2, 34)
    probs = model.predict(x, verbose=0).ravel()
    assert all(0.0 <= float(p) <= 1.0 for p in probs)
    assert float(probs[1]) > float(probs[0])


def test_artifacts_json_schema():
    path = ROOT / "artifacts.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("threshold", "comparison", "roc", "confusion", "thresholds", "reference"):
        assert key in data


def test_monitoring_log_prediction(tmp_path, monkeypatch):
    log_path = tmp_path / "prediction_log.csv"
    monkeypatch.setattr(monitoring, "LOG_FILE", log_path)
    monitoring.log_prediction(pd.DataFrame([LOW_RISK_SAMPLE]), 0.1234)
    df = pd.read_csv(log_path)
    assert len(df) == 1
    assert "score" in df.columns and "timestamp" in df.columns
