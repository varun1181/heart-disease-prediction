from pathlib import Path

import joblib
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent

SAMPLE = {
    "BMI": 27.0, "PhysicalHealth": 0.0, "MentalHealth": 0.0, "SleepTime": 7.0,
    "Smoking": "No", "AlcoholDrinking": "No", "Stroke": "No",
    "DiffWalking": "No", "gender": "Female", "origin": "White",
    "Diabetic": "No", "PhysicalActivity": "Yes", "Asthma": "No",
    "KidneyDisease": "No", "SkinCancer": "No",
    "AgeCategory": "55-59", "GenHealth": "Good",
}


def test_model_predicts_valid_probability():
    prep = joblib.load(ROOT / "preprocessor.pkl")
    model = tf.keras.models.load_model(ROOT / "model.keras")
    x = prep.transform(pd.DataFrame([SAMPLE]))
    p = float(model.predict(x, verbose=0)[0][0])
    assert 0.0 <= p <= 1.0