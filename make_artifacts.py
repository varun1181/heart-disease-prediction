"""
Run once after training:  python make_artifacts.py
Creates artifacts.json, which the Streamlit dashboard reads for its
"Model Lineage & Metrics" and "Data Drift & Monitoring" tabs.
Needs: heart_2020_cleaned.csv, model.keras, preprocessor.pkl (same folder).
"""
import argparse
import json
import os
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

NUM_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
CAT_COLS = [
    "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking", "gender", "origin",
    "Diabetic", "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer",
    "AgeCategory", "GenHealth",
]


def load_data(path):
    # Same cleaning as train_model.py
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df = df.rename(columns={"Sex": "gender", "Race": "origin"})
    df["HeartDisease"] = df["HeartDisease"].map({"Yes": 1, "No": 0}).astype("int32")
    df["BMI"] = df["BMI"].clip(lower=15, upper=60)
    df["SleepTime"] = df["SleepTime"].clip(lower=3, upper=12)
    return df


def scores(y, p, t):
    pred = (p >= t).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "recall": float(recall_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred)),
    }


def dvc_md5(path):
    if os.path.exists(path):
        match = re.search(r"md5:\s*([0-9a-f]+)", open(path).read())
        return match.group(1) if match else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="heart_2020_cleaned.csv")
    ap.add_argument("--threshold", type=float, default=0.60)
    args = ap.parse_args()
    t = args.threshold

    df = load_data(args.data)
    x, y = df.drop(columns=["HeartDisease"]), df["HeartDisease"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pre = joblib.load("preprocessor.pkl")
    xtr, xte = pre.transform(x_train), pre.transform(x_test)

    model = tf.keras.models.load_model("model.keras")
    p_ann = model.predict(xte, batch_size=4096, verbose=0).ravel()

    print("Training baseline models for comparison...")
    weights = compute_sample_weight("balanced", y_train)
    logreg = LogisticRegression(max_iter=300, class_weight="balanced").fit(xtr, y_train)
    gboost = HistGradientBoostingClassifier(random_state=42).fit(
        xtr, y_train, sample_weight=weights
    )

    comparison = [
        {"Model": "Keras ANN (served)", **scores(y_test, p_ann, t)},
        {"Model": "Logistic Regression", **scores(y_test, logreg.predict_proba(xte)[:, 1], t)},
        {"Model": "Gradient Boosting", **scores(y_test, gboost.predict_proba(xte)[:, 1], t)},
    ]

    fpr, tpr, _ = roc_curve(y_test, p_ann)
    idx = np.linspace(0, len(fpr) - 1, 120).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, (p_ann >= t).astype(int)).ravel()

    thresholds = []
    for th in [0.50, 0.60, 0.70, 0.75]:
        s = scores(y_test, p_ann, th)
        thresholds.append({"Threshold": th, "Recall": s["recall"],
                           "Precision": s["precision"], "F1": s["f1"]})

    sample = x_train[NUM_COLS].sample(1000, random_state=42)
    reference = {
        "numeric": {c: [round(float(v), 2) for v in sample[c]] for c in NUM_COLS},
        "categorical": {c: x_train[c].value_counts(normalize=True).to_dict() for c in CAT_COLS},
    }

    out = {
        "threshold": t,
        "trained_at": datetime.fromtimestamp(os.path.getmtime("model.keras")).strftime("%Y-%m-%d %H:%M"),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_rate": float(y.mean()),
        "dataset_md5": dvc_md5(args.data + ".dvc"),
        "model_size_mb": round(os.path.getsize("model.keras") / 1e6, 2),
        "model_params": int(model.count_params()),
        "layer_units": [int(l.units) for l in model.layers if hasattr(l, "units")],
        "test_mean_score": float(p_ann.mean()),
        "comparison": comparison,
        "roc": {"fpr": [float(fpr[i]) for i in idx], "tpr": [float(tpr[i]) for i in idx]},
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "thresholds": thresholds,
        "reference": reference,
    }
    with open("artifacts.json", "w") as f:
        json.dump(out, f)
    print("Saved artifacts.json")


if __name__ == "__main__":
    main()