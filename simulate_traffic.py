"""
Demo of the drift monitor.  Run from the project folder:

    python simulate_traffic.py normal   # typical respondents  -> mostly OK
    python simulate_traffic.py drift    # older, unwell users  -> flagged

Your current prediction_log.csv is saved as a backup first.
The simulated rows are sampled from the survey data, so use this for a demo only.
"""
import argparse
import os
from datetime import datetime

import joblib
import pandas as pd
import tensorflow as tf

from monitoring import LOG_FILE, log_prediction

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["normal", "drift"])
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--data", default="heart_2020_cleaned.csv")
args = ap.parse_args()

df = pd.read_csv(args.data).drop_duplicates().reset_index(drop=True)
df = df.rename(columns={"Sex": "gender", "Race": "origin"})
df["BMI"] = df["BMI"].clip(15, 60)
df["SleepTime"] = df["SleepTime"].clip(3, 12)
x = df.drop(columns=["HeartDisease"])

if args.mode == "drift":
    older = x["AgeCategory"].isin(["70-74", "75-79", "80 or older"])
    unwell = x["GenHealth"].isin(["Poor", "Fair"])
    x = x[older & unwell]

sample = x.sample(args.n, random_state=7).reset_index(drop=True)

pre = joblib.load("preprocessor.pkl")
model = tf.keras.models.load_model("model.keras")
scores = model.predict(pre.transform(sample), verbose=0).ravel()

if LOG_FILE.exists():
    backup = f"prediction_log_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
    os.rename(LOG_FILE, backup)
    print(f"Saved your existing log as {backup}")

for i in range(len(sample)):
    log_prediction(sample.iloc[[i]], scores[i])
print(f"Logged {len(sample)} simulated '{args.mode}' predictions to {LOG_FILE}")