import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
from scipy import stats

LOG_FILE = Path("prediction_log.csv")
NUM_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]


def log_prediction(input_df: pd.DataFrame, score: float) -> None:
    """Call this after every prediction in app.py."""
    row = input_df.iloc[0].to_dict()
    row["score"] = round(float(score), 4)
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    new_file = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def drift_report(train_csv="heart_2020_cleaned.csv", min_rows=30):
    if not LOG_FILE.exists():
        print("No predictions logged yet.")
        return
    live = pd.read_csv(LOG_FILE)
    if len(live) < min_rows:
        print(f"Only {len(live)} logged rows. Need at least {min_rows}.")
        return
    train = pd.read_csv(train_csv).drop_duplicates()
    train = train.rename(columns={"Sex": "gender", "Race": "origin"})
    train["BMI"] = train["BMI"].clip(lower=15, upper=60)
    train["SleepTime"] = train["SleepTime"].clip(lower=3, upper=12)

    print(f"Compared {len(live)} live rows with {len(train)} training rows\n")
    for col in NUM_COLS:
        _, p = stats.ks_2samp(train[col], live[col])
        print(f"{col:16s} KS p-value = {p:.4f}  {'DRIFT' if p < 0.05 else 'ok'}")

    for col in [c for c in live.columns if c not in NUM_COLS + ["score", "timestamp"]]:
        if col not in train.columns:
            continue
        live_vals = live[col].dropna()
        if live_vals.empty:
            continue
        cats = sorted(set(train[col].dropna()) | set(live_vals))
        expected = train[col].value_counts(normalize=True).reindex(cats, fill_value=0)
        observed = live_vals.value_counts().reindex(cats, fill_value=0)
        if observed.sum() == 0:
            continue
        expected_counts = (expected * observed.sum()).clip(lower=0.5)
        expected_counts *= observed.sum() / expected_counts.sum()
        _, p = stats.chisquare(observed, expected_counts)
        print(f"{col:16s} chi2 p-value = {p:.4f}  {'DRIFT' if p < 0.05 else 'ok'}")

    print(f"\nAverage live score: {live['score'].mean():.3f}")


if __name__ == "__main__":
    drift_report()