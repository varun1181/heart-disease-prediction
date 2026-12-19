"""
Standalone training script for the Heart Disease Prediction ANN project.
Now with MLflow experiment tracking.
Produces:
  - model.keras (and heart_disease_ann.keras)
  - preprocessor.pkl
"""
import argparse
import os
import warnings

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.metrics import AUC, Precision, Recall
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.regularizers import l1_l2

warnings.filterwarnings("ignore")

AGE_ORDER = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
    "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
]
HEALTH_ORDER = ["Poor", "Fair", "Good", "Very good", "Excellent"]

NUM_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
OHE_COLS = [
    "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking",
    "gender", "origin", "Diabetic", "PhysicalActivity",
    "Asthma", "KidneyDisease", "SkinCancer",
]
ORD_COLS = ["AgeCategory", "GenHealth"]

THRESHOLDS = [0.50, 0.60, 0.70, 0.75]


def build_optimizer(name: str, lr: float):
    return {
        "Adam": Adam(learning_rate=lr),
        "RMSprop": RMSprop(learning_rate=lr),
        "SGD": SGD(learning_rate=lr),
    }[name]


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset '{csv_path}' not found. Place heart_2020_cleaned.csv in the project directory."
        )
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path}: {df.shape}")
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"After deduplication: {df.shape}")
    mlflow.log_param("rows_raw", rows_before)
    mlflow.log_param("rows_after_dedup", len(df))

    df = df.rename(columns={"Sex": "gender", "Race": "origin"})
    df["HeartDisease"] = df["HeartDisease"].map({"Yes": 1, "No": 0}).astype("int32")
    df["BMI"] = df["BMI"].clip(lower=15, upper=60)
    df["SleepTime"] = df["SleepTime"].clip(lower=3, upper=12)
    return df


def build_preprocessor() -> ColumnTransformer:
    num_pipeline = Pipeline(steps=[("scaler", StandardScaler())])
    ohe_pipeline = Pipeline(
        steps=[("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))]
    )
    ordinal_pipeline = Pipeline(
        steps=[
            ("ordinal", OrdinalEncoder(categories=[AGE_ORDER, HEALTH_ORDER])),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUM_COLS),
            ("ohe", ohe_pipeline, OHE_COLS),
            ("ordinal", ordinal_pipeline, ORD_COLS),
        ]
    )


def build_ann_from_params(input_dim: int, params: dict) -> Sequential:
    model = Sequential()
    model.add(Input(shape=(input_dim,)))
    for i in range(params["n_layers"]):
        model.add(
            Dense(
                params[f"units{i}"],
                activation=params["activation"],
                kernel_regularizer=l1_l2(l1=params[f"reg{i}"], l2=params[f"reg{i}"]),
            )
        )
        model.add(BatchNormalization())
        model.add(Dropout(params[f"dropout{i}"]))
    model.add(Dense(1, activation="sigmoid"))
    return model


def run_optuna_tuning(x_train, y_train, class_weights: dict, n_trials: int = 10) -> dict:
    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "n_layers": trial.suggest_int("n_layers", 1, 4),
            "optimizer": trial.suggest_categorical("optimizer", ["Adam", "RMSprop", "SGD"]),
            "activation": trial.suggest_categorical("activation", ["tanh", "relu"]),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }
        for i in range(params["n_layers"]):
            params[f"units{i}"] = trial.suggest_int(f"units{i}", 16, 128)
            params[f"dropout{i}"] = trial.suggest_float(f"dropout{i}", 0.0, 0.5)
            params[f"reg{i}"] = trial.suggest_float(f"reg{i}", 1e-5, 1e-2, log=True)

        model = build_ann_from_params(x_train.shape[1], params)
        model.compile(
            optimizer=build_optimizer(params["optimizer"], params["learning_rate"]),
            loss="binary_crossentropy",
            metrics=[AUC(name="auc")],
        )
        es = EarlyStopping(monitor="val_auc", mode="max", patience=3, restore_best_weights=True)
        hist = model.fit(
            x_train,
            y_train,
            epochs=15,
            batch_size=params["batch_size"],
            validation_split=0.2,
            class_weight=class_weights,
            callbacks=[es],
            verbose=0,
        )
        score = max(hist.history["val_auc"])
        # MLflow: record every Optuna trial's score as one point on a chart
        mlflow.log_metric("trial_val_auc", score, step=trial.number)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print("Best Val AUC:", study.best_value)
    print("Best Params:", study.best_params)
    mlflow.log_metric("best_trial_val_auc", study.best_value)
    return study.best_params


def main():
    parser = argparse.ArgumentParser(description="Train Heart Disease ANN model.")
    parser.add_argument("--data", default="heart_2020_cleaned.csv", help="Path to CSV dataset")
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials (0 to use preset best params)")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs for final model")
    args = parser.parse_args()

    # MLflow: one run per execution of this script
    mlflow.set_experiment("heart-disease-ann")
    mlflow.start_run(run_name=f"trials{args.trials}_epochs{args.epochs}")
    mlflow.log_params({
        "data_file": args.data,
        "optuna_trials": args.trials,
        "final_epochs": args.epochs,
        "test_size": 0.2,
        "seed": 42,
    })

    tf.keras.utils.set_random_seed(42)
    df = load_and_clean_data(args.data)

    x = df.drop(columns=["HeartDisease"])
    y = df["HeartDisease"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    x_train_t = preprocessor.fit_transform(x_train)
    x_test_t = preprocessor.transform(x_test)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Class weights:", class_weights)

    if args.trials > 0:
        best_params = run_optuna_tuning(x_train_t, y_train, class_weights, n_trials=args.trials)
    else:
        best_params = {
            "learning_rate": 0.004817185762461606,
            "n_layers": 4,
            "optimizer": "RMSprop",
            "activation": "tanh",
            "batch_size": 128,
            "units0": 68, "dropout0": 0.2872618859854688, "reg0": 0.00018852731477688343,
            "units1": 14, "dropout1": 0.24636395911035758, "reg1": 0.0003953009044580745,
            "units2": 95, "dropout2": 0.4919008474425899, "reg2": 2.5451420165953917e-05,
            "units3": 96, "dropout3": 0.03925608395448846, "reg3": 1.5793667002723716e-05,
        }

    # MLflow: record the settings used for the final model
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_param("class_weight_0", class_weights[0])
    mlflow.log_param("class_weight_1", class_weights[1])

    best_model = build_ann_from_params(x_train_t.shape[1], best_params)
    best_model.compile(
        optimizer=build_optimizer(best_params["optimizer"], best_params["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy", AUC(name="auc"), Recall(name="recall"), Precision(name="precision")],
    )
    es = EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True)
    history = best_model.fit(
        x_train_t,
        y_train,
        epochs=args.epochs,
        batch_size=best_params["batch_size"],
        validation_split=0.2,
        class_weight=class_weights,
        callbacks=[es],
        verbose=1,
    )

    # MLflow: training curves (one point per epoch)
    for epoch, (loss, val_loss, val_auc) in enumerate(
        zip(history.history["loss"], history.history["val_loss"], history.history["val_auc"])
    ):
        mlflow.log_metric("train_loss", loss, step=epoch)
        mlflow.log_metric("val_loss", val_loss, step=epoch)
        mlflow.log_metric("val_auc", val_auc, step=epoch)
    mlflow.log_metric("epochs_trained", len(history.history["loss"]))

    y_prob = best_model.predict(x_test_t, verbose=0).ravel()
    y_pred = (y_prob >= 0.50).astype(int)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    print(f"\nTest ROC-AUC: {roc_auc:.4f}")
    print(f"Test PR-AUC : {pr_auc:.4f}")
    print("Confusion Matrix (t=0.50):\n", confusion_matrix(y_test, y_pred))
    print("Classification Report (t=0.50):\n", classification_report(y_test, y_pred))

    # MLflow: test results
    mlflow.log_metric("test_roc_auc", roc_auc)
    mlflow.log_metric("test_pr_auc", pr_auc)

    for t in THRESHOLDS:
        p = (y_prob >= t).astype(int)
        acc = accuracy_score(y_test, p)
        rec = recall_score(y_test, p)
        prec = precision_score(y_test, p, zero_division=0)
        f1 = f1_score(y_test, p)
        print(
            f"t={t:.2f} | Acc={acc:.4f} | Recall={rec:.4f} | "
            f"Prec={prec:.4f} | F1={f1:.4f}"
        )
        tag = f"t{int(round(t * 100))}"
        mlflow.log_metric(f"accuracy_{tag}", acc)
        mlflow.log_metric(f"recall_{tag}", rec)
        mlflow.log_metric(f"precision_{tag}", prec)
        mlflow.log_metric(f"f1_{tag}", f1)

    best_model.save("model.keras")
    best_model.save("heart_disease_ann.keras")
    joblib.dump(preprocessor, "preprocessor.pkl")
    print("\nSaved model.keras, heart_disease_ann.keras, and preprocessor.pkl!")

    # MLflow: keep a copy of the files produced by this run
    mlflow.log_artifact("model.keras")
    mlflow.log_artifact("preprocessor.pkl")
    mlflow.end_run()


if __name__ == "__main__":
    main()
    