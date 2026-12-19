# End-to-End Heart Disease Prediction (ANN & MLOps)

An end-to-end Deep Learning & MLOps project predicting heart disease risk from CDC BRFSS survey data (`heart_2020_cleaned.csv`), featuring Exploratory Data Analysis, Scikit-Learn `ColumnTransformer` preprocessing, Optuna hyperparameter tuning, **DVC** data/pipeline tracking, **MLflow** experiment logging, **Docker** & **GitHub Actions CI/CD**, data drift monitoring, and a 3-tab **Streamlit** platform.

## Project Structure

```text
Heart Disease Prediction/
├── Heart_Disease_Prediction.ipynb           # End-to-end EDA, preprocessing, Optuna & evaluation notebook
├── train_model.py                           # Reproducible training script with MLflow tracking
├── make_artifacts.py                        # Generates artifacts.json (baseline comparison, ROC, drift reference)
├── app.py                                   # 3-tab Streamlit dashboard (Inference, Lineage, Drift Monitoring)
├── monitoring.py                            # Live prediction CSV logger & KS / Chi-square drift report
├── simulate_traffic.py                      # Traffic simulator for testing normal vs drifted distributions
├── dvc.yaml / dvc.lock                      # DVC reproducible training pipeline
├── heart_2020_cleaned.csv.dvc               # DVC-tracked dataset pointer
├── model.keras / heart_disease_ann.keras    # Saved Optuna-tuned Keras ANN model
├── preprocessor.pkl                         # Saved Scikit-Learn 1.6.1 ColumnTransformer pipeline
├── artifacts.json                           # Precomputed evaluation metrics, ROC, and reference distributions
├── tests/test_model.py                      # Automated tests for model inference, schema & logging
├── Dockerfile                               # Container image for serving the Streamlit app
├── .github/workflows/ci.yml                 # CI/CD pipeline (syntax check, pytest, Docker build & smoke test)
├── Heart_Disease_Project_Documentation.docx # Project documentation report
└── requirements.txt                         # Python dependencies (pinned scikit-learn==1.6.1)
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Reproduce training & artifacts (optional — pre-trained `model.keras`, `preprocessor.pkl`, and `artifacts.json` are included):**
   ```bash
   dvc repro
   python make_artifacts.py
   ```
3. **Run tests:**
   ```bash
   pytest -q
   ```
4. **Launch the Streamlit platform:**
   ```bash
   streamlit run app.py
   ```
5. **Simulate traffic / inspect drift (optional):**
   ```bash
   python simulate_traffic.py normal
   python monitoring.py
   ```
