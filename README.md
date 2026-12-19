# End-to-End Heart Disease Prediction (ANN)

An end-to-end Deep Learning project predicting heart disease risk from clinical and lifestyle survey indicators (`heart_2020_cleaned.csv`), featuring Exploratory Data Analysis, Scikit-Learn `ColumnTransformer` preprocessing, class-imbalance handling, Optuna hyperparameter optimization, and an interactive **Streamlit** web application.

## Project Structure

```text
Heart Disease Prediction/
├── Heart_Disease_Prediction.ipynb          # End-to-end training, tuning & evaluation notebook
├── train_model.py                          # Standalone local training script (generates artifacts)
├── app.py                                  # Interactive Streamlit web app for live predictions
├── model.keras                             # Saved Optuna-tuned Keras ANN model
├── preprocessor.pkl                        # Saved Scikit-Learn ColumnTransformer pipeline
├── Heart_Disease_Project_Documentation.docx # Full academic/technical project report
├── heart_2020_cleaned.csv                  # CDC BRFSS Heart Disease dataset (place here)
└── requirements.txt                        # Python dependencies
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Place dataset:** Copy `heart_2020_cleaned.csv` into this folder.
3. **Train and save artifacts** (or run all cells in `Heart_Disease_Prediction.ipynb`):
   ```bash
   python train_model.py
   ```
4. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
