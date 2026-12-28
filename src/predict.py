"""Saves the final model, and uses it to predict new patients."""
from pathlib import Path
import joblib                                                # saves and loads the trained model
import pandas as pd
from src.feature_engineering import ORIGINAL_NUM, add_features
from src.models import build_pipeline
from src.preprocessing import CAT_COLS, tidy_values

# The model is saved in the project folder, next to main.py
MODEL_PATH = Path(__file__).parent.parent / "diabetes_model.joblib"

# The 7 measurements needed for each new patient
REQUIRED_COLS = ORIGINAL_NUM + CAT_COLS


def save_model(model, X_train, y_train, model_path=MODEL_PATH):
    """
    Trains the chosen model on all the training data and saves it, so it does not have to be trained again.

    Input:  model, the chosen model
            X_train, y_train, the raw training data and answers
            model_path, where to save it
    Output: saves the file, returns nothing
    """
    # The whole pipeline is saved, so new patients are filled, scaled and encoded the same way as the training data
    pipeline = build_pipeline(model)
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)


def predict_patients(patients, model_path=MODEL_PATH, cutoff=0.5):
    """
    Predicts whether new patients have diabetes, using the saved model.

    Input:  patients, a DataFrame with one row per patient and the 7 measurements
            model_path, where the model was saved
            cutoff, the probability from which a patient is flagged as positive
    Output: a table with the probability and prediction of each patient, in the same order
    """
    # Stop early with a clear message if a measurement is missing
    missing = [column for column in REQUIRED_COLS if column not in patients.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Same preparation as the training data, except that duplicates are kept so every patient gets a result
    patients = add_features(tidy_values(patients))

    model = joblib.load(model_path)
    # Column 1 is the probability of being positive
    probabilities = model.predict_proba(patients)[:, 1]
    results = pd.DataFrame({"probability": probabilities.round(3)}, index=patients.index)
    results["prediction"] = ["positive" if p >= cutoff else "negative" for p in probabilities]
    return results
