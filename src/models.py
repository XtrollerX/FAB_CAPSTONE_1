"""The baseline models, and the functions used to score any model."""
from sklearn.dummy import DummyClassifier                    # the "always guess negative" model
from sklearn.linear_model import LogisticRegression          # the real baseline
from sklearn.pipeline import Pipeline                        # joins preprocessing + model
from src.preprocessing import build_preprocessor             # your preprocessing recipe
from src.feature_engineering import SELECTED_NUM_COLS        # your final numeric features
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import confusion_matrix


# The 2 models to compare
BASELINE_MODELS = {
    # Always predicts the most common class (negative), the minimum score to beat
    "dummy": DummyClassifier(strategy="most_frequent"),
    # The real baseline. "balanced" makes it pay more attention to the 15% positive class
    "logistic regression": LogisticRegression(class_weight="balanced", max_iter=1000),
}

# Recall and F1 are the main metrics, the rest are for context
# average_precision is PR-AUC: like ROC-AUC but focused on the diabetic patients, which suits imbalanced data
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

# 5 folds, keeping the 85/15 balance. Every model is tested on the same folds, so the comparison is fair
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def build_pipeline(model):
    """
    Joins the preprocessing and a model into one pipeline.

    Input:  model, an untrained sklearn model
    Output: a pipeline that preprocesses the data, then trains or predicts
    """
    return Pipeline([("prep", build_preprocessor(SELECTED_NUM_COLS)), ("model", model)])


# Logistic regression is the baseline because it is simple, fast and easy to explain, and in medical studies
def evaluate_models(X_train, y_train, model_set=BASELINE_MODELS):
    """
    Scores each baseline model with 5-fold cross-validation.

    Input:  X_train, the raw training data (the pipeline preprocesses it)
            y_train, the answers (0 or 1), model_set, the models to score (the baselines if nothing is given)
    Output: a table with one row per model and one column per metric
        

    """
    results = {}
    for name, model in model_set.items():
        # Train on 4 parts, test on the 5th, repeat 5 times
        scores = cross_validate(build_pipeline(model), X_train, y_train, cv=CV, scoring=METRICS)
        # Average the 5 scores for each metric
        results[name] = {metric: scores[f"test_{metric}"].mean() for metric in METRICS}
    # Turn the results into a table, .T flips it so each model is a row
    return pd.DataFrame(results).T.round(3)


def get_confusion_matrix(model, X_train, y_train):
    """
    Counts the correct and wrong predictions of a model.

    Input:  model, an untrained sklearn model
            X_train, the raw training data
            y_train, the answers (0 or 1)
    Output: a 2x2 table of actual vs predicted
    """
    # Each patient is predicted by a model that did not train on them
    predictions = cross_val_predict(build_pipeline(model), X_train, y_train, cv=CV)
    matrix = confusion_matrix(y_train, predictions)
    # Add labels so the table is readable
    return pd.DataFrame(matrix,
                        index=["actual negative", "actual positive"],
                        columns=["predicted negative", "predicted positive"])