"""
Checks the models for overfitting, tunes their settings, and tests the final model once on the test set.
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict, cross_validate, GridSearchCV, RepeatedStratifiedKFold
from src.models import CV, build_pipeline

# F2 balances recall and precision, but counts recall as more important, since missing a patient is worse than a false alarm
F2 = make_scorer(fbeta_score, beta=2)


# 5 folds repeated 5 times with new splits, to check the tuned scores were not just lucky
REPEATED_CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)


# Settings to try for each model. "model__C" means the setting C of the "model" step in the pipeline
PARAM_GRIDS = {
    # C: smaller keeps the model simpler, larger lets it follow the training data more closely
    "logistic regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    # Limit how deep the trees grow and how few patients a final group can have, to reduce overfitting
    "random forest": {"model__max_depth": [3, 5, 10, None], "model__min_samples_leaf": [1, 5, 10]},
    # How many similar patients to look at, and whether the closer ones count more.
    # "distance" always gives a perfect training score, because each patient is its own closest match, so the gap looks worse
    # than it is. We keep it because we choose settings by validation f2, and it scored slightly higher there
    "knn": {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21], "model__weights": ["uniform", "distance"]},
}


def check_overfitting(X_train, y_train, model_set):
    """
    Compares the score on patients the model trained on with the score on patients it has not seen.

    Input:  X_train, the raw training data
            y_train, the answers (0 or 1)
            model_set, the models to check
    Output: a table with the training F2, validation F2 and the gap between them
    """
    results = {}
    for name, model in model_set.items():
        # return_train_score also scores the 4 parts the model trained on
        scores = cross_validate(build_pipeline(model), X_train, y_train, cv=CV, scoring=F2, return_train_score=True)
        train = scores["train_score"].mean()
        validation = scores["test_score"].mean()
        # Big gap = overfitting, both scores low = underfitting
        results[name] = {"train_f2": train, "validation_f2": validation, "gap": train - validation}
    return pd.DataFrame(results).T.round(3)


def tune_models(X_train, y_train, model_set):
    """
    Finds the best settings for each model with grid search and 5-fold cross-validation.

    Input:  X_train, the raw training data
            y_train, the answers (0 or 1)
            model_set, the models to tune, each one needs an entry in PARAM_GRIDS
    Output: a dictionary of the models with their best settings
    """
    tuned = {}
    for name, model in model_set.items():
        # Try every combination and keep the one with the best average F2
        search = GridSearchCV(build_pipeline(model), PARAM_GRIDS[name], cv=CV, scoring=F2)
        search.fit(X_train, y_train)
        print(f"{name}: best settings {search.best_params_}, f2 {search.best_score_:.3f}")
        # Take the tuned model out of the pipeline, so it can be reused like the other models
        tuned[name] = search.best_estimator_.named_steps["model"]
    return tuned



def check_stability(X_train, y_train, model_set):
    """
    Scores the models on 25 new folds, to check the tuned scores were not just lucky.

    Input:  X_train, the raw training data
            y_train, the answers (0 or 1)
            model_set, the models to check
    Output: a table with the average F2 and how much it varies between folds
    """
    results = {}
    for name, model in model_set.items():
        scores = cross_validate(build_pipeline(model), X_train, y_train, cv=REPEATED_CV, scoring=F2)["test_score"]
        # A small std means the model scores about the same on every fold
        results[name] = {"mean_f2": scores.mean(), "std_f2": scores.std()}
    return pd.DataFrame(results).T.round(3)



def evaluate_final_model(model, X_train, y_train, X_test, y_test):
    """
    Trains the chosen model on all the training data, then scores it once on the test set.

    Input:  model, the chosen model
            X_train, y_train, the raw training data and answers
            X_test, y_test, the raw test data and answers, not used until now
    Output: the scores, and a 2x2 table of actual vs predicted
    """
    final_model = build_pipeline(model)
    final_model.fit(X_train, y_train)
    predictions = final_model.predict(X_test)
    # Probability of being positive, needed for ROC-AUC
    probabilities = final_model.predict_proba(X_test)[:, 1]
    scores = pd.Series({
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "f2": fbeta_score(y_test, predictions, beta=2),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }, name="score")
    matrix = pd.DataFrame(confusion_matrix(y_test, predictions),
                          index=["actual negative", "actual positive"],
                          columns=["predicted negative", "predicted positive"])
    return scores.round(3), matrix


def compare_cutoffs(model, X_train, y_train, cutoffs=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """
    Shows how many patients are caught, missed or falsely flagged when the cutoff for "positive" changes.

    Input:  model, the model to check
            X_train, y_train, the raw training data and answers
            cutoffs, the probabilities from which a patient is flagged. 0.5 is the default for predict()
    Output: a table with one row per cutoff
    """
    # Probability of being positive, from a model that did not train on that patient
    probabilities = cross_val_predict(build_pipeline(model), X_train, y_train, cv=CV, method="predict_proba")[:, 1]
    results = {}
    for cutoff in cutoffs:
        tn, fp, fn, tp = confusion_matrix(y_train, probabilities >= cutoff).ravel()
        results[cutoff] = {"caught": tp, "missed": fn, "false_alarms": fp}
    return pd.DataFrame(results).T
