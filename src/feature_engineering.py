"""Creates the new features and tests which ones are worth keeping."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression                         # second model to test with
from sklearn.model_selection import StratifiedKFold, cross_validate         # tools for cross-validation
from sklearn.pipeline import Pipeline                                       # chain preprocessing + model
from src.preprocessing import build_preprocessor                            # reuse my Sprint 3 preprocessor
import numpy as np # validating the transformed data


# Medical "at risk" cutoffs (ADA for glucose, WHO for BMI), basically values that would classify a patient as at risk of diabetes
RISK_CUTOFFS = {
    "fasting_glucose_level": 100,
    "bmi": 25,
    "blood_pressure": 130,
    "cholesterol_level": 200,
    "age": 45,
}
ORIGINAL_NUM = ["age", "bmi", "blood_pressure", "fasting_glucose_level", "cholesterol_level"]

# Created 4 feature sets, these only include the numerical features adn the 2 new features, cat features get added later on
FEATURE_SETS = {
    "numerical features": ORIGINAL_NUM,                                        # no new features
    "+ risk_count": ORIGINAL_NUM + ["risk_count"],                     # add only risk_count
    "+ bmi_x_glucose": ORIGINAL_NUM + ["bmi_x_glucose"],               # add only bmi_x_glucose
    "7 features": ORIGINAL_NUM + ["risk_count", "bmi_x_glucose"],           # add both
}


# Add the new features into our dataset, the new features are risk_count and bmi x glucose
# We came up with these features based on the EDA , we then added them to the dataset before the split so that they are included in both the training and test data.
# For risk_count, Doctors use standard cutoffs to flag a patient as "at risk".
# For bmi x glucose, the EDA feedback suggested testing an interaction between bmi and glucose (our two strongest features), so we created it as an experiment.
def add_features(df):
    """
    Adds the two new features, risk_count and bmi_x_glucose.

    Input:  df, the cleaned patient data
    Output: a copy of df with 2 extra columns
"""
    df = df.copy()


    # Count of medical risk factors (0-5). Note: in this dataset a higher count
    # is linked to LOWER diabetes rates, matching the reversed patterns in EDA.
    df["risk_count"] = 0
    for column, cutoff in RISK_CUTOFFS.items():
        df["risk_count"] += (df[column] >= cutoff).astype(int)

    # Interaction between BMI and glucose (suggested in EDA feedback), it is only used for testing and not the final features
    df["bmi_x_glucose"] = df["bmi"] * df["fasting_glucose_level"]
    return df





# Rank features by how much a random forest relies on them (training data only). 
# Since we are using Randomforest, the rank features basically mean how much of the feature did the model use
# Which could be bias since binary categories will have a low score
# This was my first attempt to find out which feature is important. (only using training data to avoid data leakage)
def rank_features(X_train, y_train, feature_names):
    """
    Ranks features by how much a random forest used them.

    Input:  X_train, the preprocessed training data (numbers only)
            y_train, the answers (0 or 1)
            feature_names, the column names in the same order as X_train
    Output: the features and their scores, highest first
    """
    model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    importance = pd.Series(model.feature_importances_, index=feature_names)
    return importance.sort_values(ascending=False)





# Compare feature sets with 5-fold cross-validation on the training data only
# This is my second attempt to find out if adding a feature actually improves the scores.
# We use 5 fold cross validation to evaluate the performance of different features using 2 different models.
# We use metrics such as recall and f1 score to evaluate the performance of the added features.
# We use 2 different models because they learn differently, and the final model is not chosen yet, so we check that a feature helps more than one model
def compare_feature_sets(X_train, y_train):
    """
    Tests each feature set with 5-fold cross-validation on 2 models.

    Input:  X_train, the raw training data (not preprocessed yet)
            y_train, the answers (0 or 1)
    Output: prints recall and F1 for each feature set, returns nothing
    """
    # Split training data into 5 parts, keeping the 85/15 balance in each part
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Two different models, so we see if a feature helps both or just one
    models = {
        "logistic regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "random forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
    }

    # Go through each model
    for model_name, model in models.items():
        # Go through each feature set
        for set_name, num_cols in FEATURE_SETS.items():
            # Preprocess with only these columns, then train the model
            pipeline = Pipeline([("prep", build_preprocessor(num_cols)), ("model", model)])
            # Train on 4 parts, test on the 5th, repeat 5 times
            scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=["recall", "f1"])
            # Print the average of the 5 rounds
            print(f"{model_name} | {set_name}: recall {scores['test_recall'].mean():.3f}, "
                  f"f1 {scores['test_f1'].mean():.3f}")



# Check the preprocessed data is clean before it goes into a model
def validate_features(X_ready, feature_names):
    """
    Checks the quality of the preprocessed data.

    Input:  X_ready, the preprocessed data (numbers only)
            feature_names, the column names in the same order as X_ready
    Output: prints the checks, returns nothing
    """
    data = pd.DataFrame(X_ready, columns=feature_names)     # put the column names back
    print("Shape:", data.shape)                             # rows, columns
    print("Missing values:", data.isna().sum().sum())       # should be 0
    print("Infinite values:", np.isinf(data).sum().sum())   # should be 0
    print("Lowest variance:", data.var().min().round(3))    # 0 means a column never changes
    print("Correlation with risk_count:")                   # close to 1 means it repeats another feature
    print(data.corr()["risk_count"].drop("risk_count").round(2))


# Final choice based on compare_feature_sets: keep risk_count, drop bmi_x_glucose
SELECTED_NUM_COLS = FEATURE_SETS["+ risk_count"]
