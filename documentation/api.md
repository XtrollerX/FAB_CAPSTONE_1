# API Documentation

This lists the functions in `src/`, what goes in and what comes out. `main.py` calls them in the order below.

## Data format

The data is a CSV file with one row per patient and these columns:

- `age`, `bmi`, `blood_pressure`, `fasting_glucose_level`, `cholesterol_level`: numbers
- `physical_activity_frequency`: never, rarely, sometimes, often or always
- `family_history_of_diabetes`: yes or no
- `diabetes_diagnosis`: positive or negative, this is what we predict

## Quick example

```python
from src import preprocessing, feature_engineering, models

df = preprocessing.load_data("Patient.csv")
df = preprocessing.clean_data(df)
df = feature_engineering.add_features(df)
X_train, X_test, y_train, y_test = preprocessing.split_data(df)

print(models.evaluate_models(X_train, y_train))
```

## preprocessing.py

Loads, cleans and splits the data, and builds the preprocessing steps.

### load_data(file_path)

- Input: the path to the CSV file
- Output: a DataFrame with one row per patient

### clean_data(df)

Removes duplicates and tidies the text columns. Impossible values, like an age of 500, are set to missing. The accepted range of each column is in `VALID_RANGES`.

- Input: the raw data, including `diabetes_diagnosis`
- Output: a cleaned copy of the data

### tidy_values(df)

The part of `clean_data` that tidies the text and sets impossible values to missing. It never removes a patient, so it is also used on new patients.

- Input: patient data, with or without `diabetes_diagnosis`
- Output: a tidied copy of the data

### split_data(df)

Splits the data into 80% training and 20% test, with the same 85/15 class balance in both.

- Input: the cleaned data
- Output: `X_train`, `X_test`, `y_train`, `y_test`, where y is 1 for positive and 0 for negative

### build_preprocessor(num_cols=NUM_COLS)

Builds the steps that prepare the data for a model. Missing numbers are filled with the median and then scaled. Missing categories are filled with the most common value and then turned into numbers.

- Input: the numeric columns to use. The 2 categorical columns are always included
- Output: a `ColumnTransformer` that has not learned anything yet

## feature_engineering.py

Creates the new features and tests which ones are worth keeping.

### add_features(df)

Adds `risk_count`, the number of medical risk cutoffs a patient is at or above (0 to 5), and `bmi_x_glucose`, which was only used for testing.

- Input: the cleaned data
- Output: a copy of the data with 2 extra columns

### rank_features(X_train, y_train, feature_names)

Ranks the features by how much a random forest used them.

- Input: the preprocessed training data, the answers, and the column names in the same order
- Output: the features and their scores, highest first

### compare_feature_sets(X_train, y_train)

Tests whether the new features improve the scores, using 5-fold cross validation on 2 models.

- Input: the raw training data and the answers
- Output: prints recall and F1 for each feature set, returns nothing

### validate_features(X_ready, feature_names)

Checks the preprocessed data for missing values, infinite values, columns that never change and overlap with `risk_count`.

- Input: the preprocessed data and the column names
- Output: prints the checks, returns nothing

## models.py

The baseline models, and the functions used to score any model. `BASELINE_MODELS` holds the dummy model and logistic regression.

### build_pipeline(model)

Joins the preprocessing and a model, so the data is always prepared the same way.

- Input: an untrained sklearn model
- Output: a pipeline with `fit`, `predict` and `predict_proba`

### evaluate_models(X_train, y_train, model_set=BASELINE_MODELS)

Scores each model with 5-fold cross validation.

- Input: the raw training data, the answers, and a dictionary of models
- Output: a table with accuracy, precision, recall, F1, ROC-AUC and PR-AUC for each model

### get_confusion_matrix(model, X_train, y_train)

Counts the correct and wrong predictions of a model.

- Input: an untrained model, the raw training data and the answers
- Output: a 2x2 table of actual vs predicted

## advanced_models.py

The models compared with the baseline. `ADVANCED_MODELS` holds one of each.

### build_random_forest(n_estimators=300, class_weight="balanced", random_state=42)

- Input: the number of trees, how to weigh the two classes, and the random seed
- Output: an untrained random forest

### build_knn(n_neighbors=5)

- Input: how many similar patients to look at
- Output: an untrained KNN model

## model_optimization.py

Checks for overfitting, tunes the models and tests the final one. The settings that are tried are in `PARAM_GRIDS`.

### check_overfitting(X_train, y_train, model_set)

Compares the F2 score on patients the model trained on with patients it has not seen.

- Input: the raw training data, the answers and a dictionary of models
- Output: a table with the training F2, validation F2 and the gap between them

### tune_models(X_train, y_train, model_set)

Finds the best settings for each model using grid search, scored with F2.

- Input: the raw training data, the answers and a dictionary of models. Each model needs an entry in `PARAM_GRIDS`
- Output: a dictionary of the models with their best settings

### check_stability(X_train, y_train, model_set)

Scores the models again on 25 new folds, to check the tuned scores were not just lucky.

- Input: the raw training data, the answers and a dictionary of models
- Output: a table with the average F2 and how much it varies

### compare_cutoffs(model, X_train, y_train, cutoffs=(0.3, 0.4, 0.5, 0.6, 0.7))

Shows how many patients are caught, missed or falsely flagged at different cutoffs.

- Input: a model, the raw training data, the answers and the cutoffs to try
- Output: a table with one row per cutoff

### evaluate_final_model(model, X_train, y_train, X_test, y_test)

Trains the chosen model on all the training data and scores it once on the test set.

- Input: the chosen model, and the raw training and test data with their answers
- Output: the scores, and a 2x2 table of actual vs predicted

## predict.py

Saves the final model, and uses it to predict new patients. There is an example in the [deployment guide](deployment_guide.md).

### save_model(model, X_train, y_train, model_path=MODEL_PATH)

Trains the chosen model on all the training data and saves it together with its preprocessing.

- Input: the chosen model, the raw training data, the answers, and where to save it (`diabetes_model.joblib` in the project folder if nothing is given)
- Output: saves the file, returns nothing

### predict_patients(patients, model_path=MODEL_PATH, cutoff=0.5)

Predicts new patients using the saved model.

- Input: a DataFrame with one row per patient and the 7 measurements, where the model was saved, and the probability from which a patient is flagged as positive
- Output: a table with the `probability` and `prediction` of each patient, in the same order
- Error: a `ValueError` listing the missing columns, if any of the 7 are not there
