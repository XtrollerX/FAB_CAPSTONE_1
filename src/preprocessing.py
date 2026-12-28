"""Loads, cleans and splits the data, and builds the preprocessing steps."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# Helper function to load the data from a CSV file into a pandas DataFrame. This function takes the file path as input and returns the DataFrame.
def load_data(file_path):
    """
    Loads the patient data.

    Input:  file_path, the path to the CSV file
    Output: a DataFrame with one row per patient
    """
    df = pd.read_csv(file_path) 
    return df


# Values outside these limits are treated as data errors, this was selected because any values outside these ranges are considered to be unrealistic.
VALID_RANGES = {
    "age": (0, 120),
    "bmi": (10, 100),
    "blood_pressure": (40, 300),
    "fasting_glucose_level": (20, 1000),
    "cholesterol_level": (50, 1000),
}

# Clean the data by removing duplicate rows and filtering out values outside the valid ranges. Although the dataset is clean with no duplicates based on the EDA, this is a showcase of how it would look like.
def clean_data(df):
    """
    Removes duplicates, tidies the text and blanks out impossible values.

    Input:  df, the raw patient data
    Output: a cleaned copy of df, with impossible values set to missing (NaN)
    """
    df = df.drop_duplicates()
    # The diagnosis is tidied here and not in tidy_values, because new patients do not have one
    df["diabetes_diagnosis"] = df["diabetes_diagnosis"].str.strip().str.lower()
    return tidy_values(df)


# Used on the training data (through clean_data) and on new patients (in predict.py), so both are tidied the same way
def tidy_values(df):
    """
    Tidies the text and blanks out impossible values. It never removes a patient.

    Input:  df, patient data, with or without diabetes_diagnosis
    Output: a copy of df, with impossible values set to missing (NaN)
    """
    df = df.copy()

    # Tidy text columns: remove extra spaces and make lowercase, this preserves useful data not in the correct format.
    # astype("str") is for when the whole column is empty, since pandas would not treat it as text
    for column in CAT_COLS:
        df[column] = df[column].astype("str").str.strip().str.lower()

    # In each numerical column, we try to keep the values of each row to be within the valid range as stated in VALID_RANGES
    for column, (low, high) in VALID_RANGES.items():
        df[column] = df[column].where(df[column].between(low, high))

    # In each categorical column, we try to keep the values of each row to be within the allowed values as stated in CAT_ORDER, if it does not match any of the allowed values, we will set it to NaN. This is to ensure that the data is clean and consistent.
    for column, allowed in zip(CAT_COLS, CAT_ORDER):
        df[column] = df[column].where(df[column].isin(allowed))
    return df



# Split into 80% training and 20% test, keeping the 85/15 class balance in both using stratification on the target, we then change the target variable to binary values for model training.
def split_data(df):
    """
    Splits the data into 80% training and 20% test, keeping the 85/15 class balance in both.

    Input:  df, the cleaned data including diabetes_diagnosis
    Output: X_train, X_test, y_train, y_test (y is 1 for positive, 0 for negative)
    """
    X = df.drop(columns=["diabetes_diagnosis"])
    y = df["diabetes_diagnosis"].map({"positive": 1, "negative": 0})
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# We provide 3 lists of numerical, categorical and cat order. For the categorical  features, we will use ordinal encoding based on the order provided in the CAT_ORDER list. For the numerical features, 
# we will fill missing values with the median and scale them using standard scaling. For the categorical features, we will fill missing values with the most frequent value and encode them using ordinal encoding.
NUM_COLS = ["age", "bmi", "blood_pressure", "fasting_glucose_level", "cholesterol_level", "risk_count"]
CAT_COLS = ["physical_activity_frequency", "family_history_of_diabetes"]
CAT_ORDER = [["never", "rarely", "sometimes", "often", "always"], ["no", "yes"]]


# Fill missing values, scale the numeric features and encode the categorical ones
def build_preprocessor(num_cols=NUM_COLS):
    """
    Builds the steps that fill, scale and encode the data. Nothing is learned until fit is called.

    Input:  num_cols, the numeric columns to use (NUM_COLS if nothing is given)
    Output: an unfitted ColumnTransformer
    """
    # For numerical features, we fill missing numerical values with the median, we then scale with standardization
    numeric_steps = Pipeline([
        # Median is not affected by outliers (EDA found 5-12 per feature)
        ("fill", SimpleImputer(strategy="median")),
        # Features have very different ranges (e.g. age 23-95, cholesterol 92-331), and are roughly normal (skew < 0.5)
        ("scale", StandardScaler()),
    ])

    # For categorical features, we fill missing categorical values with the most frequent value, we then encode with ordinal encoding based on the order provided in the CAT_ORDER list.
    categorical_steps = Pipeline([
        # Categories cannot be averaged, so use the most common valid value
        ("fill", SimpleImputer(strategy="most_frequent")),
        # We use ordinal encoding because the categories have a natural order (e.g. never < rarely < sometimes < often < always)
        ("encode", OrdinalEncoder(categories=CAT_ORDER)),
    ])

    # We use ColumnTransformer to apply the numeric and categorical pipelines to the respective columns in the dataset.
    return ColumnTransformer([
         ("numeric", numeric_steps, num_cols),
        ("categorical", categorical_steps, CAT_COLS),
    ])