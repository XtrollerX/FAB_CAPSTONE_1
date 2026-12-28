# Deployment Guide

This explains how to set up the project and run it on a new computer.

Warning: this model should not be used on real patients, because the patterns in the dataset are reversed. See the limitations in [model_explanation.md](model_explanation.md).

## What you need

- Python 3.12, which is the version we used
- Git
- `Patient.csv`. The dataset is not in the repository, so you need to get it separately

## 1. Download the project

```
git clone https://github.com/XtrollerX/FAB_CAPSTONE_1.git
```

## 2. Add the dataset

Put `Patient.csv` next to the project folder, not inside it:

```
your_folder/
├── Patient.csv
└── FAB_CAPSTONE_1/
    ├── main.py
    ├── requirements.txt
    └── src/
```

## 3. Install the packages

We recommend using a new environment, so the versions do not clash with other projects:

```
conda create -n diabetes python=3.12
conda activate diabetes
pip install -r FAB_CAPSTONE_1/requirements.txt
```

## 4. Run the project

Run this from `your_folder`, since the code looks for `Patient.csv` in the folder you run it from:

```
python FAB_CAPSTONE_1/main.py
```

It takes about a minute. The last thing it prints is the final model's scores on the test set, which should show a recall of 0.867.

## 5. Check the results

The scores are saved in the project folder:

- `model_comparison.csv`: the models before tuning
- `overfitting_check.csv`: training vs validation scores, before and after tuning
- `tuned_model_comparison.csv`: the models after tuning
- `cutoff_comparison.csv`: patients caught, missed and falsely flagged at different cutoffs
- `final_test_results.csv`: the final model on the test set

The trained model is also saved there as `diabetes_model.joblib`.

## 6. Predict new patients

This uses the saved model, so it does not need `Patient.csv` or any training. Go into the project folder and start Python:

```
cd FAB_CAPSTONE_1
python
```

Then run:

```python
import pandas as pd
from src.predict import predict_patients

patients = pd.DataFrame({
    "age": [50],
    "bmi": [27],
    "blood_pressure": [125],
    "fasting_glucose_level": [75],
    "cholesterol_level": [200],
    "physical_activity_frequency": ["sometimes"],
    "family_history_of_diabetes": ["yes"],
})
print(predict_patients(patients))
```

This prints:

```
   probability prediction
0        0.995   positive
```

For many patients, put them in a CSV file with the same 7 columns and use `pd.read_csv("new_patients.csv")` instead.

- All 7 columns are needed. If one is missing, the error message says which.
- An empty or impossible value is filled with a typical value from the training data, and there is no warning. Check the values first, especially glucose, since it affects the prediction the most.
- To flag more patients, lower the cutoff, for example `predict_patients(patients, cutoff=0.3)`.

## Common problems

- `FileNotFoundError: Patient.csv`: you are running it from the wrong folder, or the file is missing. Check step 2 and step 4.
- `ModuleNotFoundError`: the packages are not installed, or the environment is not active. Check step 3.
- `FileNotFoundError: diabetes_model.joblib`: the model has not been saved yet. Run step 4 first.
- `InconsistentVersionWarning`: the model was saved with a different scikit-learn version. Install the versions in `requirements.txt`, or run step 4 again.
- `UndefinedMetricWarning`: this is normal. The dummy model never predicts positive, so its precision cannot be calculated and is set to 0.
