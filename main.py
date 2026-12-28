from src import preprocessing as preprocess, feature_engineering as fe, models,advanced_models, model_optimization, predict
from pathlib import Path
import pandas as pd

# Running this file creates 5 result files, so the scores can be checked without running the code:
# model_comparison.csv: scores of the dummy, baseline and advanced models before tuning
# overfitting_check.csv: training vs validation f2 of each model, before and after tuning
# cutoff_comparison.csv: patients caught, missed and falsely flagged when the cutoff for "positive" changes
# tuned_model_comparison.csv: scores of the tuned models, and how stable they are on new folds
# final_test_results.csv: scores of the final model (logistic regression) on the test set
# It also saves the final model as diabetes_model.joblib, so new patients can be predicted without training again


df = preprocess.load_data('Patient.csv')

# print(df.head())



#Although the dataset is clean with no duplicates based on the EDA, this is a showcase of how it would look like.
df = preprocess.clean_data(df)
# print(df.shape)
# print(df.isna().sum())

# Add new features (fixed medical cutoffs, so safe to do before the split)
df = fe.add_features(df)


# I call the split function, we then assign it to 4 inputs, x_train, y_train representing the training data and x_test, y_test representing the test data
X_train, X_test, y_train, y_test = preprocess.split_data(df)
# print(X_train.shape, X_test.shape)
# print(y_train.mean(), y_test.mean())

# We first initialize the preprocessor, then we fit the preprocessor on the training data and transform both the training and test data. This is to ensure that the test data is transformed using the same parameters as the training data. preventing data leakage.
preprocessor = preprocess.build_preprocessor()
X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)
# print(X_train_ready.shape, X_test_ready.shape)

# My first attempt to find out which feature is important.
feature_names = [name.split("__")[1] for name in preprocessor.get_feature_names_out()]
print("Feature rankings:")
print(fe.rank_features(X_train_ready, y_train, feature_names))

# Results: risk_count clearly improved random forest (recall 0.775 -> 0.817, f1 0.707 -> 0.745) and is based on medical cutoffs, so it is kept.
# bmi_x_glucose gave mixed results (tiny gain on logistic regression, small loss on random forest) and has no clear medical meaning, so it is dropped.
# Final features: the 7 originals + risk_count.
fe.compare_feature_sets(X_train, y_train)

# Validating both transformed datasets, for testing and training data
fe.validate_features(X_train_ready, feature_names) 
fe.validate_features(X_test_ready, feature_names)

# The selected features
preprocessor = preprocess.build_preprocessor(fe.SELECTED_NUM_COLS)   
# Apply the selected features to the training and test data, ready for modelling
X_train_final = preprocessor.fit_transform(X_train)
X_test_final = preprocessor.transform(X_test)
# print("Final shapes:", X_train_final.shape, X_test_final.shape)



# Baseline models: dummy (minimum score) vs logistic regression (the score to beat)
print(models.evaluate_models(X_train, y_train))

# Count the missed patients and false alarms of the baseline
print(models.get_confusion_matrix(models.BASELINE_MODELS["logistic regression"], X_train, y_train))


# Baseline results (5-fold cross-validation on the training data):
# Dummy: does not look at the features, it predicts negative for everyone. It gets 85% accuracy only because 85% of patients
# are negative, but its recall is 0, so it misses all 120 diabetic patients.
# Logistic regression: learns from the 8 features. Its accuracy is only slightly higher (87.9%), but its recall is 0.917,
# so it misses only 10 of the 120 diabetic patients. The cost is 87 false alarms, while the dummy has none.
# This shows accuracy is misleading for our data, and that the features do help to find diabetic patients.
# The next models have to beat logistic regression: recall 0.917 and f1 0.703, mainly by improving precision (0.584).


# Compare the baselines with the 2 advanced models, using the same folds and metrics
all_models = {**models.BASELINE_MODELS, **advanced_models.ADVANCED_MODELS}
results = models.evaluate_models(X_train, y_train, all_models)
print(results)
# Save next to main.py, so others can see the scores without running the code
results.to_csv(Path(__file__).parent / "model_comparison.csv", index_label="model", float_format="%.3f")

# Count the missed patients and false alarms of each advanced model
for name, model in advanced_models.ADVANCED_MODELS.items():
    print(name)
    print(models.get_confusion_matrix(model, X_train, y_train))


# Model comparison (5-fold cross-validation on the training data):
# Logistic regression: recall 0.917, f1 0.703. It adds up weighted features. It misses only 10 of the 120 diabetic patients,but gives the most false alarms (87).
# Random forest: recall 0.817, f1 0.745. It lets 300 decision trees vote. It has the best f1 and only 45 false alarms, but it misses 22 patients.
# KNN: recall 0.600, f1 0.644. It copies the 5 most similar patients. It has the fewest false alarms (30), but misses 48 patients.
# KNN has no class_weight, and most neighbours are negative, so it leans towards predicting negative.
# Conclusion: logistic regression is still the best choice, because missing a patient is worse than a false alarm.
# Random forest is second, it is the better choice if reducing false alarms matters more.
# Note: these models use mostly default settings, tuning them could change the results.



# The models to tune. The dummy is left out because it has nothing to tune
models_to_tune = {"logistic regression": models.BASELINE_MODELS["logistic regression"], **advanced_models.ADVANCED_MODELS}

# Check for overfitting before tuning
before = model_optimization.check_overfitting(X_train, y_train, models_to_tune)
print(before)


# Tune each model on the training data only
tuned_models = model_optimization.tune_models(X_train, y_train, models_to_tune)


# Check for overfitting again after tuning
after = model_optimization.check_overfitting(X_train, y_train, tuned_models)
print(after)
# Save before and after side by side
before.join(after, lsuffix="_before", rsuffix="_after").to_csv(
    Path(__file__).parent / "overfitting_check.csv", index_label="model", float_format="%.3f")


# Compare the tuned models on all metrics
tuned_results = models.evaluate_models(X_train, y_train, tuned_models)
print(tuned_results)

# Count the missed patients and false alarms of each tuned model
for name, model in tuned_models.items():
    print(f"\n{name} (tuned) confusion matrix:")
    print(models.get_confusion_matrix(model, X_train, y_train))

# Check that the tuned scores hold up on new folds
stability = model_optimization.check_stability(X_train, y_train, tuned_models)
print(stability)
# Save the tuned scores and the stability check in one table
tuned_results.join(stability).to_csv(
    Path(__file__).parent / "tuned_model_comparison.csv", index_label="model", float_format="%.3f")






# Compare different cutoffs for logistic regression (training data only)
cutoffs = model_optimization.compare_cutoffs(tuned_models["logistic regression"], X_train, y_train)
print(cutoffs)
cutoffs.to_csv(Path(__file__).parent / "cutoff_comparison.csv", index_label="cutoff")
# Lowering the cutoff from 0.5 to 0.3 catches 6 more patients (misses 4 instead of 10), but gives 32 more false alarms (119 instead of 87).
# We keep 0.5 as the default, but a hospital that can afford more follow up tests could use a lower one.


# Tuning results (training data only):
# Logistic regression: C=1 was already the best setting, so nothing changed. The gap is only 0.017, so it is not overfitting.
# Random forest: it was overfitting (gap 0.211). Limiting max_depth to 10 and min_samples_leaf to 5 halved the gap to 0.109
# and raised f2 from 0.784 to 0.805. It now misses 14 patients instead of 22.
# KNN: f2 went from 0.615 to 0.641, still far below the others, so it is the weakest model.
# Its training score of 1.0 is because with distance weights, each patient counts itself as the closest match.
# Final choice: logistic regression. On new folds it is tied with the tuned random forest (f2 0.808 vs 0.803),
# so we pick the simpler one. It also misses fewer patients (10 vs 14), has the smallest overfitting gap (0.017)
# and the best PR-AUC (0.867 vs 0.836).
final_scores, final_matrix = model_optimization.evaluate_final_model(
    tuned_models["logistic regression"], X_train, y_train, X_test, y_test)
print("\nFinal model on the test set:")
print(final_scores)
print(final_matrix)
# Save the final test scores
final_scores.to_csv(Path(__file__).parent / "final_test_results.csv", index_label="metric", float_format="%.3f")


# Test results: recall 0.867, f1 0.703, f2 0.793. It caught 26 of the 30 diabetic patients, with 18 false alarms.
# This is close to the cross-validation scores (f2 0.813), so the model also works on patients it has not seen.
# Recall is a bit lower than 0.917, but with only 30 diabetic patients, one missed patient changes it by about 3%.


# Save the final model, so it can be used without training it again
predict.save_model(tuned_models["logistic regression"], X_train, y_train)

# Example: predict 2 made up patients. They are the same except for their glucose level
new_patients = pd.DataFrame({
    "age": [50, 50],
    "bmi": [27, 27],
    "blood_pressure": [125, 125],
    "fasting_glucose_level": [75, 130],
    "cholesterol_level": [200, 200],
    "physical_activity_frequency": ["sometimes", "sometimes"],
    "family_history_of_diabetes": ["yes", "yes"],
})
print("\nExample predictions:")
print(predict.predict_patients(new_patients))
