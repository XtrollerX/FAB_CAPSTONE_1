from src import preprocessing as preprocess, feature_engineering as fe, models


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
# print("Feature rankings:")
# print(fe.rank_features(X_train_ready, y_train, feature_names))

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