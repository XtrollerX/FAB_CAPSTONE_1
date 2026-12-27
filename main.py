from src import preprocessing as preprocess, feature_engineering as fe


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
print("Final shapes:", X_train_final.shape, X_test_final.shape)