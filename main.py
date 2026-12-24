from src import preprocessing as preprocess

df = preprocess.load_data('Patient.csv')

print(df.head())



#Although the dataset is clean with no duplicates based on the EDA, this is a showcase of how it would look like.
df = preprocess.clean_data(df)
print(df.shape)
print(df.isna().sum())


# I call the split function, we then assign it to 4 inputs, x_train, y_train representing the training data and x_test, y_test representing the test data
X_train, X_test, y_train, y_test = preprocess.split_data(df)
print(X_train.shape, X_test.shape)
print(y_train.mean(), y_test.mean())

# We first initialize the preprocessor, then we fit the preprocessor on the training data and transform both the training and test data. This is to ensure that the test data is transformed using the same parameters as the training data. preventing data leakage.
preprocessor = preprocess.build_preprocessor()
X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)
print(X_train_ready.shape, X_test_ready.shape)

