"""
Advanced models to compare with the baseline (logistic regression).

Data they expect: the 8 selected features, already filled, scaled and encoded. models.build_pipeline does this.
What they output: predict() gives 0 (negative) or 1 (positive), predict_proba() gives the probability of each.
To change a setting: build_knn(n_neighbors=11)
To add a model: write another build function and add it to ADVANCED_MODELS.
"""


from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def build_random_forest(n_estimators=300, class_weight="balanced", random_state=42):
    """
    Many decision trees that vote. Unlike logistic regression, it can learn patterns that are not straight lines.

    Input:  n_estimators, number of trees. 300 instead of the default 100 for steadier results
            class_weight, "balanced" pays more attention to the 15% positive class
            random_state, keeps the results the same every run
    Output: an untrained model, pass it to build_pipeline before training
    """
    return RandomForestClassifier(n_estimators=n_estimators, class_weight=class_weight, random_state=random_state)


def build_knn(n_neighbors=5):
    """
    Predicts by copying the majority of the most similar patients. It needs scaled data, which build_pipeline does.

    Input:  n_neighbors, how many patients to look at. 5 is the default, and an odd number avoids ties
    Output: an untrained model, pass it to build_pipeline before training
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors)


# The 2 models to compare with the baseline
ADVANCED_MODELS = {
    "random forest": build_random_forest(),
    "knn": build_knn(),
}