from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# 2 models that work differently from the baseline (logistic regression adds up weighted features)
ADVANCED_MODELS = {
    # 300 decision trees that vote. "balanced" makes it pay more attention to the 15% positive class
    "random forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
    # Looks at the 5 most similar patients and predicts the majority. It has no class_weight option
    "knn": KNeighborsClassifier(n_neighbors=5),
}