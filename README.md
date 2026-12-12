# Literature Review: Binary Classification for Diabetes Prediction

## 1. Introduction

Diabetes affected about 537 million adults in 2021, and almost half did not know they had it (IDF, 2021). Untreated, it can lead to heart disease, kidney failure, blindness and amputations (WHO, 2024). Singapore declared a "War on Diabetes" in 2016 (MOH, 2016). Catching it early matters.

Doctors diagnose diabetes with blood tests (American Diabetes Association, 2024) and use simple risk questionnaires to decide who to test (Lindström & Tuomilehto, 2003). Machine learning can help by combining routine measurements, such as age, BMI and blood pressure, to flag high-risk patients for testing (Kavakiotis et al., 2017). It supports doctors; it does not replace them.

## 2. Problem Characteristics

This project predicts whether a patient has diabetes (positive or negative) from 1,000 patient records. The problem has four key traits:

- **Binary classification:** there are only two possible outcomes.
- **Tabular data:** each patient is one row with 7 features, such as age, BMI and glucose level. Tree-based models often perform best on this kind of data (Grinsztajn et al., 2022).
- **Imbalanced classes:** only about 15% of patients are positive. Models tend to favour the larger class, so accuracy alone can be misleading (He & Garcia, 2009).
- **Medical setting:** missing a diabetic patient (a false negative) is worse than a false alarm, so catching positive cases matters most.

## 3. Data Preprocessing & Feature Engineering

Models learn only as well as the data they are given, so the data must be cleaned and prepared first (Kuhn & Johnson, 2019). Common steps:

- **Missing values:** remove the rows, or fill gaps with the mean, median or most common value.
- **Outliers:** check extreme values. Keep them if they are realistic; fix or remove them if they are errors.
- **Encoding:** models need numbers, not text. Categories with a natural order (e.g. never → always) can be numbered in order (ordinal encoding). Categories without an order are split into yes/no columns (one-hot encoding).
- **Scaling:** put numeric features on a similar range. This matters for models like logistic regression and KNN, but not for tree-based models (Pedregosa et al., 2011).
- **Feature selection:** keep features that help prediction and drop ones that add noise or repeat the same information.
- **Avoid data leakage:** learn any preprocessing values (e.g. the mean used for scaling) from the training data only, so the test data stays unseen (Kaufman et al., 2012).

## 4. Handling Class Imbalance

When one class is much smaller, a model can score high accuracy by simply ignoring it (He & Garcia, 2009). Common fixes:

- **Oversampling:** add more examples of the smaller class. Simply copying existing examples can make the model memorise them.
- **SMOTE:** a smarter way to oversample. It picks a positive patient, finds similar positive patients nearby, and creates a new patient somewhere between them (Chawla et al., 2002). This gives the model new, realistic examples instead of copies.
- **Undersampling:** remove some examples of the larger class. Easy, but throws away data.
- **Combining over- and undersampling:** use SMOTE to add positive examples, then remove examples that sit on the border between the two classes and blur the boundary (Batista et al., 2004).

These fixes are not always needed. They can make a model's predicted probabilities less reliable, so results should be compared with and without them (van den Goorbergh et al., 2022). Any resampling must be applied to the training data only.

## 5. Model Architectures

Common models for this kind of problem:

- **Logistic Regression:** simple, fast and easy to explain, but it only captures simple, straight-line patterns.
- **Decision Tree:** easy to understand and visualise, but it overfits easily.
- **Random Forest:** combines many decision trees, which makes it accurate and stable (Breiman, 2001). It is slower and harder to explain.
- **K-Nearest Neighbours (KNN):** predicts by looking at the most similar patients. It is simple, but needs scaled data and becomes slow on large datasets.
- **Neural Network:** can learn very complex patterns, but needs a lot of data and is hard to explain.

Tree-based models such as random forest usually perform best on tabular data (data in a table) (Grinsztajn et al., 2022). However, in medical studies, complex models often do no better than logistic regression (Christodoulou et al., 2019). So logistic regression is a good starting point (baseline) to compare other models against.

## 6. Evaluation Metrics

With imbalanced data, accuracy is misleading. If 85% of patients are negative, a model that always predicts "negative" scores 85% accuracy while missing every diabetic patient. Better metrics look at each type of mistake (Sokolova & Lapalme, 2009):

- **Confusion matrix:** a count of correct and wrong predictions for each class. It shows true positives, true negatives, false positives and false negatives.
- **Recall:** out of all patients who really have diabetes, how many the model caught. This is the most important metric here, because missing a diabetic patient is the worst mistake.
- **Precision:** out of all patients the model flagged as diabetic, how many really are. Low precision means many false alarms.
- **F1-score:** a single score that balances precision and recall.
- **ROC-AUC:** how well the model ranks positive patients above negative ones, across all cut-offs. A score of 0.5 is random guessing; 1.0 is perfect.

For this project, recall and F1 should be the main metrics, supported by the confusion matrix.

## 7. Validation & Tuning

A model must be tested on data it has never seen, otherwise its scores will look better than they really are.

- **Stratified train/test split:** split the data into a training set and a test set (e.g. 80/20). "Stratified" keeps the same 85/15 class balance in both sets, so the test set still contains enough positive cases.
- **Stratified k-fold cross-validation:** split the training data into k groups (often 5). Train on all but one group, check the score on the group left out, and repeat until every group has been left out once. Averaging the scores is more reliable than a single split (Kohavi, 1995).
- **Hyperparameter tuning:** hyperparameters are model settings chosen before training, such as the number of trees in a random forest. Grid search tries every combination in a list. Random search tries random combinations and often finds equally good settings much faster (Bergstra & Bengio, 2012).
- **Preventing data leakage:** scaling and resampling (e.g. SMOTE) must be done inside each cross-validation fold, on the training part only. Otherwise information from the validation set leaks into training and inflates the scores (Kaufman et al., 2012).

The test set should be used only once, at the very end, to report the final model's performance.

## 8. Interpretability

In healthcare, doctors need to understand why a model made a prediction before they can trust it. For high-stakes decisions, simple models that can be explained are often preferred over "black box" models (Rudin, 2019).

- **Model coefficients:** in logistic regression, each feature's coefficient shows how strongly, and in which direction, it affects the risk of diabetes.
- **Feature importance:** tree-based models such as random forest show which features they relied on most (Breiman, 2001).

Explanations are also a sanity check. If a model relies on features in a way that does not make medical sense, it may have learned a problem in the data rather than a real pattern.

## 9. Summary & Chosen Methodology

Based on this review, the project will follow this plan:

- **Preprocessing:** check missing values and outliers, encode physical activity in its natural order, encode yes/no columns as 1/0, and scale numeric features for KNN and logistic regression.
- **Data split:** a stratified 80/20 train/test split, keeping the test set aside until the very end.
- **Class imbalance:** compare results with and without SMOTE, applied inside a pipeline so it only touches training data.
- **Models:** logistic regression as the baseline, then decision tree, random forest and KNN as candidates. The literature suggests tree-based models may perform well, but the final choice will be based on results, not assumptions.
- **Model selection:** compare all models with stratified 5-fold cross-validation and tune each one with grid or random search. Pick the model with the best recall and F1. If two models score similarly, choose the simpler one that is easier to explain.
- **Final evaluation:** refit the chosen model on all training data and report recall, precision, F1, ROC-AUC and the confusion matrix on the test set.
- **Interpretability:** check the chosen model's coefficients or feature importance to make sure its predictions make medical sense.

## 10. EDA Findings

The full analysis is in `eda.ipynb`. Key findings:

- **Data quality:** 1,000 patients and 8 columns, with no missing values, no duplicates and no invalid categories.
- **Distributions:** all numeric features are close to symmetric (skew under 0.5), so no transformation is needed.
- **Outliers:** each numeric feature has 5–12 outliers, but all are medically realistic values (e.g. age 95, BMI 54), so they are kept.
- **Class imbalance:** 85% negative and 15% positive, confirming the need for a stratified split and recall/F1 as the main metrics.
- **Reversed patterns:** positive patients have *lower* average glucose, BMI, blood pressure, cholesterol and age than negative patients. All 92 patients with fasting glucose of 126 or above are labelled negative, which contradicts the clinical diagnostic cutoff (American Diabetes Association, 2024).
- **Categorical features:** family history behaves as expected (diabetes rate 24.5% with vs 8.7% without). Physical activity shows no steady trend.
- **Correlation:** Pearson correlation was used, as the pairplot shows linear relationships. Fasting glucose has the strongest link to diagnosis (−0.54). No pair of features exceeds 0.8, so there is no multicollinearity.

**What this means:** because family history behaves normally while the numeric features are reversed, the dataset is likely synthetic rather than simply mislabelled. Models trained on it will learn these reversed patterns, so results describe this dataset rather than real-world diabetes. This could be flagged to the mentor.

## References

- American Diabetes Association. (2024). 2. Diagnosis and classification of diabetes: Standards of Care in Diabetes—2024. *Diabetes Care, 47*(Suppl. 1), S20–S42.
- Batista, G. E. A. P. A., Prati, R. C., & Monard, M. C. (2004). A study of the behavior of several methods for balancing machine learning training data. *ACM SIGKDD Explorations Newsletter, 6*(1), 20–29.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Christodoulou, E., Ma, J., Collins, G. S., Steyerberg, E. W., Verbakel, J. Y., & Van Calster, B. (2019). A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. *Journal of Clinical Epidemiology, 110*, 12–22.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems, 35* (Datasets and Benchmarks Track).
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284.
- International Diabetes Federation. (2021). *IDF Diabetes Atlas* (10th ed.). Brussels, Belgium.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21.
- Kavakiotis, I., Tsave, O., Salifoglou, A., Maglaveras, N., Vlahavas, I., & Chouvarda, I. (2017). Machine learning and data mining methods in diabetes research. *Computational and Structural Biotechnology Journal, 15*, 104–116.
- Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. In *Proceedings of the 14th International Joint Conference on Artificial Intelligence* (Vol. 2, pp. 1137–1143).
- Kuhn, M., & Johnson, K. (2019). *Feature engineering and selection: A practical approach for predictive models*. CRC Press.
- Lindström, J., & Tuomilehto, J. (2003). The Diabetes Risk Score: A practical tool to predict type 2 diabetes risk. *Diabetes Care, 26*(3), 725–731.
- Ministry of Health Singapore. (2016). *War on Diabetes*. Committee of Supply debate.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence, 1*(5), 206–215.
- Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management, 45*(4), 427–437.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- World Health Organization. (2024). *Diabetes* [Fact sheet].
