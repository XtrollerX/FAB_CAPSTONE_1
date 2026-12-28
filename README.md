# Diabetes Prediction

This project predicts whether a patient has diabetes (positive or negative) from 7 measurements, using 1,000 patient records. The final model is logistic regression. On 200 patients it had never seen, it caught 26 of the 30 diabetic patients and gave 18 false alarms.

The model should not be used on real patients. The patterns in the dataset are reversed, for example the diabetic patients have lower glucose on average, which is the opposite of real life.

## How to Run

Put `Patient.csv` next to the project folder, not inside it. Then run these from the folder that contains both:

```
pip install -r FAB_CAPSTONE_1/requirements.txt
python FAB_CAPSTONE_1/main.py
```

It takes about a minute. The full steps, including how to predict new patients, are in the [deployment guide](documentation/deployment_guide.md).

## Project Files

- `eda.ipynb`: explores the data
- `main.py`: runs everything in order, from loading the data to testing the final model
- `src/`: the functions used by `main.py`
- `diabetes_model.joblib`: the trained final model
- `documentation/`: the [API documentation](documentation/api.md), [model explanation](documentation/model_explanation.md) and [deployment guide](documentation/deployment_guide.md)

The scores are saved in these files:

- `model_comparison.csv`: the models before tuning
- `overfitting_check.csv`: training vs validation scores, before and after tuning
- `tuned_model_comparison.csv`: the models after tuning
- `cutoff_comparison.csv`: patients caught, missed and falsely flagged at different cutoffs
- `final_test_results.csv`: the final model on the test set

# Literature Review: Binary Classification for Diabetes Prediction

## 1. Introduction

Around 537 million adults had diabetes in 2021 and almost half of them did not know they had it (IDF, 2021). If it is not treated, it can lead to heart disease, kidney failure, blindness and amputations (WHO, 2024). In Singapore, MOH declared a "War on Diabetes" in 2016 (MOH, 2016), so catching it early is important.

Doctors diagnose diabetes using blood tests (American Diabetes Association, 2024), and they use simple risk questionnaires to decide who should get tested (Lindström & Tuomilehto, 2003). Machine learning can help by looking at routine measurements like age, BMI and blood pressure together and flagging patients who are high risk (Kavakiotis et al., 2017). The idea is to help doctors decide who to test, not to replace them.

## 2. Problem Characteristics

We are predicting whether a patient has diabetes (positive or negative) using 1,000 patient records. A few things to note about this problem:

- It is a binary classification problem since there are only two outcomes.
- The data is tabular, meaning each patient is one row with 7 features like age, BMI and glucose level. Tree based models usually do well on this type of data (Grinsztajn et al., 2022).
- The classes are imbalanced. Only about 15% of patients are positive, so a model can lean towards the bigger class and accuracy alone can be misleading (He & Garcia, 2009).
- It is a medical problem, so missing a diabetic patient (false negative) is worse than a false alarm (false positive). Catching the positive cases is the priority.

## 3. Data Preprocessing & Feature Engineering

A model is only as good as the data it learns from, so the data has to be cleaned and prepared first (Kuhn & Johnson, 2019). The usual steps are:

- Missing values: either drop the rows or fill them in with the mean, median or most common value.
- Outliers: look at the extreme values. If they are realistic we keep them, if they are errors we fix or remove them.
- Encoding: models only take numbers, not text. If the categories have an order (e.g. never to always) we number them in that order, which is ordinal encoding. If there is no order we split them into yes/no columns, which is one hot encoding.
- Scaling: put the numeric features on a similar range. Logistic regression and KNN need this but tree based models don't (Pedregosa et al., 2011).
- Feature selection: keep the features that help with prediction and drop the ones that are just noise or repeat the same information.
- Data leakage: any preprocessing values (e.g. the mean used for scaling) should be learnt from the training data only, so the test data stays unseen (Kaufman et al., 2012).

## 4. Handling Class Imbalance

When one class is much smaller, a model can get high accuracy by just ignoring it (He & Garcia, 2009). Some common ways to fix this:

- Oversampling adds more examples of the smaller class. If we just copy existing examples, the model might memorise them.
- SMOTE is a better way to oversample. It takes a positive patient, finds other positive patients close to it, and creates a new patient somewhere in between (Chawla et al., 2002). So the model gets new examples instead of copies.
- Undersampling removes some examples of the bigger class. It is easy to do but we lose data.
- We can also combine both. Use SMOTE to add positive examples, then remove the examples sitting on the border between the two classes that make the boundary unclear (Batista et al., 2004).

These fixes are not always needed though. They can make the predicted probabilities less reliable, so we should compare results with and without them (van den Goorbergh et al., 2022). Resampling should only be done on the training data.

## 5. Model Architectures

These are some common models for this type of problem:

- Logistic regression is simple, fast and easy to explain, but it can only pick up straight line patterns.
- Decision tree is easy to understand and visualise, but it overfits easily.
- Random forest combines many decision trees, so it is more accurate and stable (Breiman, 2001). The downside is that it is slower and harder to explain.
- KNN predicts by looking at the most similar patients. It is simple, but the data needs to be scaled and it gets slow on big datasets.
- Neural networks can learn very complex patterns, but they need a lot of data and are hard to explain.

Tree based models like random forest usually do best on tabular data (Grinsztajn et al., 2022). However in medical studies, complex models often don't do any better than logistic regression (Christodoulou et al., 2019). So logistic regression makes a good baseline to compare the other models against.

## 6. Evaluation Metrics

Accuracy is misleading when the data is imbalanced. If 85% of patients are negative, a model that predicts "negative" every time gets 85% accuracy but misses every diabetic patient. So we need metrics that look at each type of mistake (Sokolova & Lapalme, 2009):

- Confusion matrix: shows the true positives, true negatives, false positives and false negatives.
- Recall: out of everyone who actually has diabetes, how many the model caught. This is the most important one for us since missing a diabetic patient is the worst mistake.
- Precision: out of everyone the model flagged as diabetic, how many actually are. Low precision means a lot of false alarms.
- F1 score: one score that balances precision and recall.
- ROC-AUC: how well the model ranks positive patients above negative ones across all cut offs. 0.5 is random guessing and 1.0 is perfect.

For this project recall and F1 will be the main metrics, together with the confusion matrix.

## 7. Validation & Tuning

The model has to be tested on data it has never seen, if not the scores will look better than they actually are.

- Stratified train/test split: split the data into a training set and a test set (e.g. 80/20). Stratified means both sets keep the same 85/15 class balance, so the test set still has enough positive cases.
- Stratified k-fold cross validation: split the training data into k groups (usually 5), with each group having the same class balance. Train on all the groups except one, score on the one left out, and repeat until every group has been left out once. Taking the average is more reliable than just one split (Kohavi, 1995).
- Hyperparameter tuning: hyperparameters are settings we choose before training, like the number of trees in a random forest. Grid search tries every combination, while random search tries random combinations and is usually much faster with similar results (Bergstra & Bengio, 2012).
- Data leakage: scaling and resampling (e.g. SMOTE) have to be done inside each fold on the training part only. If not, information from the validation fold leaks into training and the scores get inflated (Kaufman et al., 2012).

The test set is only used once at the very end to report the final model's performance.

## 8. Interpretability

In healthcare, doctors need to understand why a model made a prediction before they can trust it. For high stakes decisions, simple models that can be explained are often preferred over "black box" models (Rudin, 2019).

- Coefficients: in logistic regression, each feature's coefficient shows how strongly it affects the risk of diabetes and in which direction.
- Feature importance: tree based models like random forest show which features they relied on the most (Breiman, 2001).

This is also a good sanity check. If the model uses a feature in a way that doesn't make medical sense, it might have learnt a problem in the data instead of a real pattern.

## 9. Summary & Chosen Methodology

Based on the review, this is the plan:

- Preprocessing: check missing values and outliers, encode physical activity in its natural order, encode the yes/no columns as 1/0, and scale the numeric features for KNN and logistic regression.
- Data split: stratified 80/20 train/test split, and keep the test set aside until the end.
- Class imbalance: compare results with and without SMOTE, done inside a pipeline so it only touches the training data.
- Models: logistic regression as the baseline, then decision tree, random forest and KNN as the candidates. The literature says tree based models might do well, but we will choose based on the results.
- Model selection: compare all the models using stratified 5-fold cross validation and tune each one with grid or random search. Pick the one with the best recall and F1. If two models are close, go with the simpler one that is easier to explain.
- Final evaluation: retrain the chosen model on all the training data, then report recall, precision, F1, ROC-AUC and the confusion matrix on the test set.
- Interpretability: check the coefficients or feature importance to make sure the predictions make medical sense.

## 10. EDA Findings

The full analysis is in `eda.ipynb`. The main findings are:

- Data quality: there are 1,000 patients and 8 columns, with no missing values, no duplicates and no invalid categories.
- Distributions: all the numeric features are close to symmetric (skew under 0.5), so no transformation is needed.
- Outliers: each numeric feature has 5 to 12 outliers, but they are all realistic values (e.g. age 95, BMI 54), so we keep them.
- Class imbalance: 85% negative and 15% positive, which is why we need a stratified split and recall/F1 as the main metrics.
- Reversed patterns: the positive patients actually have lower average glucose, BMI, blood pressure, cholesterol and age than the negative patients. All 92 patients with fasting glucose of 126 and above are labelled negative, which goes against the clinical cutoff for diabetes (American Diabetes Association, 2024).
- Categorical features: family history makes sense (24.5% diabetes rate with family history vs 8.7% without). Physical activity doesn't show any clear trend.
- Correlation: we used Pearson correlation since the pairplot shows linear relationships. Fasting glucose has the strongest link to diagnosis (-0.54). No pair of features goes above 0.8, so there is no multicollinearity.





## Baseline Results

We compared two models using stratified 5-fold cross validation on the training data.

The dummy model does not look at the features at all, it just predicts negative for everyone. It gets 85% accuracy because 85% of the patients are negative, but its recall is 0, so it misses all 120 diabetic patients. It is only there as the minimum score to beat.

Logistic regression is our real baseline, and it learns from the 8 features. Its accuracy is only slightly higher at 87.9%, but its recall is 0.917, so it catches 110 of the 120 diabetic patients and misses 10. The cost is 87 false alarms, while the dummy has none since it never flags anyone.

The two models look similar on accuracy but are very different on recall, which shows why accuracy is misleading for our data. The next models need to beat logistic regression, with a recall of 0.917 and an F1 of 0.703, mainly by reducing the false alarms. The test set is not used here, we kept it for the final evaluation.


## Model Comparison

We compared logistic regression with two models that work differently, using the same 5 folds and metrics. Random forest lets 300 decision trees vote, and KNN copies the majority of the 5 most similar patients.

Logistic regression has the best recall at 0.917. It misses 10 out of 120 diabetic patients but gives 87 false alarms. Random forest has the best F1 at 0.745 with only 45 false alarms, but it misses 22 patients. KNN has the fewest false alarms at 30, but it misses 48 patients, so it is the weakest choice for us.

At this point logistic regression was our first choice, since missing a patient is worse than a false alarm. It is also easier to explain to doctors. These scores are before tuning, and are in `model_comparison.csv`.

## Model Tuning

We tuned all three models with grid search and 5-fold cross validation on the training data. We used the F2 score to pick the best settings, because it counts recall as more important than precision.

- Logistic regression did not change, the default setting was already the best. It still misses 10 patients with 87 false alarms, and it barely overfits.
- Random forest improved the most. It was overfitting, so limiting how much the trees can grow helped. It now misses 14 patients instead of 22, but its false alarms went up from 45 to 73.
- KNN improved slightly, but it still misses 44 patients.

We then tested the tuned models again on new folds, to check that the scores were not just lucky. Logistic regression and random forest were almost tied, with an F2 of 0.808 and 0.803. We chose logistic regression because it is simpler, easier to explain and misses fewer patients.

## Final Results

We used the test set once, on the final model. It has 200 patients and 30 of them are diabetic.

- Recall is 0.867, it caught 26 of the 30 diabetic patients.
- Precision is 0.591, it gave 18 false alarms.
- F1 is 0.703, F2 is 0.793 and ROC-AUC is 0.971.

These are close to the cross validation scores, so the model also works on patients it has not seen from this dataset. Glucose affects the predictions the most, and it follows the reversed pattern we found in the EDA. The [model explanation](documentation/model_explanation.md) covers this in more detail.

## Changes from the Plan

- We used class weights instead of SMOTE. They make mistakes on diabetic patients count more, without creating any fake patients. We did not test SMOTE, so we cannot say which is better.
- We skipped the decision tree, since random forest is already made up of many decision trees.
- We added F2 for tuning, because F1 treats recall and precision as equally important.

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
