# Model Explanation

## What the model does

The model predicts whether a patient has diabetes (positive or negative) from 7 measurements, plus 1 feature we created called `risk_count`. The final model is logistic regression.

Warning: this model should not be used on real patients. See the limitations below.

## How it works

1. Missing values are filled in, the numbers are scaled and the categories are turned into numbers.
2. Logistic regression gives each feature a weight and adds them up into a probability between 0 and 1.
3. If the probability is 0.5 or higher, the patient is flagged as positive.

Only 15% of the patients are positive, so we use `class_weight="balanced"`. This makes mistakes on positive patients count more during training. It also pushes the probabilities up, so they should be used to rank patients and not be read as the exact risk.

## Why we chose logistic regression

We compared it with random forest and KNN, and tuned all three using F2. F2 balances recall and precision but counts recall as more important, since missing a patient is worse than a false alarm.

- Logistic regression missed 10 of the 120 diabetic patients in training, with 87 false alarms.
- Random forest missed 14, with 73 false alarms.
- KNN missed 44, with 36 false alarms.

Logistic regression and random forest were almost tied when we tested them again on new folds (F2 of 0.808 vs 0.803). We picked logistic regression because it is simpler, easier to explain, misses fewer patients and barely overfits. The gap between its training and validation F2 is only 0.017, compared to 0.109 for random forest.

## Final results

We tested the final model once on 200 patients it had never seen:

- Recall: 0.867, it caught 26 of the 30 diabetic patients
- Precision: 0.591, it gave 18 false alarms
- F1: 0.703
- F2: 0.793
- ROC-AUC: 0.971
- Accuracy: 0.890

These are close to the cross validation scores, so the model works on new patients from this dataset. The test set only has 30 diabetic patients, so one missed patient changes recall by about 3%.

## Which features matter

A positive weight means diabetes is more common at higher values in our data, and a negative weight means it is less common. Most of the weights are negative because the dataset itself is reversed, see the limitations below.

- `fasting_glucose_level`: -3.53
- `family_history_of_diabetes`: 1.48
- `bmi`: -0.79
- `age`: -0.52
- `risk_count`: -0.51
- `physical_activity_frequency`: -0.51
- `cholesterol_level`: -0.25
- `blood_pressure`: -0.14

Glucose has the biggest effect. The numeric features are scaled so their weights can be compared with each other, but the two categorical features are not scaled, so their weights are on a different scale. Some features also overlap, for example `risk_count` is built from the numeric features, so they share the effect between them.

## Changing the cutoff

The default cutoff is 0.5. A lower cutoff catches more patients but gives more false alarms. On the training data:

- 0.3: misses 4 patients, 119 false alarms
- 0.5: misses 10 patients, 87 false alarms
- 0.7: misses 26 patients, 49 false alarms

## Limitations

- The data is reversed. In this dataset, patients with higher glucose, BMI, age, blood pressure and cholesterol have diabetes less often, which is the opposite of real life. We saw this in the EDA, before any model was trained. The model only learned what the data shows, so it would tell a patient with very high glucose that they are fine, which is dangerous. The dataset is most likely synthetic.
- The dataset is small, with 1,000 patients and only 150 positive cases.
- It has only been tested on this dataset, not on patients from a hospital.
- About 4 in 10 flagged patients are false alarms, so a positive result would still need a blood test.
