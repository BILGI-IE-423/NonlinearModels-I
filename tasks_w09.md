# IE 423 - Machine Learning | Week 09 Lab Tasks
## Nonlinear ML Models I: SVM with Kernel Trick

Work through the parts below in order. For each part, write the Python code as instructed.

---

### Part 0 — Imports

1. Import all required libraries at the top of your script:
   ```python
   import numpy as np
   import pandas as pd
   import matplotlib.pyplot as plt
   from matplotlib.colors import ListedColormap
   from sklearn.svm import SVC
   from sklearn.inspection import DecisionBoundaryDisplay
   from sklearn.preprocessing import StandardScaler
   from sklearn.model_selection import train_test_split
   from sklearn.metrics import confusion_matrix, accuracy_score
   from IPython.display import Image
   import warnings
   warnings.filterwarnings('ignore')
   ```

---

### Part 1 — Last time with SVM (Linear)

1. Load `Default.csv` into a DataFrame.
2. Apply one-hot encoding to the `default` and `student` columns using `pd.get_dummies()`.
3. Drop the `default_No` column and rename `default_Yes` to `default`.
4. Define features `X` with columns `['balance', 'income', 'student_No', 'student_Yes']` and target `y` as the `default` column.
5. Split into training and test sets using `test_size=0.2` and `random_state=25`.
6. Scale features using `StandardScaler`: fit on the training set, then transform both training and test sets.
7. Train an `SVC` with `kernel='linear'` on the scaled training data.
8. Predict on the scaled test data.
9. Compute the confusion matrix and extract TN, FP, FN, and TP.
10. Calculate and print: Accuracy, Precision, Recall (Sensitivity), False Positive Rate, and F1-score.
11. Observe the result: the linear SVM predicts all negatives — Precision and F1-score are NaN, Recall = 0.0.

---

### Part 2 — Kernel Trick: Hyperparameter Search

1. Define a list of C values: `[1, 2, 3, 4, 5, 10]`.
2. For each value of C, train an `SVC(C=i, gamma='auto', kernel='rbf')` on the scaled training data.
3. Predict on the scaled test data and compute the confusion matrix.
4. Extract TN, FP, FN, TP and calculate Accuracy, Precision, Recall, and False Positive Rate.
5. Append each metric to its respective list.
6. Plot all four metrics (Accuracy, Precision, Recall, False Positive Rate) against C values on the same figure. Add a legend and display the plot.

---

### Part 3 — Best RBF Model Evaluation

1. Train the best model identified from Part 2: `SVC(C=4, gamma='auto', kernel='rbf')` on the scaled training data.
2. Predict on the scaled test data and compute the confusion matrix.
3. Extract TN, FP, FN, TP and calculate Accuracy, Precision, Recall, and False Positive Rate.
4. Print the confusion matrix and the four metrics rounded to 3 decimal places.

---

### Part 4 — Exercise: Implement k-NN

1. Import `KNeighborsClassifier` from `sklearn.neighbors`.
2. Using the same scaled training and test data from Part 1, train a k-NN classifier.
3. Tune the number of neighbors `k` and evaluate using the same metrics: Accuracy, Precision, Recall, False Positive Rate, and F1-score.
4. Compare k-NN performance with the best RBF SVM from Part 3. Which model performs better?

---
