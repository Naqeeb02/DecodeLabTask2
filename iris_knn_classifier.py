"""
DecodeLabs Project 2 - Data Classification Using AI
=====================================================
Objective : Build a Supervised Learning classifier that teaches a machine to
            recognize flower species from measurements, using pure algorithmic
            pattern-matching (K-Nearest Neighbors) rather than hard-coded rules.

Pipeline  : Follows the INPUT -> PROCESS -> OUTPUT (IPO) framework requested.

Author    : DecodeLabs AI Engineering Team
"""

# ---------------------------------------------------------------------------
# 0. IMPORTS
# ---------------------------------------------------------------------------
# We only import what we strictly need. Grouping imports by purpose (data,
# model, metrics, visualization) makes the pipeline easier to audit later.
import os
import matplotlib
# WHY force the 'Agg' backend BEFORE importing pyplot: on machines with no
# display attached (headless servers, some Windows/Linux setups, certain
# IDEs), matplotlib's default backend can silently fail to save figures or
# throw a backend error. 'Agg' is a non-interactive, file-writing-only
# backend that works everywhere and guarantees plt.savefig() actually
# produces a .png file on disk, regardless of environment.
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    classification_report,
)

# Reproducibility: fixing a random seed means anyone re-running this script
# gets the exact same train/test split and therefore the exact same results.
# This is essential for debugging and for fair comparisons between models.
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. INPUT — Data Handling & Preprocessing
# ---------------------------------------------------------------------------

# 1a. Load the Iris dataset.
# WHY: load_iris() ships directly with scikit-learn, so no external file or
# internet access is required. It gives us 150 samples, 4 numeric features,
# and 3 balanced classes (50 samples each) — exactly the spec above.
iris = load_iris()
X = iris.data          # shape (150, 4): sepal length/width, petal length/width
y = iris.target        # shape (150,): 0 = Setosa, 1 = Versicolor, 2 = Virginica
feature_names = iris.feature_names
target_names = iris.target_names

print("Running script from:", os.getcwd())
print("(The two .png files below will be saved in this exact folder.)")
print("-" * 60)
print("Dataset shape:", X.shape)
print("Classes:", list(target_names))
print("Samples per class:", np.bincount(y))
print("-" * 60)

# 1b. Split into Training (80%) and Test (20%) sets FIRST, before scaling.
# WHY split before scaling (a deliberate refinement on the naive approach):
# If we fit StandardScaler on the FULL dataset and THEN split, the scaler's
# mean/variance would have "seen" the test set. That leaks information about
# data the model is supposed to have never encountered, and gives an overly
# optimistic (dishonest) evaluation later. Best practice is: split first,
# fit the scaler ONLY on the training data, then apply that same
# transformation to the test data. This mimics real-world deployment, where
# the model must handle brand-new data it never trained on.
#
# stratify=y ensures the 80/20 split keeps the same class balance (roughly
# 40/10 per class) in both sets — important since Iris is a 3-class problem
# and we don't want the shuffle to accidentally starve one class.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,          # 20% held out for honest validation
    random_state=RANDOM_STATE,
    shuffle=True,            # removes any ordering bias in the raw file
    stratify=y                # preserve class proportions in both splits
)

print(f"Training samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")
print("-" * 60)

# 1c. Scaling: Apply StandardScaler so every feature contributes fairly.
# WHY: KNN is a DISTANCE-based algorithm (it literally measures Euclidean
# distance between points to find "neighbors"). Petal length might range
# 1-7 cm while petal width ranges 0.1-2.5 cm. Without scaling, the feature
# with the larger numeric range would dominate the distance calculation
# purely because of its units — not because it's more informative.
# StandardScaler transforms each feature to Mean = 0, Variance = 1, putting
# all four measurements on equal footing.
scaler = StandardScaler()

# fit_transform on TRAIN: learn mean/std from training data AND apply it.
X_train_scaled = scaler.fit_transform(X_train)

# transform (NOT fit_transform) on TEST: reuse the training set's mean/std.
# WHY: using the test set's own statistics would again leak information
# and simulate the model having "insider knowledge" it wouldn't have in
# a real deployment scenario.
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# 2. PROCESS — Model Training
# ---------------------------------------------------------------------------

# 2a. BONUS — Elbow Method: search for the optimal K before committing to one.
# WHY: K is a hyperparameter, not something the model learns on its own.
#   - K too small (e.g., K=1) -> the model memorizes noise in individual
#     points -> OVERFITTING (great on training data, shaky on new data).
#   - K too large (e.g., K=100) -> the model blurs every class into a
#     single "average" vote -> UNDERFITTING (misses real class boundaries).
# We test a range of K values and plot the resulting test error rate. The
# "elbow" of the curve — where error rate stops improving much — points to
# a K that balances bias and variance.
k_range = range(1, 31)
error_rates = []

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    preds_temp = knn_temp.predict(X_test_scaled)
    error_rate = np.mean(preds_temp != y_test)   # fraction of wrong predictions
    error_rates.append(error_rate)

plt.figure(figsize=(9, 5))
plt.plot(k_range, error_rates, marker='o', linestyle='dashed',
         color='steelblue', markerfacecolor='darkorange')
plt.title("Elbow Method: Test Error Rate vs. K Value")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Error Rate on Test Set")
plt.axvline(x=5, color='green', linestyle=':', label='Chosen K = 5')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_method.png", dpi=150)
plt.close()
print("Saved:", os.path.abspath("elbow_method.png"))
print("-" * 60)

# 2b. Instantiate the final KNN model.
# WHY K=5: it's a common, robust default — small enough to capture local
# structure, large enough to smooth out noise/outliers. The elbow plot
# above lets us visually confirm 5 sits in a low-error, stable region
# rather than blindly trusting the default.
model = KNeighborsClassifier(n_neighbors=5)

# 2c. Fit — the model "memorizes" the map of scaled feature-space -> label.
# KNN is a "lazy learner": there's no real training computation here, it
# just stores the training points so it can compare new points against them.
model.fit(X_train_scaled, y_train)

# 2d. Predict — apply that stored logic to unseen test data.
predictions = model.predict(X_test_scaled)


# ---------------------------------------------------------------------------
# 3. OUTPUT — Validation & Metrics
# ---------------------------------------------------------------------------

# 3a. Confusion Matrix
# WHY: A single accuracy number can hide WHICH classes are being confused
# for one another. The confusion matrix breaks performance down per class:
#   - Diagonal cells = correct predictions (True Positives for that class)
#   - Off-diagonal cells = errors:
#       * Row-wise off-diagonal = False Negatives (actual class X, missed)
#       * Column-wise off-diagonal = False Positives (predicted X, wrong)
#   - Everything outside a class's row/column (that's correctly NOT that
#     class) contributes to True Negatives for that class.
cm = confusion_matrix(y_test, predictions)
print("Confusion Matrix (rows = actual, columns = predicted):")
print(cm)
print()

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap='Blues', colorbar=True)
plt.title("Confusion Matrix — Iris KNN Classifier (K=5)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Saved:", os.path.abspath("confusion_matrix.png"))
print("-" * 60)

# 3b. Precision, Recall, F1 Score
# WHY not rely on accuracy alone: accuracy can be misleading, especially if
# classes were imbalanced (they aren't here, but it's good discipline).
#   - Precision = TP / (TP + FP): "Of everything I labeled Class X, how much
#     did I get right?" High precision = few false alarms.
#   - Recall    = TP / (TP + FN): "Of everything that truly IS Class X, how
#     much did I catch?" High recall = few missed cases.
#   - F1 Score  = harmonic mean of Precision & Recall. It punishes models
#     that are lopsided (e.g., very high precision but terrible recall),
#     giving one balanced number that reflects overall structural integrity.
#
# average='macro' treats all 3 classes equally regardless of sample count —
# appropriate here since Iris is perfectly balanced (50/50/50).
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, average='macro')
recall = recall_score(y_test, predictions, average='macro')
f1 = f1_score(y_test, predictions, average='macro')

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}  (macro-averaged across 3 classes)")
print(f"Recall    : {recall:.4f}  (macro-averaged across 3 classes)")
print(f"F1 Score  : {f1:.4f}  (harmonic mean of precision & recall)")
print("-" * 60)

# 3c. Full per-class breakdown for transparency/auditing.
print("Detailed classification report (per class):")
print(classification_report(y_test, predictions, target_names=target_names))
