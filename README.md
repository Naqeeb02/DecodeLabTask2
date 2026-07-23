🌸 Iris Species Classification with K-Nearest Neighbors

A supervised machine learning project that classifies iris flowers into three species — Setosa, Versicolor, and Virginica — based on four physical measurements, using the K-Nearest Neighbors (KNN) algorithm.

Built as DecodeLabs Project 2: Data Classification Using AI.

📖 Overview

This project demonstrates the full supervised learning workflow — not just calling .fit(), but understanding why each step matters:

Loading and preparing real benchmark data
Scaling features so a distance-based algorithm treats them fairly
Splitting data into training and test sets to get an honest performance estimate
Tuning a key hyperparameter (K) instead of guessing it
Evaluating results with more than just accuracy
🗂️ Dataset

The classic Iris dataset, included directly with scikit-learn (no download required):

Property	Value
Samples	150 (50 per class — perfectly balanced)
Classes	Setosa, Versicolor, Virginica
Features	Sepal Length, Sepal Width, Petal Length, Petal Width (cm)
🧠 Why KNN?

KNN classifies a new flower by looking at its K closest neighbors (by distance) in the training data and taking a majority vote of their species. It's simple, has no complex training phase, and is a great first algorithm for learning core classification concepts like distance metrics, feature scaling, and the bias-variance trade-off.

⚙️ Pipeline (Input → Process → Output)

1. Input — Preprocessing

Load the Iris dataset
Split 80% train / 20% test (stratified, shuffled)
Scale features with StandardScaler, fit on training data only (prevents data leakage into the test set)

2. Process — Model Training

Sweep K from 1–30 and plot the Elbow Method curve to visualize overfitting (low K) vs. underfitting (high K)
Train the final model: KNeighborsClassifier(n_neighbors=5)
Fit on training data, predict on test data

3. Output — Evaluation

Confusion Matrix (per-class breakdown of correct/incorrect predictions)
Precision, Recall, and F1 Score (macro-averaged across all 3 classes)
Full classification_report for transparency
📊 Results

On a fixed random split (random_state=42):

Metric	Score
Accuracy	93.3%
Precision (macro)	0.944
Recall (macro)	0.933
F1 Score (macro)	0.933

Confusion Matrix:

Actual \ Predicted	Setosa	Versicolor	Virginica
Setosa	10	0	0
Versicolor	0	10	0
Virginica	0	2	8

Setosa is perfectly separable from the other two species. The only confusion is 2 Virginica samples misclassified as Versicolor — consistent with the known slight overlap between those two species in petal measurements.

Show Image Show Image

🛠️ Tech Stack
Python 3
scikit-learn — dataset, preprocessing, model, and metrics
NumPy — numerical operations
Matplotlib — plotting the elbow curve and confusion matrix
🚀 Getting Started
Prerequisites
Python 3.7+
pip
Installation
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
Usage
bash
python iris_knn_classifier.py

This will print the dataset summary, confusion matrix, and evaluation metrics to your terminal, and generate two files in the same folder:

elbow_method.png — error rate across K values
confusion_matrix.png — visual confusion matrix heatmap
📁 Project Structure
.
├── iris_knn_classifier.py   # Main script (full IPO pipeline)
├── requirements.txt         # Python dependencies
├── elbow_method.png         # Generated after running the script
├── confusion_matrix.png     # Generated after running the script
└── README.md
📌 Key Design Notes
Split before scaling: StandardScaler is fit only on the training set, then applied to the test set — avoiding data leakage that would make evaluation overly optimistic.
Why K=5: chosen via the elbow method — small enough to capture local structure, large enough to avoid noise-driven overfitting.
Why macro-averaged metrics: since all three classes are equally represented (50 samples each), macro-averaging weighs every class equally in the final Precision/Recall/F1 scores.
📄 License

This project is open source and available for educational use.
scikit-learn
numpy
matplotlib
