# ============================================================
# PROJECT 2: DATA CLASSIFICATION USING AI
# DecodeLabs Industrial Training Kit - Batch 2026
# Algorithm: K-Nearest Neighbors (KNN)
# Dataset: Iris Benchmark
# ============================================================

# STEP 1: IMPORT LIBRARIES
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, f1_score,
                             classification_report, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  PROJECT 2: DATA CLASSIFICATION USING AI")
print("  DecodeLabs | Batch 2026 | KNN on Iris Dataset")
print("=" * 60)

# ============================================================
# STEP 2: LOAD AND UNDERSTAND THE DATASET
# ============================================================
print("\n[STEP 1] Loading the Iris Dataset...")
iris = load_iris()
X = iris.data        # Features: sepal_length, sepal_width, petal_length, petal_width
y = iris.target      # Labels: 0=Setosa, 1=Versicolor, 2=Virginica

df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(y, iris.target_names)

print(f"\n  Total Samples  : {X.shape[0]}")
print(f"  Features       : {X.shape[1]} (Sepal L, Sepal W, Petal L, Petal W)")
print(f"  Classes        : {len(iris.target_names)} ({', '.join(iris.target_names)})")
print(f"\n  Class Distribution:")
print(df['species'].value_counts().to_string())
print("\n  First 5 Rows:")
print(df.head().to_string())

# ============================================================
# STEP 3: FEATURE SCALING (StandardScaler)
# ============================================================
print("\n[STEP 2] Applying Feature Scaling (StandardScaler)...")
print("  WHY: KNN is distance-based. Without scaling, large-range")
print("       features dominate the distance calculation unfairly.")

scaler = StandardScaler()

# ============================================================
# STEP 4: TRAIN-TEST SPLIT (80% Train, 20% Test)
# ============================================================
print("\n[STEP 3] Splitting Data: 80% Train | 20% Test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# Scale AFTER splitting (prevent data leakage)
X_train_scaled = scaler.fit_transform(X_train)  # fit + transform on train
X_test_scaled  = scaler.transform(X_test)       # only transform on test

print(f"  Training Samples : {X_train.shape[0]}")
print(f"  Testing Samples  : {X_test.shape[0]}")

# ============================================================
# STEP 5: FIND OPTIMAL K (Elbow Method)
# ============================================================
print("\n[STEP 4] Finding Optimal K using Elbow Method...")
k_scores = {}
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    score = knn.score(X_test_scaled, y_test)
    k_scores[k] = round(score * 100, 2)

best_k = max(k_scores, key=k_scores.get)
print(f"\n  K-Value Accuracy Table:")
for k, acc in k_scores.items():
    marker = " ← BEST" if k == best_k else ""
    print(f"    K={k:2d} : {acc}%{marker}")

print(f"\n  Optimal K = {best_k} (Accuracy: {k_scores[best_k]}%)")

# ============================================================
# STEP 6: TRAIN THE KNN MODEL
# ============================================================
print(f"\n[STEP 5] Training KNN Model (K={best_k})...")
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
print("  Model trained successfully!")

# ============================================================
# STEP 7: MAKE PREDICTIONS
# ============================================================
print("\n[STEP 6] Making Predictions on Test Set...")
y_pred = model.predict(X_test_scaled)

print("\n  Sample Predictions (first 10):")
print(f"  {'Actual':<15} {'Predicted':<15} {'Correct?'}")
print(f"  {'-'*45}")
for actual, pred in zip(y_test[:10], y_pred[:10]):
    actual_name = iris.target_names[actual]
    pred_name   = iris.target_names[pred]
    correct     = "✓" if actual == pred else "✗"
    print(f"  {actual_name:<15} {pred_name:<15} {correct}")

# ============================================================
# STEP 8: OUTPUT VALIDATION
# ============================================================
print("\n[STEP 7] Model Evaluation...")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# F1 Score (weighted - handles multi-class)
f1 = f1_score(y_test, y_pred, average='weighted')

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print(f"\n  ┌─────────────────────────────────┐")
print(f"  │         RESULTS SUMMARY          │")
print(f"  ├─────────────────────────────────┤")
print(f"  │  Accuracy  : {accuracy*100:.2f}%              │")
print(f"  │  F1 Score  : {f1:.4f}               │")
print(f"  └─────────────────────────────────┘")

print(f"\n  Confusion Matrix:")
print(f"  (Rows=Actual, Cols=Predicted)")
print(f"  {'':8}", end='')
for name in iris.target_names:
    print(f"  {name[:8]:>8}", end='')
print()
for i, row in enumerate(cm):
    print(f"  {iris.target_names[i]:>8}", end='')
    for val in row:
        print(f"  {val:>8}", end='')
    print()

print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ============================================================
# STEP 9: TEST WITH A NEW FLOWER
# ============================================================
print("\n[STEP 8] Predicting a New Flower Sample...")
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])  # Likely Setosa
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)
probabilities = model.predict_proba(new_flower_scaled)

print(f"  Input Features: Sepal L=5.1, Sepal W=3.5, Petal L=1.4, Petal W=0.2")
print(f"  Predicted Class: {iris.target_names[prediction[0]].upper()}")
print(f"  Confidence Scores:")
for name, prob in zip(iris.target_names, probabilities[0]):
    bar = '█' * int(prob * 20)
    print(f"    {name:<12}: {prob*100:5.1f}%  {bar}")

print("\n" + "=" * 60)
print("  PROJECT 2 COMPLETE!")
print("=" * 60)

# Save results for reporting
results = {
    'best_k': best_k,
    'accuracy': accuracy,
    'f1_score': f1,
    'confusion_matrix': cm.tolist(),
    'k_scores': k_scores
}

import json
with open('results.json', 'w') as f:
    json.dump(results, f)

