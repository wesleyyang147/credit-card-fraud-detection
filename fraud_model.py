

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# ------------------------------------------------------------
# 1. LOAD THE DATA
# ------------------------------------------------------------
# Read the CSV file into a pandas DataFrame (like a table).
df = pd.read_csv("data/creditcard.csv")

# ------------------------------------------------------------
# 2. EXPLORE THE DATA
# ------------------------------------------------------------
# Shape = (number of rows, number of columns)
print("Dataset shape:", df.shape)

# Column names
print("\nColumns:")
print(list(df.columns))

# How many normal (0) vs fraud (1) transactions?
print("\nClass distribution (counts):")
print(df["Class"].value_counts())

# Same thing as percentages, so you can see how imbalanced it is.
print("\nClass distribution (percent):")
print((df["Class"].value_counts(normalize=True) * 100).round(3))

# ------------------------------------------------------------
# 3. SPLIT INTO FEATURES (X) AND TARGET (y)
# ------------------------------------------------------------
# X = the information the model learns from (everything except Class)
# y = the answer we want to predict (Class: 0 = normal, 1 = fraud)
X = df.drop("Class", axis=1)
y = df["Class"]

# ------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ------------------------------------------------------------
# 80% of the data trains the model, 20% is kept hidden to test it.
# random_state=42 makes the split the same every time you run it.
# stratify=y keeps the fraud percentage the same in both sets.
# This matters because fraud is very rare.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining set size:", X_train.shape[0])
print("Test set size:", X_test.shape[0])

# ------------------------------------------------------------
# 5. TRAIN THE RANDOM FOREST
# ------------------------------------------------------------
# A Random Forest is many decision trees that vote together.
# class_weight="balanced" tells the model to pay extra attention
# to fraud cases, since there are so few of them.
# n_jobs=-1 uses all your CPU cores so training is faster.
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining the model... (this may take a minute)")
model.fit(X_train, y_train)
print("Training finished!")

# Instead of asking for a final yes/no, ask for the fraud PROBABILITY.
# For a Random Forest, this is the share of trees that vote "fraud".
y_proba = model.predict_proba(X_test)[:, 1]

threshold = 0.6

y_pred = (y_proba >= threshold).astype(int)

print(f"\nUsing threshold: {threshold}")

# ------------------------------------------------------------
# 7. EVALUATE THE MODEL
# ------------------------------------------------------------
# Confusion matrix layout for labels [0, 1]:
#   [[TN, FP],
#    [FN, TP]]
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# Accuracy: out of ALL transactions, how many did we get right?
# (Can be misleading here, because ~99.8% are normal.)
accuracy = accuracy_score(y_test, y_pred)

# Precision: when the model says "fraud", how often is it right?
precision = precision_score(y_test, y_pred)

# Recall: out of all REAL frauds, how many did we catch?
recall = recall_score(y_test, y_pred)

# False positive rate: out of all NORMAL transactions,
# how many did we wrongly flag as fraud?
false_positive_rate = fp / (fp + tn)

print("\n===== MODEL RESULTS =====")
print(f"Accuracy:            {accuracy:.4f}")
print(f"Precision:           {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"False Positive Rate: {false_positive_rate:.6f}")

# ------------------------------------------------------------
# 8. CONFUSION MATRIX, EXPLAINED
# ------------------------------------------------------------
print("\nConfusion Matrix:")
print(cm)

print("\n===== CONFUSION MATRIX BREAKDOWN =====")
print(f"True Negatives  (TN): {tn}  -> normal transactions correctly called normal")
print(f"False Positives (FP): {fp}  -> normal transactions wrongly flagged as fraud")
print(f"False Negatives (FN): {fn}  -> fraud transactions the model MISSED")
print(f"True Positives  (TP): {tp}  -> fraud transactions correctly caught")
# ------------------------------------------------------------
# 9. SHOW RESULTS AS TABLES
# ------------------------------------------------------------
# Confusion matrix as a labeled table
cm_table = pd.DataFrame(
    cm,
    index=["Actual Normal", "Actual Fraud"],
    columns=["Predicted Normal", "Predicted Fraud"]
)
print("\nConfusion Matrix Table:")
print(cm_table)

# Metrics as a table
metrics_table = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "False Positive Rate"],
    "Value": [accuracy, precision, recall, false_positive_rate]
})
print("\nMetrics Table:")
print(metrics_table.round(4).to_string(index=False))

# ------------------------------------------------------------
# 10. SHOW THE CONFUSION MATRIX AS A PICTURE
# ------------------------------------------------------------
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Fraud"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Fraud Detection Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")  # saves to your outputs folder
# ------------------------------------------------------------
# 11. LOG THIS RUN TO A CSV FILE
# ------------------------------------------------------------
# Each time you run the script, one new row is added to the log,
# so you can compare different thresholds later.
import os
from datetime import datetime

log_row = pd.DataFrame([{
    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Threshold": threshold,
    "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    "Precision": round(precision, 4),
    "Recall": round(recall, 4),
    "FPR": round(false_positive_rate, 6),
}])

log_path = "outputs/experiment_log.csv"
# Only write the column names if the file doesn't exist yet
log_row.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

print("\nExperiment log so far:")
print(pd.read_csv(log_path).to_string(index=False))
# ------------------------------------------------------------
# 12. ROC CURVE AND PRECISION-RECALL CURVE
# ------------------------------------------------------------
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

# ROC curve: false positive rate vs recall at EVERY possible threshold
fpr_curve, tpr_curve, _ = roc_curve(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)

# Precision-recall curve: precision vs recall at EVERY possible threshold
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)  # area under the PR curve

print(f"\nROC AUC: {roc_auc:.4f}")
print(f"PR AUC (average precision): {pr_auc:.4f}")

# --- ROC plot ---
plt.figure()
plt.plot(fpr_curve, tpr_curve, label=f"Random Forest (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guessing")
plt.scatter([false_positive_rate], [recall], color="red", zorder=5,
            label=f"Current threshold = {threshold}")
plt.xlabel("False Positive Rate")
plt.ylabel("Recall (True Positive Rate)")
plt.title("ROC Curve")
plt.legend()
plt.savefig("outputs/roc_curve.png")

# --- Precision-Recall plot ---
plt.figure()
plt.plot(rec_curve, prec_curve, label=f"Random Forest (AP = {pr_auc:.3f})")
plt.axhline(y_test.mean(), linestyle="--", color="gray", label="Random guessing")
plt.scatter([recall], [precision], color="red", zorder=5,
            label=f"Current threshold = {threshold}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.savefig("outputs/precision_recall_curve.png")
plt.show()