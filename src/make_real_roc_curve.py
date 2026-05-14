from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "reports/final_student_test_predictions.csv")

y_true = df["y_true"].astype(int)
y_prob = df["prob_accepted"].astype(float)

if "y_pred" in df.columns:
    y_pred = df["y_pred"].astype(int)
else:
    y_pred = (y_prob >= 0.37).astype(int)

fpr, tpr, thresholds = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Final Student Model")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "roc_curve_final_student.png", dpi=200, bbox_inches="tight")
plt.close()

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm)

ax.set_title("Confusion Matrix: Final Student Model")
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Rejected", "Accepted"])
ax.set_yticklabels(["Rejected", "Accepted"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)

plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix_from_predictions.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved real ROC curve and confusion matrix.")
