from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

METRICS_PATH = ROOT / "models/final/final_chunked_test_metrics.json"

with open(METRICS_PATH, "r") as f:
    data = json.load(f)

metrics = data["test_metrics_at_saved_threshold"]

def savefig(name):
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


df = pd.DataFrame([
    {
        "Model": "Final Chunked Student LegalBERT",
        "Threshold": "0.37",
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-score": metrics["f1"],
        "ROC-AUC": metrics["roc_auc"],
        "Gini": metrics["gini"],
    }
])

df.to_csv(OUT / "final_metrics_table.csv", index=False)

display_df = df.copy()
for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Gini"]:
    display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

fig, ax = plt.subplots(figsize=(12, 2.2))
ax.axis("off")
table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    loc="center",
    cellLoc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.6)
plt.title("Final Model Performance Metrics")
savefig("final_metrics_table.png")


names = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Gini"]
values = [
    metrics["accuracy"],
    metrics["precision"],
    metrics["recall"],
    metrics["f1"],
    metrics["roc_auc"],
    metrics["gini"]
]

plt.figure(figsize=(8, 4))
plt.bar(names, values)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Final Student Model Performance at Threshold 0.37")

for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.3f}", ha="center")

savefig("final_metrics_bar.png")



true_rejected = 2251
true_accepted = 1984

recall = metrics["recall"]
precision = metrics["precision"]

TP = round(recall * true_accepted)
FN = true_accepted - TP

predicted_accepted = round(TP / precision)
FP = predicted_accepted - TP

TN = true_rejected - FP

cm = np.array([
    [TN, FP],
    [FN, TP]
])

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
savefig("confusion_matrix_final_student.png")


fig, ax = plt.subplots(figsize=(7, 3.5))
ax.axis("off")

text = f"""
ROC-AUC = {metrics["roc_auc"]:.4f}

Interpretation:
The model has a good ability to distinguish
Accepted and Rejected cases.

Note:
A full ROC curve requires saved probability scores
for every test case.
"""

ax.text(0.05, 0.8, text, fontsize=13, va="top")
plt.title("ROC-AUC Summary")
savefig("roc_auc_summary_card.png")

print("\nDone. Open reports/figures/")
print("Confusion matrix values:")
print("TN:", TN, "FP:", FP)
print("FN:", FN, "TP:", TP)
