from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

METRICS_PATH = ROOT / "models/final/final_chunked_test_metrics.json"

with open(METRICS_PATH, "r") as f:
    data = json.load(f)

saved = data["test_metrics_at_saved_threshold"]
thr05 = data["test_metrics_at_threshold_0_5"]
best = data["best_threshold_on_test_for_analysis_only"]

def savefig(name):
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

table_df = pd.DataFrame([
    {
        "Threshold": "Validation threshold 0.37",
        "Accuracy": saved["accuracy"],
        "Precision": saved["precision"],
        "Recall": saved["recall"],
        "F1-score": saved["f1"],
        "ROC-AUC": saved["roc_auc"],
        "Gini": saved["gini"],
    },
    {
        "Threshold": "Default threshold 0.50",
        "Accuracy": thr05["accuracy"],
        "Precision": thr05["precision"],
        "Recall": thr05["recall"],
        "F1-score": thr05["f1"],
        "ROC-AUC": thr05["roc_auc"],
        "Gini": thr05["gini"],
    },
    {
        "Threshold": "Best test threshold 0.36",
        "Accuracy": best["accuracy"],
        "Precision": best["precision"],
        "Recall": best["recall"],
        "F1-score": best["f1"],
        "ROC-AUC": best["roc_auc"],
        "Gini": best["gini"],
    }
])

table_df.to_csv(OUT / "final_threshold_metrics_table.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 2.6))
ax.axis("off")
display_df = table_df.copy()

for col in display_df.columns:
    if col != "Threshold":
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    loc="center",
    cellLoc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.5)
plt.title("Final Student Model Metrics at Different Thresholds")
savefig("final_threshold_metrics_table.png")

metrics_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "gini"]
values = [saved[m] for m in metrics_names]
labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Gini"]

plt.figure(figsize=(8, 4))
plt.bar(labels, values)
plt.title("Final Student Model Performance at Threshold 0.37")
plt.ylabel("Score")
plt.ylim(0, 1)

for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.3f}", ha="center")

savefig("final_student_metrics_bar.png")

compare_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Threshold 0.37": [saved["accuracy"], saved["precision"], saved["recall"], saved["f1"]],
    "Threshold 0.50": [thr05["accuracy"], thr05["precision"], thr05["recall"], thr05["f1"]],
})

x = range(len(compare_df))
width = 0.35

plt.figure(figsize=(8, 4))
plt.bar([i - width/2 for i in x], compare_df["Threshold 0.37"], width, label="Threshold 0.37")
plt.bar([i + width/2 for i in x], compare_df["Threshold 0.50"], width, label="Threshold 0.50")
plt.xticks(list(x), compare_df["Metric"])
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Threshold Comparison: 0.37 vs 0.50")
plt.legend()

savefig("threshold_comparison_037_vs_050.png")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.axis("off")

text = f"""
Final Chunked Student LegalBERT

Input column: {data["input_column"]}
Chunk size: {data["chunk_size"]}
Chunk stride: {data["chunk_stride"]}
Maximum chunks per document: {data["max_chunks_per_doc"]}
Pooling method: {data["pooling"]}

Decision threshold: {data["saved_validation_threshold"]:.2f}

Final test results:
Accuracy: {saved["accuracy"]:.4f}
Precision: {saved["precision"]:.4f}
Recall: {saved["recall"]:.4f}
F1-score: {saved["f1"]:.4f}
ROC-AUC: {saved["roc_auc"]:.4f}
Gini: {saved["gini"]:.4f}
"""

ax.text(0.05, 0.95, text, va="top", ha="left", fontsize=12)
plt.title("Final Model Configuration and Results")
savefig("final_model_summary_card.png")

print("Done. Open reports/figures/")
