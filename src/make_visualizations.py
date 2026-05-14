from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def find_first(paths):
    for p in paths:
        p = ROOT / p
        if p.exists():
            return p
    return None


def savefig(name):
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def normalize_label(x):
    x = str(x).strip().lower()
    if x in ["1", "1.0", "accepted", "accept", "allowed"]:
        return "Accepted"
    if x in ["0", "0.0", "rejected", "reject", "dismissed"]:
        return "Rejected"
    return "Other"



data_path = find_first([
    "raw/case_files_total.csv",
    "data/raw/case_files_total.csv",
    "case_files_total.csv",
])

df = None
if data_path:
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {data_path}")
    print("Columns:", list(df.columns))
else:
    print("Dataset file not found. Skipping dataset visualizations.")



if df is not None and "label" in df.columns:
    labels = df["label"].apply(normalize_label)
    labels = labels[labels.isin(["Accepted", "Rejected"])]

    counts = labels.value_counts().reindex(["Rejected", "Accepted"])

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.title("Class Distribution: Accepted vs Rejected")
    plt.xlabel("Class")
    plt.ylabel("Number of cases")
    plt.xticks(rotation=0)

    for i, v in enumerate(counts.values):
        plt.text(i, v, str(int(v)), ha="center", va="bottom")

    savefig("class_distribution.png")



if df is not None and "tokens" in df.columns:
    tokens = pd.to_numeric(df["tokens"], errors="coerce").dropna()

    tokens_plot = tokens[tokens <= tokens.quantile(0.99)]

    plt.figure(figsize=(7, 4))
    plt.hist(tokens_plot, bins=50)
    plt.title("Distribution of Judgment Lengths by Tokens")
    plt.xlabel("Number of tokens")
    plt.ylabel("Number of cases")
    savefig("token_length_distribution.png")



if df is not None and "sentences" in df.columns:
    sentences = pd.to_numeric(df["sentences"], errors="coerce").dropna()
    sentences_plot = sentences[sentences <= sentences.quantile(0.99)]

    plt.figure(figsize=(7, 4))
    plt.hist(sentences_plot, bins=50)
    plt.title("Distribution of Judgment Lengths by Sentences")
    plt.xlabel("Number of sentences")
    plt.ylabel("Number of cases")
    savefig("sentence_length_distribution.png")



metrics = pd.DataFrame([
    {
        "Model": "Baseline",
        "Input": "judgement_masked",
        "Accuracy": "-",
        "Precision": "-",
        "Recall": "-",
        "F1-score": "0.7460",
        "ROC-AUC": "0.8371",
        "Gini": "-",
        "Role": "classical comparison"
    },
    {
        "Model": "Teacher LegalBERT",
        "Input": "proof_sentence_masked",
        "Accuracy": "0.7970",
        "Precision": "-",
        "Recall": "-",
        "F1-score": "0.7706",
        "ROC-AUC": "0.9027",
        "Gini": "0.8054",
        "Role": "knowledge source"
    },
    {
        "Model": "Final Student LegalBERT",
        "Input": "judgement chunks",
        "Accuracy": "0.7285",
        "Precision": "0.6757",
        "Recall": "0.8085",
        "F1-score": "0.7361",
        "ROC-AUC": "0.8329",
        "Gini": "0.6659",
        "Role": "deployed model"
    },
])

metrics.to_csv(OUT / "model_metrics_table.csv", index=False)

fig, ax = plt.subplots(figsize=(13, 2.8))
ax.axis("off")
table = ax.table(
    cellText=metrics.values,
    colLabels=metrics.columns,
    loc="center",
    cellLoc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.6)
plt.title("Model Performance Comparison")
savefig("model_metrics_table.png")



prediction_candidates = []
for pattern in ["*pred*.csv", "*prediction*.csv", "*prob*.csv"]:
    prediction_candidates.extend(ROOT.rglob(pattern))

prediction_file = None
for p in prediction_candidates:
    if "site-packages" not in str(p) and ".venv" not in str(p):
        prediction_file = p
        break

def to_binary_series(s):
    return s.apply(lambda x: 1 if normalize_label(x) == "Accepted" else 0 if normalize_label(x) == "Rejected" else np.nan)

if prediction_file and SKLEARN_AVAILABLE:
    print(f"Prediction file found: {prediction_file}")
    pred_df = pd.read_csv(prediction_file)
    lower_cols = {c.lower(): c for c in pred_df.columns}

    y_true_col = None
    for c in ["y_true", "true_label", "label", "labels", "target"]:
        if c in lower_cols:
            y_true_col = lower_cols[c]
            break

    y_pred_col = None
    for c in ["y_pred", "prediction", "pred_label", "pred", "final_prediction"]:
        if c in lower_cols:
            y_pred_col = lower_cols[c]
            break

    prob_col = None
    for c in ["prob_accepted", "probability_accepted", "p_accepted", "proba_1", "prob", "score"]:
        if c in lower_cols:
            prob_col = lower_cols[c]
            break

    if y_true_col and (y_pred_col or prob_col):
        y_true = to_binary_series(pred_df[y_true_col])

        if prob_col:
            y_prob = pd.to_numeric(pred_df[prob_col], errors="coerce")
            y_pred = (y_prob >= 0.37).astype(float)
        else:
            y_prob = None
            y_pred = to_binary_series(pred_df[y_pred_col])

        valid = y_true.notna() & y_pred.notna()
        if prob_col:
            valid = valid & y_prob.notna()

        y_true = y_true[valid].astype(int)
        y_pred = y_pred[valid].astype(int)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Rejected", "Accepted"]
        )
        disp.plot(values_format="d")
        plt.title("Confusion Matrix: Final Student Model")
        savefig("confusion_matrix.png")

        # ROC curve
        if prob_col:
            y_prob = y_prob[valid]
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--")
            plt.title("ROC Curve: Final Student Model")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend(loc="lower right")
            savefig("roc_curve.png")
        else:
            print("Probability column not found. ROC curve skipped.")
    else:
        print("Prediction file found, but required columns were not detected.")
        print("Columns:", list(pred_df.columns))
else:
    print("No prediction CSV found. Confusion matrix and ROC curve were skipped.")
    print("To create them, you need y_true, y_pred, and probability_accepted.")



fig, ax = plt.subplots(figsize=(8, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis("off")

boxes = [
    ("User input\nfull judgment text", 5, 13),
    ("Web interface\nindex.html", 5, 11.7),
    ("FastAPI backend\n/api/predict, /api/explain", 5, 10.4),
    ("Text preprocessing\nmasked text", 5, 9.1),
    ("Chunking module\n256 tokens, stride 224", 5, 7.8),
    ("Student LegalBERT\nchunk-level prediction", 5, 6.5),
    ("Max pooling\nfinal document probability", 5, 5.2),
    ("Safety layer\nconfidence + margin check", 5, 3.9),
    ("LIME explanation\nimportant words", 5, 2.6),
    ("Legal pattern layer\noutcome patterns", 5, 1.3),
    ("Final output\nprediction + explanation", 5, 0.0),
]

box_w, box_h = 5.4, 0.8

for text, x, y in boxes:
    rect = plt.Rectangle(
        (x - box_w / 2, y - box_h / 2),
        box_w,
        box_h,
        fill=False,
        linewidth=1.5
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=9)

for i in range(len(boxes) - 1):
    _, x1, y1 = boxes[i]
    _, x2, y2 = boxes[i + 1]
    ax.annotate(
        "",
        xy=(x2, y2 + box_h / 2),
        xytext=(x1, y1 - box_h / 2),
        arrowprops=dict(arrowstyle="->", linewidth=1.2)
    )

plt.title("System Architecture: Legal Judgment Prediction Pipeline")
savefig("architecture_diagram.png")



lime_example = pd.DataFrame({
    "word": [
        "aside",
        "set",
        "high",
        "allowed",
        "remitted",
        "accordance",
        "consideration",
        "matter",
        "appeal"
    ],
    "weight": [
        0.1417,
        0.0467,
        0.0353,
        0.0337,
        0.0324,
        0.0207,
        0.0102,
        -0.0291,
        -0.0225
    ]
})

lime_example = lime_example.sort_values("weight")

plt.figure(figsize=(7, 4.5))
plt.barh(lime_example["word"], lime_example["weight"])
plt.axvline(0, linewidth=1)
plt.title("Example LIME Explanation")
plt.xlabel("LIME weight")
plt.ylabel("Word")
savefig("lime_example.png")


print("\nDone. Check reports/figures/")
PYcat > src/make_visualizations.py <<'PY'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def find_first(paths):
    for p in paths:
        p = ROOT / p
        if p.exists():
            return p
    return None


def savefig(name):
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def normalize_label(x):
    x = str(x).strip().lower()
    if x in ["1", "1.0", "accepted", "accept", "allowed"]:
        return "Accepted"
    if x in ["0", "0.0", "rejected", "reject", "dismissed"]:
        return "Rejected"
    return "Other"



data_path = find_first([
    "raw/case_files_total.csv",
    "data/raw/case_files_total.csv",
    "case_files_total.csv",
])

df = None
if data_path:
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {data_path}")
    print("Columns:", list(df.columns))
else:
    print("Dataset file not found. Skipping dataset visualizations.")



if df is not None and "label" in df.columns:
    labels = df["label"].apply(normalize_label)
    labels = labels[labels.isin(["Accepted", "Rejected"])]

    counts = labels.value_counts().reindex(["Rejected", "Accepted"])

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.title("Class Distribution: Accepted vs Rejected")
    plt.xlabel("Class")
    plt.ylabel("Number of cases")
    plt.xticks(rotation=0)

    for i, v in enumerate(counts.values):
        plt.text(i, v, str(int(v)), ha="center", va="bottom")

    savefig("class_distribution.png")


if df is not None and "tokens" in df.columns:
    tokens = pd.to_numeric(df["tokens"], errors="coerce").dropna()

    # remove extreme outliers for better readability
    tokens_plot = tokens[tokens <= tokens.quantile(0.99)]

    plt.figure(figsize=(7, 4))
    plt.hist(tokens_plot, bins=50)
    plt.title("Distribution of Judgment Lengths by Tokens")
    plt.xlabel("Number of tokens")
    plt.ylabel("Number of cases")
    savefig("token_length_distribution.png")



if df is not None and "sentences" in df.columns:
    sentences = pd.to_numeric(df["sentences"], errors="coerce").dropna()
    sentences_plot = sentences[sentences <= sentences.quantile(0.99)]

    plt.figure(figsize=(7, 4))
    plt.hist(sentences_plot, bins=50)
    plt.title("Distribution of Judgment Lengths by Sentences")
    plt.xlabel("Number of sentences")
    plt.ylabel("Number of cases")
    savefig("sentence_length_distribution.png")


metrics = pd.DataFrame([
    {
        "Model": "Baseline",
        "Input": "judgement_masked",
        "Accuracy": "-",
        "Precision": "-",
        "Recall": "-",
        "F1-score": "0.7460",
        "ROC-AUC": "0.8371",
        "Gini": "-",
        "Role": "classical comparison"
    },
    {
        "Model": "Teacher LegalBERT",
        "Input": "proof_sentence_masked",
        "Accuracy": "0.7970",
        "Precision": "-",
        "Recall": "-",
        "F1-score": "0.7706",
        "ROC-AUC": "0.9027",
        "Gini": "0.8054",
        "Role": "knowledge source"
    },
    {
        "Model": "Final Student LegalBERT",
        "Input": "judgement chunks",
        "Accuracy": "0.7285",
        "Precision": "0.6757",
        "Recall": "0.8085",
        "F1-score": "0.7361",
        "ROC-AUC": "0.8329",
        "Gini": "0.6659",
        "Role": "deployed model"
    },
])

metrics.to_csv(OUT / "model_metrics_table.csv", index=False)

fig, ax = plt.subplots(figsize=(13, 2.8))
ax.axis("off")
table = ax.table(
    cellText=metrics.values,
    colLabels=metrics.columns,
    loc="center",
    cellLoc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.6)
plt.title("Model Performance Comparison")
savefig("model_metrics_table.png")



prediction_candidates = []
for pattern in ["*pred*.csv", "*prediction*.csv", "*prob*.csv"]:
    prediction_candidates.extend(ROOT.rglob(pattern))

prediction_file = None
for p in prediction_candidates:
    if "site-packages" not in str(p) and ".venv" not in str(p):
        prediction_file = p
        break

def to_binary_series(s):
    return s.apply(lambda x: 1 if normalize_label(x) == "Accepted" else 0 if normalize_label(x) == "Rejected" else np.nan)

if prediction_file and SKLEARN_AVAILABLE:
    print(f"Prediction file found: {prediction_file}")
    pred_df = pd.read_csv(prediction_file)
    lower_cols = {c.lower(): c for c in pred_df.columns}

    y_true_col = None
    for c in ["y_true", "true_label", "label", "labels", "target"]:
        if c in lower_cols:
            y_true_col = lower_cols[c]
            break

    y_pred_col = None
    for c in ["y_pred", "prediction", "pred_label", "pred", "final_prediction"]:
        if c in lower_cols:
            y_pred_col = lower_cols[c]
            break

    prob_col = None
    for c in ["prob_accepted", "probability_accepted", "p_accepted", "proba_1", "prob", "score"]:
        if c in lower_cols:
            prob_col = lower_cols[c]
            break

    if y_true_col and (y_pred_col or prob_col):
        y_true = to_binary_series(pred_df[y_true_col])

        if prob_col:
            y_prob = pd.to_numeric(pred_df[prob_col], errors="coerce")
            y_pred = (y_prob >= 0.37).astype(float)
        else:
            y_prob = None
            y_pred = to_binary_series(pred_df[y_pred_col])

        valid = y_true.notna() & y_pred.notna()
        if prob_col:
            valid = valid & y_prob.notna()

        y_true = y_true[valid].astype(int)
        y_pred = y_pred[valid].astype(int)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Rejected", "Accepted"]
        )
        disp.plot(values_format="d")
        plt.title("Confusion Matrix: Final Student Model")
        savefig("confusion_matrix.png")

        # ROC curve
        if prob_col:
            y_prob = y_prob[valid]
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--")
            plt.title("ROC Curve: Final Student Model")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend(loc="lower right")
            savefig("roc_curve.png")
        else:
            print("Probability column not found. ROC curve skipped.")
    else:
        print("Prediction file found, but required columns were not detected.")
        print("Columns:", list(pred_df.columns))
else:
    print("No prediction CSV found. Confusion matrix and ROC curve were skipped.")
    print("To create them, you need y_true, y_pred, and probability_accepted.")


fig, ax = plt.subplots(figsize=(8, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis("off")

boxes = [
    ("User input\nfull judgment text", 5, 13),
    ("Web interface\nindex.html", 5, 11.7),
    ("FastAPI backend\n/api/predict, /api/explain", 5, 10.4),
    ("Text preprocessing\nmasked text", 5, 9.1),
    ("Chunking module\n256 tokens, stride 224", 5, 7.8),
    ("Student LegalBERT\nchunk-level prediction", 5, 6.5),
    ("Max pooling\nfinal document probability", 5, 5.2),
    ("Safety layer\nconfidence + margin check", 5, 3.9),
    ("LIME explanation\nimportant words", 5, 2.6),
    ("Legal pattern layer\noutcome patterns", 5, 1.3),
    ("Final output\nprediction + explanation", 5, 0.0),
]

box_w, box_h = 5.4, 0.8

for text, x, y in boxes:
    rect = plt.Rectangle(
        (x - box_w / 2, y - box_h / 2),
        box_w,
        box_h,
        fill=False,
        linewidth=1.5
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=9)

for i in range(len(boxes) - 1):
    _, x1, y1 = boxes[i]
    _, x2, y2 = boxes[i + 1]
    ax.annotate(
        "",
        xy=(x2, y2 + box_h / 2),
        xytext=(x1, y1 - box_h / 2),
        arrowprops=dict(arrowstyle="->", linewidth=1.2)
    )

plt.title("System Architecture: Legal Judgment Prediction Pipeline")
savefig("architecture_diagram.png")



lime_example = pd.DataFrame({
    "word": [
        "aside",
        "set",
        "high",
        "allowed",
        "remitted",
        "accordance",
        "consideration",
        "matter",
        "appeal"
    ],
    "weight": [
        0.1417,
        0.0467,
        0.0353,
        0.0337,
        0.0324,
        0.0207,
        0.0102,
        -0.0291,
        -0.0225
    ]
})

lime_example = lime_example.sort_values("weight")

plt.figure(figsize=(7, 4.5))
plt.barh(lime_example["word"], lime_example["weight"])
plt.axvline(0, linewidth=1)
plt.title("Example LIME Explanation")
plt.xlabel("LIME weight")
plt.ylabel("Word")
savefig("lime_example.png")


print("\nDone. Check reports/figures/")
