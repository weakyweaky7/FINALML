# Legal Case Outcome Prediction

This project is an NLP system for predicting the outcome of a legal case from the full judgment text.

The task is binary classification:

- `0` — Rejected
- `1` — Accepted

I started with a classical TF-IDF baseline and then built a Teacher–Student setup based on LegalBERT. The final Student model works with full court judgments, which are split into smaller chunks because most legal documents are much longer than the normal BERT input limit.

The project also includes LIME explanations, a small legal pattern layer, uncertainty checks, a FastAPI backend, and a simple web interface.

> This project is an experimental decision-support system. It is not intended to replace lawyers, judges, or other legal experts.

---

## Problem

Court judgments are usually long and difficult to analyze quickly. They contain case details, procedural history, legal reasoning, and the final decision.

Reading the whole document may be necessary to understand:

- whether an appeal or petition was accepted or rejected;
- which parts of the judgment were important;
- how confident a prediction is;
- what legal language influenced the result.

The goal of this project was to build a system that predicts the possible case outcome and also gives some explanation instead of returning only a class label.

---

## What I implemented

The project includes:

- text cleaning and preprocessing;
- binary label preparation;
- masking of direct outcome words;
- TF-IDF with Logistic Regression as a baseline;
- Teacher LegalBERT trained on proof sentences;
- Student LegalBERT trained on full judgments;
- Knowledge Distillation;
- chunk-based processing for long documents;
- threshold tuning;
- LIME explanations;
- legal outcome pattern matching;
- confidence and uncertainty checks;
- FastAPI backend;
- simple web interface.

---

## Dataset

I used the **Jud-IPL Indian Legal Judgement Prediction Dataset**.

The original dataset contains more than 42,000 Supreme Court of India case documents. The main file used in the project was `case_files_total.csv`. :contentReference[oaicite:2]{index=2}

Main columns:

| Column | Description |
|---|---|
| `judgement` | Full judgment text |
| `label` | Final case outcome |
| `proof_sentence` | A short sentence connected with the outcome |
| `case_category` | General case category |
| `case_type` | Type of petition or legal procedure |
| `case_info` | Case metadata |
| `tokens` | Number of tokens |
| `sentences` | Number of sentences |

The original labels included:

- Accepted
- Rejected
- Undetermined

For this project, I removed the Undetermined cases and used Accepted and Rejected as the two target classes.

The full judgment was used as input for the Student model. The shorter `proof_sentence` field was used for the Teacher model because it usually contains a more concentrated legal reasoning signal.

The dataset itself is not included in the repository.

---

## Data preprocessing

The main preprocessing steps were:

1. checking missing values and duplicates;
2. removing or filling empty text fields;
3. removing Undetermined cases;
4. converting labels into binary format;
5. cleaning judgment text;
6. masking direct outcome expressions;
7. creating masked judgment and proof-sentence columns;
8. analyzing document length;
9. splitting the data into training, validation, and test sets.

### Outcome-word masking

A major issue in this dataset is possible target leakage.

Some judgments contain direct phrases such as:

```text
The appeal is allowed.
The petition is dismissed.
The judgment is set aside.
```

A model can learn these direct answer words without understanding the rest of the judgment.

To reduce this problem, words such as `allowed`, `dismissed`, `granted`, and `rejected` were replaced with:

```text
[OUTCOME_WORD]
```

Example:

```text
Original:
The appeal is allowed and the judgment is set aside.

Masked:
The appeal is [OUTCOME_WORD] and the judgment is [OUTCOME_WORD].
```

This does not remove every possible source of leakage, but it makes the prediction task more realistic.

---

## Models

### 1. TF-IDF + Logistic Regression

The first model was a classical NLP baseline:

- TF-IDF vectorization;
- Logistic Regression classifier.

I used it as a reference point because it is simple, fast, and easy to interpret.

Even though TF-IDF does not understand context, it performed reasonably well and showed that the text contains useful predictive patterns.

### 2. Teacher LegalBERT

The Teacher model was trained on masked proof sentences.

Proof sentences are much shorter than full judgments and usually contain the most relevant reasoning connected with the final outcome.

The Teacher model was not used as the final production model. Its main role was to generate soft probabilities for the Student during Knowledge Distillation.

### 3. Student LegalBERT

The Student model was trained on chunks from the full masked judgment text.

It learned from two sources:

- the real class label;
- the Teacher model's soft prediction.

The combined loss was:

```text
loss = alpha * hard_loss + (1 - alpha) * soft_loss
```

For the final setup:

```text
alpha = 0.9
```

The main reason for using Knowledge Distillation was to transfer some of the concentrated reasoning learned by the Teacher into a model that works with full legal documents.

---

## Processing long judgments

Most court judgments are too long to send directly into BERT.

Using only the first 256 or 512 tokens is also not a good solution because the beginning of a judgment may contain mostly:

- court name;
- case number;
- dates;
- names of parties;
- procedural details.

Important reasoning may appear much later in the document.

Because of this, I split every judgment into overlapping chunks.

Final chunking setup:

```text
Chunk size: 256 tokens
Stride: 224 tokens
Maximum chunks per document: 3
Pooling: max pooling
```

Each chunk receives its own prediction probability.

The final document probability is calculated as:

```text
final probability = maximum chunk probability
```

This also makes it possible to identify the chunk that had the strongest influence on the final result.

---

## System pipeline

```text
Full judgment text
        |
        v
Web interface
        |
        v
FastAPI backend
        |
        v
Text preprocessing and masking
        |
        v
Chunking
256 tokens, stride 224
        |
        v
Student LegalBERT
chunk-level probabilities
        |
        v
Max pooling
final document probability
        |
        v
Confidence and margin check
        |
        v
LIME explanation
        |
        v
Legal pattern matching
        |
        v
Prediction and explanation
```

The web interface sends the judgment to the FastAPI backend through prediction and explanation endpoints. The backend applies the same preprocessing and chunking logic used during evaluation. :contentReference[oaicite:3]{index=3}

---

## Prediction output

For each judgment, the system can return:

- final prediction: Accepted or Rejected;
- probability of both classes;
- confidence score;
- probability margin;
- risk or uncertainty level;
- most influential chunk;
- supporting LIME words;
- opposing LIME words;
- related legal outcome patterns;
- short human-readable explanation.

When the probability is close to the decision threshold, the system can mark the result as uncertain instead of presenting it as a confident answer.

---

## Explainability

### LIME

LIME is applied to the most influential chunk rather than to the whole judgment.

It shows which words increased or decreased the prediction probability.

For example, words connected with expressions such as:

- judgment set aside;
- appeal allowed;
- case remitted;
- matter reconsidered;

may influence the prediction toward the Accepted class.

LIME only explains the local behavior of the model for one prediction. It does not prove that the identified words are legally correct reasons for the outcome.

### Legal pattern layer

I also created a small manually prepared legal pattern dictionary.

The pattern layer tries to connect influential words with common legal outcome expressions. It is rule-based and is used only to make the final explanation easier to read.

It does not replace legal reasoning and does not affect the original court decision.

---

## Results

Three main approaches were compared:

| Model | Input | Accuracy | ROC-AUC |
|---|---|---:|---:|
| TF-IDF + Logistic Regression | Judgment text | 0.749 | 0.822 |
| Teacher LegalBERT | Masked proof sentence | 0.797 | 0.903 |
| Chunked Student LegalBERT | Full masked judgment | 0.728 | 0.833 |

The Teacher model achieved the best metrics because the proof sentences contain a much stronger and shorter outcome signal.

However, the Student model is more practical for the actual system because it works with the full judgment and does not require a manually selected proof sentence during inference.

### Final Student model

The final threshold was set to:

```text
0.37
```

Final validation metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.7285 |
| Precision | 0.6757 |
| Recall | 0.8085 |
| F1-score | 0.7361 |
| ROC-AUC | 0.8329 |
| Gini | 0.6659 |

Threshold comparison:

| Threshold | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| 0.37 | 0.7285 | 0.6757 | **0.8085** | **0.7361** |
| 0.50 | **0.7485** | **0.7338** | 0.7268 | 0.7303 |

I selected `0.37` because it provided a better balance for the final system and increased recall compared with the default threshold.

The lower threshold detects more Accepted cases, although it also produces more false positives.

---

## Project structure

```text
legal-case-outcome-prediction/
├── api/
│   └── main.py
├── app/
├── data/
├── legal_dict/
│   └── legal_norms.csv
├── models/
│   ├── baseline_tfidf_logreg.joblib
│   ├── best_student_chunked_judgment.pt
│   ├── best_student_proof_alpha08.pt
│   ├── baseline_metrics.json
│   ├── student_metrics.json
│   └── chunked_threshold.json
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── explain_lime.py
│   ├── legal_layer.py
│   ├── final_explain.py
│   └── evaluate_chunked_judgment.py
├── static/
│   └── index.html
├── .gitattributes
├── .gitignore
├── demo_judgment.txt
├── README.md
└── requirements.txt
```

Main components:

- `api/main.py` — FastAPI backend
- `static/index.html` — simple frontend
- `src/explain_lime.py` — LIME explanation logic
- `src/legal_layer.py` — legal pattern matching
- `src/final_explain.py` — final explanation builder
- `src/evaluate_chunked_judgment.py` — chunked model evaluation
- `legal_dict/legal_norms.csv` — manually prepared legal patterns
- `models/` — trained models, thresholds, and metrics
- `demo_judgment.txt` — sample text for testing the system

---

## Installation

Clone the repository:

```bash
git clone https://github.com/weakyweaky7/legal-case-outcome-prediction.git
cd legal-case-outcome-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the project

Start the FastAPI server:

```bash
uvicorn api.main:app --reload
```

After the server starts, open the local application address shown in the terminal.

A sample legal text is available in:

```text
demo_judgment.txt
```

API documentation should be available at:

```text
http://127.0.0.1:8000/docs
```

---

## Tech stack

- Python
- pandas
- NumPy
- scikit-learn
- PyTorch
- Transformers
- BERT / LegalBERT
- LIME
- FastAPI
- Uvicorn
- HTML
- CSS
- JavaScript

---

## Limitations

- The dataset contains judgments from the Supreme Court of India, so the model should not be assumed to work for other legal systems.
- Proof sentences contain a strong outcome signal, which explains why the Teacher performs better than the Student.
- Masking reduces direct leakage but cannot guarantee that all indirect outcome clues are removed.
- Only a limited number of chunks are used for each judgment.
- Max pooling may focus too strongly on one chunk and ignore useful information from the rest of the document.
- LIME explanations show model behavior, not legally valid reasoning.
- The legal pattern dictionary is manually prepared and currently limited.
- Probability scores are not equivalent to legal certainty.
- The system has not been evaluated for real legal practice.

---

## What I would improve next

- process more chunks from each judgment;
- compare max, mean, and attention-based pooling;
- use models designed specifically for long documents;
- add probability calibration;
- improve the legal pattern dictionary;
- add SHAP or Integrated Gradients for comparison;
- test the model on data from another time period;
- add stronger uncertainty estimation;
- improve the web interface;
- add automated tests and a more production-ready deployment setup.

---

## Conclusion

This project showed that legal case outcome prediction is possible, but working with full legal judgments is much harder than working with short proof sentences.

The Teacher model achieved the strongest result, while the Student model was more realistic for actual inference because it processes the full judgment.

The final system combines prediction, long-document processing, Knowledge Distillation, explainability, legal pattern matching, and uncertainty checks in one prototype.

It should be treated only as a research and decision-support project, not as a source of legal advice.
