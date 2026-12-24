# Spam Email Classifier

A machine learning project that detects and filters spam emails from email subject and body content using **TF-IDF vectorization**, **Multinomial Naive Bayes**, and **Linear Support Vector Machines (SVM)**.

## Structure

- `data/generate_dataset.py` — Generates a synthetic labeled email dataset (`data/emails.csv`)
- `train.py` — Trains, cross-validates, compares Naive Bayes and SVM models, saves the best pipeline and evaluation plots
- `predict.py` — CLI for classifying single emails, text files, or running interactively with term-level explanations
- `models/` — Saved trained model (`spam_classifier.joblib`) and metrics (`metadata.json`)
- `reports/` — Confusion matrices and ROC curve comparison plots

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Generate data and train both models:

```bash
python data/generate_dataset.py
python train.py
```

You can also train on your own CSV dataset (with `label` and `subject`/`body`, or `text`/`message` columns):

```bash
python train.py --data path/to/emails.csv
```

Classify emails:

```bash
python predict.py --text "URGENT: You won a $10,000 gift card! Click here to claim now."
python predict.py --text "Hi Alex, attached are the meeting notes from Tuesday's sprint sync."
python predict.py --file sample_email.txt
python predict.py --interactive
```
