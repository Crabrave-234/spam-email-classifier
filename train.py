"""Train and compare Naive Bayes and SVM models for spam email classification."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data.generate_dataset import generate_emails

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "emails.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        print(f"Dataset not found at {data_path}; generating synthetic dataset...")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_emails()
        df.to_csv(data_path, index=False)
        return df
    return pd.read_csv(data_path)


def prepare_text(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if "subject" in df.columns and "body" in df.columns:
        text = df["subject"].fillna("") + " " + df["body"].fillna("")
    elif "text" in df.columns:
        text = df["text"].fillna("")
    elif "message" in df.columns:
        text = df["message"].fillna("")
    else:
        raise ValueError("Dataset must contain ('subject', 'body'), 'text', or 'message' column.")

    label_col = "label" if "label" in df.columns else "target"
    labels = df[label_col].astype(str).str.strip().str.lower()
    y = labels.map({"spam": 1, "ham": 0, "1": 1, "0": 0})
    if y.isna().any():
        raise ValueError(f"Unrecognized labels found: {labels[y.isna()].unique().tolist()}")
    return text.str.strip(), y.astype(int)


def build_models() -> dict[str, Pipeline]:
    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=8000,
            sublinear_tf=True,
        )

    return {
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "Linear SVM (Calibrated)": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=5)),
            ]
        ),
    }


def extract_top_terms(pipeline: Pipeline, model_name: str, top_n: int = 12) -> tuple[list[str], list[str]]:
    tfidf: TfidfVectorizer = pipeline.named_steps["tfidf"]
    features = np.array(tfidf.get_feature_names_out())
    clf = pipeline.named_steps["clf"]

    if isinstance(clf, MultinomialNB):
        # Difference in log-probabilities highlights discriminative terms
        scores = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    elif isinstance(clf, CalibratedClassifierCV):
        coefs = np.mean([cc.estimator.coef_.ravel() for cc in clf.calibrated_classifiers_], axis=0)
        scores = coefs
    else:
        return [], []

    top_spam_idx = np.argsort(scores)[-top_n:][::-1]
    top_ham_idx = np.argsort(scores)[:top_n]
    return features[top_spam_idx].tolist(), features[top_ham_idx].tolist()


def plot_evaluation(results: dict, y_test: pd.Series, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Confusion matrices
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.8))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test,
            res["y_pred"],
            display_labels=["Ham", "Spam"],
            cmap="Blues",
            ax=ax,
            colorbar=False,
        )
        disp.ax_.set_title(f"{name}\nF1: {res['f1']:.3f} | Acc: {res['accuracy']:.3f}")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # ROC curve comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {res['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Spam Classifier ROC Curve Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(reports_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spam Email Classifier models.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to CSV email dataset.")
    args = parser.parse_args()

    df = load_dataset(args.data)
    X, y = prepare_text(df)
    print(f"Loaded {len(df)} emails | Spam: {int(y.sum())} | Ham: {int((y == 0).sum())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models()
    results = {}

    for name, pipeline in models.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }
        top_spam, top_ham = extract_top_terms(pipeline, name)

        results[name] = {
            **metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "pipeline": pipeline,
            "top_spam_terms": top_spam,
            "top_ham_terms": top_ham,
        }

        print(f"\n=== {name} ===")
        print(f"5-Fold CV F1: {metrics['cv_f1_mean']:.4f} +/- {metrics['cv_f1_std']:.4f}")
        print(
            f"Test Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} "
            f"| Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
        print("Top spam indicators:", ", ".join(top_spam))
        print("Top ham indicators: ", ", ".join(top_ham))

    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["roc_auc"]))
    best_model = results[best_name]["pipeline"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "spam_classifier.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": {
            name: {
                k: v
                for k, v in res.items()
                if k not in {"y_pred", "y_proba", "pipeline"}
            }
            for name, res in results.items()
        },
    }
    meta_path = MODELS_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))

    plot_evaluation(results, y_test, REPORTS_DIR)

    print(f"\nSaved best model ({best_name}) -> {model_path}")
    print(f"Saved metadata -> {meta_path}")
    print(f"Saved evaluation plots -> {REPORTS_DIR}")


if __name__ == "__main__":
    main()
