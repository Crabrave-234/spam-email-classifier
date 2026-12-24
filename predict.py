"""Classify emails as SPAM or HAM using the trained model."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"


def explain_prediction(pipeline, text: str, top_k: int = 5) -> list[tuple[str, float]]:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    vec = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()
    nonzero_idx = vec.nonzero()[1]

    if len(nonzero_idx) == 0:
        return []

    if isinstance(clf, MultinomialNB):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    elif isinstance(clf, CalibratedClassifierCV):
        weights = np.mean([cc.estimator.coef_.ravel() for cc in clf.calibrated_classifiers_], axis=0)
    else:
        return []

    contributions = [
        (feature_names[i], float(vec[0, i] * weights[i]))
        for i in nonzero_idx
    ]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return contributions[:top_k]


def classify_text(pipeline, text: str) -> None:
    proba_spam = float(pipeline.predict_proba([text])[0, 1])
    is_spam = proba_spam >= 0.5
    label = "SPAM" if is_spam else "HAM"
    confidence = proba_spam if is_spam else 1.0 - proba_spam

    print(f"\nPrediction : {label} (confidence: {confidence:.1%}, spam_prob: {proba_spam:.1%})")
    factors = explain_prediction(pipeline, text)
    if factors:
        print("Top contributing terms:")
        for term, score in factors:
            direction = "spam" if score > 0 else "ham"
            print(f"  - {term:<20} ({direction}, impact={score:+.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether an email is spam or ham.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained model.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Email subject/body text to classify.")
    group.add_argument("--file", type=Path, help="Path to a text file containing the email.")
    group.add_argument("--interactive", action="store_true", help="Interactive classification mode.")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model not found at {args.model}. Run `python train.py` first."
        )

    pipeline = joblib.load(args.model)

    if args.text:
        classify_text(pipeline, args.text)
    elif args.file:
        classify_text(pipeline, args.file.read_text(encoding="utf-8"))
    elif args.interactive:
        print("Interactive Spam Email Classifier (type 'quit' to exit)")
        while True:
            try:
                user_input = input("\nEnter email text: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() == "quit":
                break
            classify_text(pipeline, user_input)


if __name__ == "__main__":
    main()
