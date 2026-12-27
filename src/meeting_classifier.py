import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Applied_AI_Student_Pack" / "data" / "meetings"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def load_spans(filename):
    records = []
    path = DATA / filename

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            meeting = json.loads(line)
            for span in meeting["spans"]:
                text = span["text"].strip()
                label = span["label"]
                if text:
                    records.append((text, label))

    return records


def main():
    train = load_spans("train.jsonl")
    dev = load_spans("dev.jsonl")

    X_train = [text for text, _ in train]
    y_train = [label for _, label in train]
    X_dev = [text for text, _ in dev]
    y_dev = [label for _, label in dev]

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=50000,
        )),
        ("char", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            sublinear_tf=True,
            max_features=50000,
        )),
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])

    print("Training meeting span classifier...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_dev)
    labels = sorted(set(y_train) | set(y_dev))

    print("\nVAIDH MEETING SPAN CLASSIFICATION RESULTS")
    print("=" * 48)
    print(f"Training spans: {len(train)}")
    print(f"Development spans: {len(dev)}")
    print(f"Accuracy: {accuracy_score(y_dev, predictions):.4f}")
    print(f"Macro F1: {f1_score(y_dev, predictions, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1: {f1_score(y_dev, predictions, average='weighted', zero_division=0):.4f}")

    print("\nPer-class report:")
    print(classification_report(
        y_dev,
        predictions,
        labels=labels,
        zero_division=0,
    ))

    print("Confusion matrix (label order shown below):")
    print(labels)
    print(confusion_matrix(y_dev, predictions, labels=labels))

    output = ARTIFACTS / "meeting_span_classifier.joblib"
    joblib.dump(model, output)
    print(f"\nSaved model: {output}")


if __name__ == "__main__":
    main()
