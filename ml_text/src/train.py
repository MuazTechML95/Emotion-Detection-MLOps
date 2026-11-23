"""Train the emotion classifier.

Faithful to the original notebook (v1):
TF-IDF (sublinear_tf, english stop words, 1500 features),
RandomOverSampler, 80/20 split, random_state 42,
ExtraTrees (default) or RandomForest.

Usage:
    python -m src.train
    python -m src.train --model-type random_forest --max-rows 2000
    python -m src.train --no-mlflow

Outputs (in --model-dir, default models/):
    model.pkl, vectorizer.pkl, label_encoder.pkl,
    metrics.json, classification_report.txt
If mlflow is installed and --no-mlflow is not given, the run is also
logged to MLflow (params, metrics, artifacts).
"""

import argparse
import json
import os
import sys
from collections import Counter

import joblib
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import clean_text  # noqa: E402

MODELS = {
    "extra_trees": ExtraTreesClassifier,
    "random_forest": RandomForestClassifier,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train emotion classifier")
    parser.add_argument("--data", default="data/emotion.csv")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model-type", choices=sorted(MODELS), default="extra_trees")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=1500)
    parser.add_argument("--max-rows", type=int, default=0,
                        help="0 = full data; >0 = first N rows (CI smoke test)")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if args.max_rows:
        df = df.head(args.max_rows)
    df = df.drop(columns=[c for c in ["tweet_id"] if c in df.columns])
    df = df.dropna(subset=["content", "sentiment"])
    df["content"] = df["content"].astype(str).apply(clean_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["sentiment"])
    classes = list(label_encoder.classes_)

    vectorizer = TfidfVectorizer(
        sublinear_tf=True, stop_words="english", max_features=args.max_features
    )
    features = vectorizer.fit_transform(df["content"].values)

    sampler = RandomOverSampler(random_state=args.seed)
    x_resampled, y_resampled = sampler.fit_resample(features, y)

    x_train, x_test, y_train, y_test = train_test_split(
        x_resampled, y_resampled, test_size=args.test_size, random_state=args.seed
    )

    model = MODELS[args.model_type]()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, target_names=classes, zero_division=0
    )

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(args.model_dir, "vectorizer.pkl"))
    joblib.dump(label_encoder, os.path.join(args.model_dir, "label_encoder.pkl"))

    metrics = {
        "model_type": args.model_type,
        "accuracy": accuracy,
        "test_size": args.test_size,
        "seed": args.seed,
        "max_features": args.max_features,
        "rows_used": int(len(df)),
        "rows_after_oversampling": int(len(y_resampled)),
        "classes": classes,
        "train_class_counts": {str(k): int(v) for k, v in Counter(y_train).items()},
        "original_class_counts": {str(k): int(v) for k, v in Counter(y).items()},
        "classification_report": report,
    }
    with open(os.path.join(args.model_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.model_dir, "classification_report.txt"), "w") as f:
        f.write(report_text)

    print(f"Model: {args.model_type}")
    print(f"Rows used: {len(df)}, after oversampling: {len(y_resampled)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(report_text)

    if not args.no_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("emotion-detection")
            with mlflow.start_run():
                mlflow.log_params({
                    "model_type": args.model_type,
                    "max_features": args.max_features,
                    "test_size": args.test_size,
                    "seed": args.seed,
                    "rows_used": int(len(df)),
                })
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_artifacts(args.model_dir)
            print("Logged to MLflow.")
        except ImportError:
            print("MLflow not installed, skipped. metrics.json was still written.")


if __name__ == "__main__":
    main()
