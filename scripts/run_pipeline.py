import argparse
import time

import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix
import sys
from pathlib import Path

# Pour que le script puisse trouver le module src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline.data_processor import DataProcessor
from pipeline.feature_engineer import FeatureEngineer
from pipeline.model_trainer import ModelTrainer
from pipeline.evaluator import Evaluator
from utils.config import (
    TEXT_COL,
    LABEL_COL,
    TOKEN_REGEX,
    NB_FEATURES,
    MLFLOW_EXPERIMENT_NAME,
)

SCENARIOS = ("sms", "email", "combined", "transfer")


def parse_args():
    parser = argparse.ArgumentParser(description="Spam detection pipeline runner")

    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="sms",
        help="Dataset scenario to run (sms, email, combined, transfer)",
    )
    parser.add_argument(
        "--token-pattern",
        default=TOKEN_REGEX,
        help="Regex used by the CountVectorizer",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=NB_FEATURES,
        help="Maximum vocabulary size",
    )
    parser.add_argument(
        "--lowercase",
        type=str,
        default="true",
        choices=("true", "false"),
        help="Lowercase tokens before vectorization",
    )
    parser.add_argument(
        "--stop-words",
        type=str,
        default="none",
        help="Stop words list name (e.g. 'english') or 'none'",
    )

    return parser.parse_args()


def print_metrics_summary(metrics, tp, fp, fn, tn):
    print("=== Evaluation Metrics ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("Confusion Matrix:")
    print(f"  TP: {int(tp):<3} | FP: {int(fp)}")
    print(f"  FN: {int(fn):<3} | TN: {int(tn)}")
    print("==========================")


def make_dataframe(messages, labels):
    """Create a DataFrame with standardized text/label columns."""
    return pd.DataFrame(
        {
            TEXT_COL: messages.values,
            LABEL_COL: labels.values,
        }
    )


def prepare_split(processor: DataProcessor, scenario: str):
    """
    Load base datasets and apply the requested train/test split scenario.
    """
    base = processor.load_and_prepare_base()

    if scenario == "sms":
        split = processor.split_train_eval_sms(
            base["sms_messages"], base["sms_labels"]
        )
    elif scenario == "email":
        split = processor.split_train_eval_email(
            base["email_messages"], base["email_labels"]
        )
    elif scenario == "combined":
        split = processor.split_train_eval_combined(
            base["sms_messages"],
            base["sms_labels"],
            base["email_messages"],
            base["email_labels"],
        )
    else:  # transfer
        split = processor.split_train_sms_eval_email(
            base["sms_messages"],
            base["sms_labels"],
            base["email_messages"],
            base["email_labels"],
        )

    train_m, test_m, train_y, test_y = split
    return make_dataframe(train_m, train_y), make_dataframe(test_m, test_y)


def run_pipeline(args):
    """
    Run a single end-to-end spam detection experiment.
    One execution = one MLflow run.
    """

    # -----------------------
    # 1. Data preparation
    # -----------------------
    processor = DataProcessor()
    train_df, test_df = prepare_split(processor, args.scenario)

    # -----------------------
    # 2. Feature engineering
    # -----------------------
    engineer = FeatureEngineer(
        token_regex=args.token_pattern,
        max_features=args.max_features,
    )

    vectorizer = engineer.build_vectorizer()

    lowercase = args.lowercase.lower() == "true"
    stop_words = None if args.stop_words.lower() == "none" else args.stop_words

    vectorizer.set_params(
        lowercase=lowercase,
        stop_words=stop_words,
    )

    X_train, X_test, y_train, y_test = engineer.create_feature_matrices(
        train_df, test_df
    )

    feature_dimensionality = X_train.shape[1]

    # -----------------------
    # 3. Model training
    # -----------------------
    trainer = ModelTrainer()
    start_time = time.time()
    model = trainer.train(X_train, y_train)
    training_time = time.time() - start_time


    predictions = trainer.predict(model, X_test)

    # -----------------------
    # 4. Evaluation
    # -----------------------
    evaluator = Evaluator()
    metrics = evaluator.calculate_metrics(y_test, predictions)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    # -----------------------
    # 5. MLflow logging
    # -----------------------
    mlflow.log_params(
        {
            "scenario": args.scenario,
            "token_pattern": args.token_pattern,
            "max_features": args.max_features,
            "lowercase": lowercase,
            "stop_words": args.stop_words,
            "model_type": "logistic_regression",
        }
    )

    mlflow.log_metrics(
        {
            "accuracy": float(metrics["accuracy"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1_score": float(metrics["f1"]),
            "confusion_matrix_tp": float(tp),
            "confusion_matrix_tn": float(tn),
            "confusion_matrix_fp": float(fp),
            "confusion_matrix_fn": float(fn),
            "training_time_seconds": float(training_time),
            "feature_dimensionality": float(feature_dimensionality),
        }
    )

    print_metrics_summary(metrics, tp, fp, fn, tn)


def main():
    args = parse_args()

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    vectorizer_name = "count"
    run_name = f"spam_lr_{args.scenario}_{vectorizer_name}_{args.max_features}"
    with mlflow.start_run(run_name=run_name):
        run_pipeline(args)


if __name__ == "__main__":
    main()
