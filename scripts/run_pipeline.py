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
OPTIMIZATION_GRID = {
    "token_pattern": [
        r"(?u)\b\w+\b",
        r"(?u)\b[A-Za-z]{2,}\b",
        r"(?u)\S+",
        r"(?u)\b\w+\b",
    ],
    "max_features": [1000, 2000, 5000, 10000],
    "model_params": {
        "C": [0.1, 1.0, 10.0],
    }
}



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
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run predefined hyperparameter optimization instead of single training"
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


def print_optimization_summary(summary_info, test_f1):
    print("=== Optimization Summary ===")
    print("Model selection (cross-validation on TRAIN):")
    print(f"  Best mean CV F1 : {summary_info['best_cv_score']:.3f}")
    print("\nFinal evaluation (held-out TEST set):")
    print(f"  Test F1         : {test_f1:.4f}")
    print("\nSelected configuration:")
    print(f"  token_pattern : {summary_info['vectorizer']['token_pattern']}")
    print(f"  max_features  : {summary_info['vectorizer']['max_features']}")
    for param_name, param_value in summary_info["model_params"].items():
        print(f"  {param_name:<13}: {param_value}")
    print("============================")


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
    lowercase_flag = args.lowercase.lower() == "true"
    stop_words_value = None if args.stop_words.lower() == "none" else args.stop_words

    # -----------------------
    # 3. Model training
    # -----------------------
    # -----------------------
# 3. Model training
# -----------------------
    trainer = ModelTrainer()
    evaluator = Evaluator()

    vectorizer_params = {
        "token_pattern": args.token_pattern,
        "max_features": args.max_features,
    }

    optimization_summary = None

    if args.optimize:
        best_overall = None

        for token_pattern in OPTIMIZATION_GRID["token_pattern"]:
            for max_features in OPTIMIZATION_GRID["max_features"]:
                engineer = FeatureEngineer(
                    token_regex=token_pattern,
                    max_features=max_features,
                    log_mlflow_params=False,
                )
                vectorizer = engineer.build_vectorizer()
                vectorizer.set_params(
                    lowercase=lowercase_flag,
                    stop_words=stop_words_value,
                )

                X_train_candidate, _, y_train_candidate, _ = (
                    engineer.create_feature_matrices(train_df, test_df)
                )

                base_model = trainer.create_model()
                _, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                    base_model,
                    OPTIMIZATION_GRID["model_params"],
                    X_train_candidate,
                    y_train_candidate,
                )

                if not best_overall or best_score > best_overall["score"]:
                    best_overall = {
                        "score": best_score,
                        "params": best_params,
                        "vectorizer_params": {
                            "token_pattern": token_pattern,
                            "max_features": max_features,
                        },
                    }

        if not best_overall:
            raise RuntimeError("Hyperparameter optimization did not evaluate any configuration.")

        vectorizer_params = best_overall["vectorizer_params"]
        engineer = FeatureEngineer(
            token_regex=vectorizer_params["token_pattern"],
            max_features=vectorizer_params["max_features"],
        )
        vectorizer = engineer.build_vectorizer()
        vectorizer.set_params(
            lowercase=lowercase_flag,
            stop_words=stop_words_value,
        )
        X_train, X_test, y_train, y_test = engineer.create_feature_matrices(
            train_df, test_df
        )
        feature_dimensionality = X_train.shape[1]
        start_time = time.time()
        model = trainer.train(X_train, y_train, **best_overall["params"])
        training_time = time.time() - start_time
        mlflow.log_metric("best_cv_f1", best_overall["score"])
        optimization_summary = {
            "best_cv_score": best_overall["score"],
            "vectorizer": vectorizer_params,
            "model_params": best_overall["params"],
        }

    else:
        engineer = FeatureEngineer(
            token_regex=args.token_pattern,
            max_features=args.max_features,
        )

        vectorizer = engineer.build_vectorizer()

        vectorizer.set_params(
            lowercase=lowercase_flag,
            stop_words=stop_words_value,
        )

        X_train, X_test, y_train, y_test = engineer.create_feature_matrices(
            train_df, test_df
        )

        feature_dimensionality = X_train.shape[1]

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
            "token_pattern": vectorizer_params["token_pattern"],
            "max_features": vectorizer_params["max_features"],
            "lowercase": lowercase_flag,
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
    if optimization_summary:
        print_optimization_summary(optimization_summary, metrics["f1"])


def main():
    args = parse_args()

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    vectorizer_name = "count"
    run_name = f"spam_lr_{args.scenario}_{vectorizer_name}_{args.max_features}"
    with mlflow.start_run(run_name=run_name):
        run_pipeline(args)


if __name__ == "__main__":
    main()
