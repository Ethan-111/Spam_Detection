from sklearn.linear_model import LogisticRegression
import numpy as np
import mlflow

from utils.logger import get_logger


class ModelTrainer:
    """
    Model trainer for NLP pipeline.
    Handles training and prediction for Logistic Regression.
    """

    def create_model(self, **params):
        """
        Create a Logistic Regression model.

        **params are passed directly to sklearn LogisticRegression
        (e.g. C, max_iter, solver, class_weight, etc.)
        """
        # Sensible defaults for NLP
        default_params = {
            "max_iter": 1000,
            "solver": "liblinear"
        }
        default_params.update(params)

        return LogisticRegression(**default_params)

    def train(self, X, y, **model_params):
        """
        Train a Logistic Regression model.
        """
        logger = get_logger()
        logger.substep("Training Logistic Regression model")

        model = self.create_model(**model_params)
        model.fit(X, y)

        # Accuracy for classification
        train_accuracy = model.score(X, y)

        if mlflow.active_run():
            mlflow.log_params(model_params)
            mlflow.log_metric("train_accuracy", train_accuracy)

        with logger.indent():
            logger.model_info(f"Training accuracy: {train_accuracy:.4f}")

        logger.success("Logistic Regression training completed")

        return model

    def predict(self, model, X):
        """
        Predict class labels.
        """
        predictions = model.predict(X)
        return np.asarray(predictions)

    def predict_proba(self, model, X):
        """
        Predict class probabilities (useful in NLP).
        """
        return model.predict_proba(X)
