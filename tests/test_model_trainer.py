"""
Unit tests for ModelTrainer (Spam Detection - NLP).

These tests validate the core behavior of the model trainer:
- model creation
- model training
- predictions
- probability predictions
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from pipeline.model_trainer import ModelTrainer


# Fixtures
@pytest.fixture()
def sample_dataset():
    """
    Create a simple binary classification dataset.

    The data simulates vectorized text inputs (e.g. TF-IDF output),
    which is the expected input format for the spam detection model.
    """
    rng = np.random.RandomState(0)

    X_class_1 = rng.normal(loc=1.0, scale=0.5, size=(30, 5))
    X_class_0 = rng.normal(loc=-1.0, scale=0.5, size=(30, 5))

    X = np.vstack([X_class_1, X_class_0])
    y = np.array([1] * 30 + [0] * 30)

    return X, y


# Test suite
class TestModelTrainer:
    """Test suite for ModelTrainer (Spam Detection)."""

    def test_create_model(self):
        """
        Test that the model is correctly instantiated.
        """
        trainer = ModelTrainer()

        model = trainer.create_model()

        assert isinstance(model, LogisticRegression)
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_train_model(self, sample_dataset):
        """
        Test that the model can be trained and fitted.
        """
        trainer = ModelTrainer()
        X, y = sample_dataset

        model = trainer.train(X, y)

        assert isinstance(model, LogisticRegression)
        assert hasattr(model, "coef_")
        assert hasattr(model, "intercept_")

    def test_predict(self, sample_dataset):
        """
        Test that predictions are produced with correct shape.
        """
        trainer = ModelTrainer()
        X, y = sample_dataset

        model = trainer.train(X, y)
        predictions = trainer.predict(model, X)

        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(y)
        assert set(np.unique(predictions)).issubset({0, 1})

    def test_predict_proba(self, sample_dataset):
        """
        Test that probability predictions are valid.
        """
        trainer = ModelTrainer()
        X, y = sample_dataset

        model = trainer.train(X, y)
        probabilities = trainer.predict_proba(model, X)

        assert isinstance(probabilities, np.ndarray)
        assert probabilities.shape == (len(X), 2)
        assert np.all(probabilities >= 0.0)
        assert np.all(probabilities <= 1.0)
        assert np.allclose(probabilities.sum(axis=1), 1.0)


# Test runner
def run_model_trainer_tests():
    """
    Run ModelTrainer tests manually.
    """
    import pytest

    result = pytest.main([__file__, "-v"])

    if result == 0:
        print("✅ All Spam Detection ModelTrainer tests passed.")
    else:
        print("❌ Some Spam Detection ModelTrainer tests failed.")


if __name__ == "__main__":
    run_model_trainer_tests()
