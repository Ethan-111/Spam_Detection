"""
Unit tests for evaluator.py (Spam Detection - NLP).

Goal:
- Validate the main evaluator behaviors with a small, fast, and deterministic test suite.
- Keep the structure / readability aligned with the reference test file style.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from pipeline.evaluator import Evaluator
from utils.config import RANDOM_STATE, POS_LABEL


# Fixtures
@pytest.fixture
def evaluator():
    """Provide a ready-to-use Evaluator instance."""
    return Evaluator()


@pytest.fixture
def sample_predictions():
    """
    Provide a minimal (y_true, y_pred) pair for binary classification.

    This is used to validate that calculate_metrics returns the expected keys
    and produces finite values.
    """
    y_true = np.array([0, POS_LABEL, 0, POS_LABEL, 0, POS_LABEL])
    y_pred = np.array([0, POS_LABEL, 0, 0, 0, POS_LABEL])
    return y_true, y_pred


@pytest.fixture
def sample_X_y():
    """
    Provide a small dataset (X, y) to run cross-validation quickly.

    We ensure both classes are present and keep the dataset small to keep tests fast.
    """
    rng = np.random.RandomState(RANDOM_STATE)

    X = rng.normal(size=(80, 8))
    y = np.zeros(80, dtype=int)
    y[:25] = POS_LABEL
    rng.shuffle(y)

    return X, y


@pytest.fixture
def baseline_model():
    """
    Provide a simple sklearn model compatible with the Evaluator.

    LogisticRegression is fast and supports get_params()/set_params(),
    which is useful if the Evaluator clones / re-instantiates models.
    """
    return LogisticRegression(
        solver="liblinear",
        random_state=RANDOM_STATE,
        max_iter=200,
    )


# Tests
class TestEvaluatorSpamDetection:
    """Short test suite for Evaluator (Spam Detection - NLP)."""

    def test_initialization(self, evaluator):
        """Test Evaluator initialization and public API presence."""
        assert evaluator is not None, "Evaluator should initialize successfully"
        assert hasattr(evaluator, "calculate_metrics"), "Missing calculate_metrics method"
        assert hasattr(evaluator, "cross_validate_model"), "Missing cross_validate_model method"
        assert hasattr(evaluator, "hyperparameter_optimization_cv"), "Missing hyperparameter_optimization_cv method"

    def test_calculate_metrics(self, evaluator, sample_predictions):
        """Test calculate_metrics returns expected keys and finite values."""
        y_true, y_pred = sample_predictions

        metrics = evaluator.calculate_metrics(y_true, y_pred)

        # Basic structure checks
        assert isinstance(metrics, dict), "calculate_metrics should return a dict"

        # Minimal expected metrics (aligned with evaluator implementation)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in metrics, f"Missing metric: {key}"
            assert np.isfinite(metrics[key]), f"Metric {key} should be finite"

    def test_cross_validate_model(self, evaluator, sample_X_y, baseline_model):
        """Test cross_validate_model returns aggregated results."""
        X, y = sample_X_y

        cv_results = evaluator.cross_validate_model(baseline_model, X, y)

        assert isinstance(cv_results, dict), "cross_validate_model should return a dict"
        assert "f1_mean" in cv_results, "Missing f1_mean in CV results"
        assert "f1_std" in cv_results, "Missing f1_std in CV results"
        assert 0.0 <= cv_results["f1_mean"] <= 1.0, "f1_mean should be in [0, 1]"
        assert cv_results["f1_std"] >= 0.0, "f1_std should be non-negative"

    def test_hyperparameter_optimization_cv(self, evaluator, sample_X_y, baseline_model):
        """Test hyperparameter_optimization_cv returns best model/params/score."""
        X, y = sample_X_y

        # Keep the grid intentionally tiny for fast tests
        param_grid = {"C": [0.1, 1.0]}

        best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
            model=baseline_model,
            param_grid=param_grid,
            X=X,
            y=y,
        )

        assert best_model is not None, "Should return a best_model"
        assert isinstance(best_params, dict), "best_params should be a dict"
        assert "C" in best_params, "best_params should include tuned key 'C'"
        assert isinstance(best_score, float), "best_score should be a float"
        assert 0.0 <= best_score <= 1.0, "best_score should be in [0, 1]"


# Tests runner
def run_evaluator_tests():
    """
    Run all tests in this file programmatically.

    Note: in CI / normal usage, prefer:
        pytest -q
    """
    import pytest

    result = pytest.main([__file__, "-v", "--tb=short"])

    if result == 0:
        print("✅ All Evaluator (Spam Detection) tests passed!")
        return True

    print("❌ Some Evaluator (Spam Detection) tests failed!")
    return False


if __name__ == "__main__":
    run_evaluator_tests()
