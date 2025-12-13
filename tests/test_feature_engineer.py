"""
Technical validation tests for FeatureEngineer class (Spam Detection - NLP).

These tests validate the feature engineering functionality:
- Text preprocessing (digit normalization)
- Vectorizer initialization (CountVectorizer configuration)
- Train fit/transform + Test transform consistency
- End-to-end feature matrix creation from train/test DataFrames
- Basic input validation and expected failure modes

Run:
    uv run python scripts/run_tests.py --module feature_engineer
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pipeline.feature_engineer import FeatureEngineer, preprocess
from utils.config import TEXT_COL, LABEL_COL, TOKEN_REGEX, NB_FEATURES


# Fixtures
@pytest.fixture
def sample_train_test_data():
    """Create small but representative train/test datasets for NLP vectorization."""
    train_df = pd.DataFrame(
        {
            TEXT_COL: [
                "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005",
                "Hey, are we still meeting at 7?",
                "URGENT! You have won a 1000 cash prize. Call now 09061701461",
                "I'll call you later",
                "Win tickets now!!! Text WIN to 80082",
            ],
            LABEL_COL: ["spam", "ham", "spam", "ham", "spam"],
        }
    )

    test_df = pd.DataFrame(
        {
            TEXT_COL: [
                "Call me when you can",
                "Congratulations, you won 5000! Reply YES to claim",
                "Can you send me the report by 10am?",
            ],
            LABEL_COL: ["ham", "spam", "ham"],
        }
    )

    return train_df, test_df


@pytest.fixture
def sample_messages_only():
    """Small list of messages to test direct vectorizer usage."""
    return [
        "Hello there",
        "Win 1000 now",
        "Call 12345 to claim prize",
    ]


# Tests
class TestFeatureEngineer:
    """Test suite for FeatureEngineer (Spam Detection - NLP)."""

    def test_preprocess_replaces_digits(self):
        """Digits should be replaced by <NUM> token (notebook alignment)."""
        text = "Call me at 0612345678 tomorrow at 10"
        processed = preprocess(text)

        assert isinstance(processed, str), "preprocess should return a string"
        assert "<NUM>" in processed, "Digits should be replaced by <NUM>"
        assert "0612345678" not in processed, "Raw digits should not remain in processed text"

    def test_build_vectorizer_initializes_countvectorizer(self):
        """Vectorizer should be initialized with config-aligned parameters."""
        engineer = FeatureEngineer()
        vectorizer = engineer.build_vectorizer()

        assert engineer.vectorizer is not None, "Vectorizer should be stored in the engineer"
        assert vectorizer is engineer.vectorizer, "Returned vectorizer should match stored vectorizer"
        assert vectorizer.max_features == NB_FEATURES, "max_features should match NB_FEATURES from config"
        assert vectorizer.token_pattern == TOKEN_REGEX, "token_pattern should match TOKEN_REGEX from config"

    def test_fit_transform_train_creates_sparse_matrix_and_feature_names(self, sample_messages_only):
        """fit_transform_train should produce a sparse matrix and store feature names."""
        engineer = FeatureEngineer()
        X_train = engineer.fit_transform_train(sample_messages_only)

        assert sparse.issparse(X_train), "X_train should be a sparse matrix"
        assert X_train.shape[0] == len(sample_messages_only), "Row count should match number of training messages"
        assert X_train.shape[1] > 0, "There should be at least 1 feature"
        assert X_train.shape[1] <= NB_FEATURES, "Number of features should not exceed NB_FEATURES"
        assert engineer.feature_names_ is not None, "Feature names should be stored after fitting"
        assert len(engineer.feature_names_) == X_train.shape[1], "Feature names length should match number of features"

    def test_transform_test_raises_if_not_fitted(self, sample_messages_only):
        """transform_test should fail if the vectorizer is not fitted yet."""
        engineer = FeatureEngineer()

        with pytest.raises(RuntimeError, match="Call `fit_transform_train` first"):
            engineer.transform_test(sample_messages_only)

    def test_transform_test_produces_consistent_shape(self, sample_train_test_data):
        """After fitting on train, transform_test should use the same feature space."""
        engineer = FeatureEngineer()
        train_df, test_df = sample_train_test_data

        X_train = engineer.fit_transform_train(train_df[TEXT_COL])
        X_test = engineer.transform_test(test_df[TEXT_COL])

        assert sparse.issparse(X_train), "X_train should be sparse"
        assert sparse.issparse(X_test), "X_test should be sparse"
        assert X_train.shape[1] == X_test.shape[1], "Train and test should share the same feature dimension"
        assert X_test.shape[0] == test_df.shape[0], "Test row count should match test dataset size"

    def test_create_feature_matrices_end_to_end(self, sample_train_test_data):
        """create_feature_matrices should return X_train/X_test and y_train/y_test."""
        engineer = FeatureEngineer()
        train_df, test_df = sample_train_test_data

        X_train, X_test, y_train, y_test = engineer.create_feature_matrices(train_df, test_df)

        # Types
        assert sparse.issparse(X_train), "X_train should be a sparse matrix"
        assert sparse.issparse(X_test), "X_test should be a sparse matrix"
        assert isinstance(y_train, pd.Series), "y_train should be a pandas Series"
        assert isinstance(y_test, pd.Series), "y_test should be a pandas Series"

        # Shapes
        assert X_train.shape[0] == train_df.shape[0], "X_train rows should match train_df rows"
        assert X_test.shape[0] == test_df.shape[0], "X_test rows should match test_df rows"
        assert y_train.shape[0] == train_df.shape[0], "y_train length should match train_df rows"
        assert y_test.shape[0] == test_df.shape[0], "y_test length should match test_df rows"
        assert X_train.shape[1] == X_test.shape[1], "Train/test should share feature dimension"

    def test_create_feature_matrices_missing_text_col_raises(self, sample_train_test_data):
        """Missing text column should raise a KeyError with a clear message."""
        engineer = FeatureEngineer()
        train_df, test_df = sample_train_test_data

        train_df_bad = train_df.drop(columns=[TEXT_COL])

        with pytest.raises(KeyError, match=f"Missing required column '{TEXT_COL}'"):
            engineer.create_feature_matrices(train_df_bad, test_df)

    def test_create_feature_matrices_missing_label_col_raises(self, sample_train_test_data):
        """Missing label column should raise a KeyError with a clear message."""
        engineer = FeatureEngineer()
        train_df, test_df = sample_train_test_data

        test_df_bad = test_df.drop(columns=[LABEL_COL])

        with pytest.raises(KeyError, match=f"Missing required column '{LABEL_COL}'"):
            engineer.create_feature_matrices(train_df, test_df_bad)


# Script runner
def run_feature_engineer_tests():
    """
    Run FeatureEngineer tests programmatically.

    Returns:
        True if all tests pass, False otherwise.
    """
    import pytest

    result = pytest.main([__file__, "-v", "--tb=short"])

    if result == 0:
        print("✅ All FeatureEngineer tests passed!")
        return True
    else:
        print("❌ Some FeatureEngineer tests failed!")
        return False


if __name__ == "__main__":
    run_feature_engineer_tests()