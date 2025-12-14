"""
Feature engineering module for Spam Detection - NLP ML Pipeline.

This module handles text preprocessing and vectorization, turning raw messages
into a numerical feature matrix usable by downstream ML models.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from utils.config import (
    TEXT_COL,
    LABEL_COL,
    TOKEN_REGEX,
    NB_FEATURES,
)
from utils.logger import get_logger

# Optional dependency (used only when an MLflow run is active)
import mlflow


def preprocess(message: str) -> str:
    """
    Basic text preprocessing used by the vectorizer.

    Notebook alignment (section 4.x):
    - Replace any sequence of digits by a generic placeholder token (<NUM>).

    This keeps the signal "there is a number" while avoiding a huge vocabulary
    of unique numeric strings (phone numbers, ids, etc.).

    Args:
        message: Raw message string.

    Returns:
        Preprocessed message string.
    """
    # NOTE: Keep the preprocessing deliberately simple and deterministic.
    #       More advanced NLP cleaning (stopwords, stemming, etc.) would be done
    #       in the notebook / later iterations — but is intentionally out of scope here.
    if message is None:
        return ""
    return re.sub(r"\d+", "<NUM>", str(message))


class FeatureEngineer:
    """
    Feature engineer for the Spam Detection (NLP) pipeline.

    Responsibilities (pipeline-friendly):
    - Build and store a vectorizer (CountVectorizer) with notebook-aligned params
    - Fit on training messages, transform both train and test consistently
    - Expose feature names for inspection / debugging / reporting
    """

    def __init__(
        self,
        token_regex: str = TOKEN_REGEX,
        max_features: int = NB_FEATURES,
        preprocessor: Callable[[str], str] = preprocess,
        log_mlflow_params: bool = True,
    ):
        """Initialize the feature engineer."""
        self.token_regex = token_regex
        self.max_features = max_features
        self.preprocessor = preprocessor
        self.log_mlflow_params = log_mlflow_params

        self.vectorizer: Optional[CountVectorizer] = None
        self.feature_names_: Optional[np.ndarray] = None

        # Vectorizer initialization (Notebook 4.1)
    def build_vectorizer(self) -> CountVectorizer:
        """
        Initialize a CountVectorizer with notebook-aligned configuration.

        Notebook alignment (section 4.1):
        - preprocessor=preprocess
        - token_pattern=TOKEN_REGEX
        - max_features=NB_FEATURES

        Returns:
            A configured (but not yet fitted) CountVectorizer instance.
        """
        logger = get_logger()
        logger.substep("Initializing Text Vectorizer (CountVectorizer)")

        # Sanity checks on configuration (cheap, explicit, pipeline-friendly)
        if not isinstance(self.token_regex, str) or len(self.token_regex.strip()) == 0:
            raise ValueError("TOKEN_REGEX must be a non-empty string.")
        if not isinstance(self.max_features, int) or self.max_features <= 0:
            raise ValueError("NB_FEATURES must be a strictly positive integer.")

        # Create a vectorizer consistent with the notebook setup.
        self.vectorizer = CountVectorizer(
            preprocessor=self.preprocessor,
            token_pattern=self.token_regex,
            max_features=self.max_features,
        )

        # Logging
        logger.success(
            f"Vectorizer initialized (token_pattern={self.token_regex}, max_features={self.max_features})"
        )

        # MLflow logging (only if an active run exists)
        if self.log_mlflow_params and mlflow.active_run():
            mlflow.log_params(
                {
                    "fe_vectorizer": "CountVectorizer",
                    "fe_token_pattern": self.token_regex,
                    "fe_max_features": self.max_features,
                }
            )

        return self.vectorizer

        # Feature matrix creation
    def fit_transform_train(
        self, training_messages: Union[pd.Series, np.ndarray, list]
    ) -> sparse.spmatrix:
        """
        Fit the vectorizer on training messages and return the training matrix.

        Notebook alignment (section 4.2):
        - X_train = vectorizer.fit_transform(training_messages)

        Args:
            training_messages: Iterable/Series of raw message strings.

        Returns:
            Sparse feature matrix for training messages.
        """
        logger = get_logger()
        logger.substep("Creating Training Feature Matrix")

        # Ensure we have a vectorizer to fit.
        if self.vectorizer is None:
            self.build_vectorizer()

        # Convert to a simple 1D iterable (CountVectorizer expects an iterable of strings).
        messages = pd.Series(training_messages).astype(str)

        # Fit + transform (train only).
        X_train = self.vectorizer.fit_transform(messages)

        # Cache feature names for later inspection.
        self.feature_names_ = self.vectorizer.get_feature_names_out()

        # Logging
        logger.success(
            f"Training feature matrix created: shape={X_train.shape}, vocab_size={len(self.feature_names_)}"
        )

        return X_train

    def transform_test(
        self, testing_messages: Union[pd.Series, np.ndarray, list]
    ) -> sparse.spmatrix:
        """
        Transform test messages using the already fitted vectorizer.

        Notebook alignment (section 4.2):
        - X_test = vectorizer.transform(testing_messages)

        Args:
            testing_messages: Iterable/Series of raw message strings.

        Returns:
            Sparse feature matrix for test messages.
        """
        logger = get_logger()
        logger.substep("Creating Testing Feature Matrix")

        # We must have a fitted vectorizer to ensure consistent vocabulary.
        if self.vectorizer is None:
            raise RuntimeError(
                "Vectorizer is not initialized. Call `fit_transform_train` first."
            )

        # CountVectorizer exposes vocabulary_ only after fitting.
        if not hasattr(self.vectorizer, "vocabulary_") or self.vectorizer.vocabulary_ is None:
            raise RuntimeError(
                "Vectorizer is not fitted. Call `fit_transform_train` before `transform_test`."
            )

        messages = pd.Series(testing_messages).astype(str)
        X_test = self.vectorizer.transform(messages)

        # Logging
        logger.success(f"Testing feature matrix created: shape={X_test.shape}")

        return X_test

    def create_feature_matrices(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        text_col: str = TEXT_COL,
        label_col: str = LABEL_COL,
    ) -> Tuple[sparse.spmatrix, sparse.spmatrix, pd.Series, pd.Series]:
        """
        End-to-end helper to build X/y matrices for train and test datasets.

        This is the pipeline-friendly equivalent of the notebook's section 4.2:
        - Fit on training text
        - Transform training and testing consistently
        - Return X_train, X_test, y_train, y_test

        Args:
            train_df: Training dataframe containing message and label columns.
            test_df: Test dataframe containing message and label columns.
            text_col: Name of the text column.
            label_col: Name of the label column.

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        logger = get_logger()
        logger.substep("Building Feature Matrices (Train/Test)")

        # Validate required columns early (clear error messages help pipeline debugging)
        for df_name, df in [("train_df", train_df), ("test_df", test_df)]:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"{df_name} must be a pandas DataFrame.")
            if text_col not in df.columns:
                raise KeyError(f"Missing required column '{text_col}' in {df_name}.")
            if label_col not in df.columns:
                raise KeyError(f"Missing required column '{label_col}' in {df_name}.")

        # Extract raw series
        training_messages = train_df[text_col]
        testing_messages = test_df[text_col]

        # Fit on training and transform both splits
        X_train = self.fit_transform_train(training_messages)
        X_test = self.transform_test(testing_messages)

        # Labels (keep as Series â€” the trainer will decide whether to encode/cast)
        y_train = train_df[label_col]
        y_test = test_df[label_col]

        # Logging
        logger.success(
            f"Feature matrices ready: X_train={X_train.shape}, X_test={X_test.shape}, "
            f"y_train={y_train.shape}, y_test={y_test.shape}"
        )

        return X_train, X_test, y_train, y_test
