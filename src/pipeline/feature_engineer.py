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
    ):
        """Initialize the feature engineer."""
        self.token_regex = token_regex
        self.max_features = max_features
        self.preprocessor = preprocessor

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
        if mlflow.active_run():
            mlflow.log_params(
                {
                    "fe_vectorizer": "CountVectorizer",
                    "fe_token_pattern": self.token_regex,
                    "fe_max_features": self.max_features,
                }
            )

        return self.vectorizer