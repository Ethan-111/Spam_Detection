"""
Data preprocessing module for Spam Detection ML Pipeline.

This module handles data loading, sanity checks, dataset splitting strategies,
and training-set balancing (oversampling) for spam detection experiments.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.config import (
    DATA_PATH, SMS_FILE, EMAIL_FILE, SMS_SEPARATOR,
    TEXT_COL, LABEL_COL, RANDOM_STATE, TRAIN_TEST_SPLIT_SIZE,
)

from utils.logger import get_logger

class DataProcessor:
    """
    Data processor for Spam Detection (NLP) datasets.

    Handles loading, basic cleaning/sanity checks, splitting strategies,
    and class balancing, aligned with parts 2 and 3 of the notebook.
    """

    def __init__(self):
        """Initialize the data processor."""
        self.sms_data = None
        self.email_data = None