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

    def load_data(self):
        """
        Load SMS and Email datasets from CSV files.

        Loads datasets from configured file paths and stores them as instance
        attributes for further processing.

        Parameters
        ----------
        None

        Returns
        -------
        tuple
            Tuple of (sms_df, email_df) DataFrames
        """
        logger = get_logger()
        logger.substep("Loading Data")

        # Load datasets using DATA_PATH and file names defined in config
        sms_path = f"{DATA_PATH}/{SMS_FILE}"
        email_path = f"{DATA_PATH}/{EMAIL_FILE}"

        try:
            self.sms_data = pd.read_csv(sms_path, sep=SMS_SEPARATOR)
            self.email_data = pd.read_csv(email_path)
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load datasets: {e}")
            raise

        # Logging
        with logger.indent():
            logger.dataframe_info(self.sms_data, "SMS data")
            logger.dataframe_info(self.email_data, "Email data")

        logger.success("Data loading completed")
        return self.sms_data.copy(), self.email_data.copy()
    
    def validate_schema(self, df, dataset_name="dataset", text_col=TEXT_COL, label_col=LABEL_COL):
        """
        Validate the presence of required columns.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame to validate
        dataset_name : str
            Name used for logging (e.g., "SMS", "Email")
        text_col : str
            Name of the text/message column
        label_col : str
            Name of the label column

        Returns
        -------
        None
        """
        logger = get_logger()

        # Check required columns exist
        missing_cols = [c for c in [text_col, label_col] if c not in df.columns]
        if len(missing_cols) > 0:
            msg = f"{dataset_name} is missing required columns: {missing_cols}"
            logger.error(msg)
            raise ValueError(msg)

        # Basic sanity checks on labels
        if df[label_col].isnull().any():
            logger.warning(f"{dataset_name}: label column contains missing values")