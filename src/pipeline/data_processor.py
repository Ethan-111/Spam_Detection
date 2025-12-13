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

    def remove_duplicates(self, sms_df, email_df):
        """
        Remove duplicate rows from both datasets.

        Mirrors notebook logic: checks duplicates and drops them in-place on copies.

        Args:
            sms_df: SMS DataFrame
            email_df: Email DataFrame

        Returns:
            Tuple of (sms_dedup, email_dedup)
        """
        logger = get_logger()
        logger.substep("Removing Duplicates")

        # Make copies to avoid modifying originals
        sms = sms_df.copy()
        email = email_df.copy()

        # Count duplicates before cleaning
        sms_dups_before = sms.duplicated().sum()
        email_dups_before = email.duplicated().sum()

        # Logging
        with logger.indent():
            logger.info(f"Before cleaning - SMS duplicates: {sms_dups_before}")
            logger.info(f"Before cleaning - Email duplicates: {email_dups_before}")

        # Remove duplicates
        sms.drop_duplicates(inplace=True, ignore_index=True)
        email.drop_duplicates(inplace=True, ignore_index=True)

        # Count duplicates after cleaning
        sms_dups_after = sms.duplicated().sum()
        email_dups_after = email.duplicated().sum()

        # Logging
        with logger.indent():
            logger.info(f"After cleaning - SMS duplicates: {sms_dups_after}")
            logger.info(f"After cleaning - Email duplicates: {email_dups_after}")
            logger.info(f"Dataset sizes after deduplication - SMS: {len(sms)} rows, Email: {len(email)} rows")

        logger.success("Deduplication completed")
        return sms, email    
        
    def extract_messages_and_labels(self, df, dataset_name="dataset", text_col=TEXT_COL, label_col=LABEL_COL):
        """
        Extract message texts and labels from a dataset.

        Args:
            df: DataFrame containing text and labels
            dataset_name: Name used for logging
            text_col: Text column name
            label_col: Label column name

        Returns:
            Tuple of (messages_series, labels_series)
        """
        logger = get_logger()
        logger.substep(f"Extracting Messages and Labels ({dataset_name})")

        # Validate schema before extracting
        self.validate_schema(df, dataset_name=dataset_name, text_col=text_col, label_col=label_col)

        # Extract series for easier downstream handling
        messages = df[text_col]
        labels = df[label_col]

        # Logging
        with logger.indent():
            logger.data_info(f"{dataset_name} - messages: {messages.shape}, labels: {labels.shape}")

        logger.success("Extraction completed")
        return messages, labels
    
    def split_train_eval_sms(self, sms_messages, sms_labels, test_size=TRAIN_TEST_SPLIT_SIZE, random_state=RANDOM_STATE):
        """
        Split SMS dataset in@ training and testing sets.

        Creates a standard train-test split for SMS spam detection evaluation.
        Uses stratified sampling to maintain class distribution across splits.

        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        logger = get_logger()
        logger.substep("Splitting Strategy - Train/Eval SMS")

        # Train-test split with stratification to preserve spam/ham ratio
        train_messages, test_messages, train_labels, test_labels = train_test_split(
            sms_messages,
            sms_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=sms_labels,
        )

        # Logging
        with logger.indent():
            logger.info("Split completed (SMS)")
            logger.data_info(f"Train size: {len(train_messages)}, Test size: {len(test_messages)}")

        return train_messages, test_messages, train_labels, test_labels
    
    def split_train_eval_email(self, email_messages, email_labels, test_size=TRAIN_TEST_SPLIT_SIZE, random_state=RANDOM_STATE):
        """
        Split email dataset into training and testing sets.

        Creates a standard train-test split for email spam detection evaluation.
        Maintains consistent splitting parameters with SMS evaluation for fair comparison.

        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        logger = get_logger()
        logger.substep("Splitting Strategy - Train/Eval Email")

        # TODO Train-test split with stratification to preserve spam/ham ratio
        train_messages, test_messages, train_labels, test_labels = train_test_split(
            email_messages,
            email_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=email_labels,
        )

        # Logging
        with logger.indent():
            logger.info("Split completed (Email)")
            logger.data_info(f"Train size: {len(train_messages)}, Test size: {len(test_messages)}")

        return train_messages, test_messages, train_labels, test_labels
    
    def split_train_sms_eval_email(self, sms_messages, sms_labels, email_messages, email_labels):
        """
        Prepare data for cross-domain transfer learning experiment.

        Uses entire SMS dataset for training and entire email dataset for testing.
        No random splitting is performed.

        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        logger = get_logger()
        logger.substep("Splitting Strategy - Train on SMS / Eval on Email")

        # No splitting: full datasets used for cross-domain evaluation
        train_messages = sms_messages
        train_labels = sms_labels
        test_messages = email_messages
        test_labels = email_labels

        # Logging
        with logger.indent():
            logger.data_info(f"Train size (SMS): {len(train_messages)}")
            logger.data_info(f"Test size (Email): {len(test_messages)}")

        return train_messages, test_messages, train_labels, test_labels
    
    def split_train_eval_combined(self, sms_messages, sms_labels, email_messages, email_labels, test_size=TRAIN_TEST_SPLIT_SIZE, random_state=RANDOM_STATE,):
        """
        Combine SMS and email datasets for unified training and testing.

        Merges both datasets and creates a mixed train-test split.
        Uses stratified sampling to maintain global class distribution.

        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        logger = get_logger()
        logger.substep("Splitting Strategy - Train/Eval Combined")

        # Combine messages and labels
        all_messages = pd.concat([sms_messages, email_messages], ignore_index=True)
        all_labels = pd.concat([sms_labels, email_labels], ignore_index=True)

        # Train-test split with stratification to preserve global spam/ham ratio
        train_messages, test_messages, train_labels, test_labels = train_test_split(
            all_messages,
            all_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=all_labels,
        )

        # Logging
        with logger.indent():
            logger.info("Split completed (Combined)")
            logger.data_info(f"Train size: {len(train_messages)}, Test size: {len(test_messages)}")

        return train_messages, test_messages, train_labels, test_labels
    
    def balance_training_data(self, training_messages, training_labels, text_col=TEXT_COL, label_col=LABEL_COL, random_state=RANDOM_STATE,):
        """
        Balance training data by oversampling the minority class.

        Addresses class imbalance by randomly sampling additional instances
        from the underrepresented class until both classes have equal frequency.

        Parameters
        ----------
        training_messages : pandas.Series
            Training text messages
        training_labels : pandas.Series
            Corresponding class labels (0 for ham, 1 for spam)

        Returns
        -------
        tuple
            Tuple containing (balanced_messages, balanced_labels)
        """
        logger = get_logger()
        logger.substep("Balancing Training Data (Oversampling)")

        # Compute label counts
        counts = training_labels.value_counts()
        with logger.indent():
            logger.info("Training label distribution before balancing:")
            for k, v in counts.to_dict().items():
                logger.info(f"  - {k}: {v}")

        # If already balanced, return as-is
        if counts.min() == counts.max():
            logger.success("Training data is already balanced")
            return training_messages, training_labels

        # Determine minority class and how many samples to add
        label_to_oversample = counts.idxmin()
        diff = int(counts.max() - counts.min())

        # Build a temporary training DataFrame for easier sampling
        training_data = pd.concat(
            [training_messages.rename(text_col), training_labels.rename(label_col)],
            axis=1,
        )

        if label_col not in training_data.columns or text_col not in training_data.columns:
            raise ValueError("Failed to construct training_data for balancing (missing columns after concat)")

        draw_from = training_data[training_data[label_col] == label_to_oversample]
        if len(draw_from) == 0:
            raise ValueError("Cannot oversample: minority class has 0 samples")

        # Oversample by drawing 'diff' additional rows from minority class
        # Note: notebook uses sample(random_state=RANDOM_STATE) inside the loop.
        #       We keep the same deterministic behavior here for full alignment.
        for _ in range(diff):
            sample = draw_from.sample(random_state=random_state)
            training_data = pd.concat([training_data, sample], ignore_index=True)

        balanced_messages = training_data[text_col]
        balanced_labels = training_data[label_col]

        # Logging
        counts_after = balanced_labels.value_counts()
        with logger.indent():
            logger.info("Label counts after balancing:")
            for k, v in counts_after.to_dict().items():
                logger.info(f"  - {k}: {v}")

        logger.success("Balancing completed")
        return balanced_messages, balanced_labels
    
    def load_and_prepare_base(self, deduplicate=True, text_col=TEXT_COL, label_col=LABEL_COL,):
        """
        Convenience method to load data, optionally deduplicate, and extract messages/labels.

        This is a pipeline-friendly helper that prepares the base artifacts needed
        for splitting strategies and balancing.

        Args:
            deduplicate: Whether to remove duplicates from both datasets
            text_col: Text column name
            label_col: Label column name

        Returns:
            Dict containing:
                - sms_df, email_df
                - sms_messages, sms_labels
                - email_messages, email_labels
        """
        logger = get_logger()
        logger.substep("Loading and Preparing Base Artifacts")

        # Load raw data
        sms_df, email_df = self.load_data()

        # Optionally remove duplicates
        if deduplicate:
            sms_df, email_df = self.remove_duplicates(sms_df, email_df)

        # Extract messages and labels for each dataset
        sms_messages, sms_labels = self.extract_messages_and_labels(
            sms_df, dataset_name="SMS", text_col=text_col, label_col=label_col
        )
        email_messages, email_labels = self.extract_messages_and_labels(
            email_df, dataset_name="Email", text_col=text_col, label_col=label_col
        )

        logger.success("Base preparation completed")
        return {
            "sms_df": sms_df,
            "email_df": email_df,
            "sms_messages": sms_messages,
            "sms_labels": sms_labels,
            "email_messages": email_messages,
            "email_labels": email_labels,
        }