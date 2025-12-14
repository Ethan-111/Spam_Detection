"""
Technical validation tests for DataProcessor class (Spam Detection - NLP).

These tests validate the technical implementation without focusing on ML performance.
They check that methods execute correctly and produce expected data structures.

How to run:
    uv run python scripts/run_tests.py --module data_processor
"""

import pandas as pd
import pytest


# Assuming the package structure from the provided code
from pipeline.data_processor import DataProcessor


class TestDataProcessor:
    """Test suite for DataProcessor technical validation (Spam Detection - NLP)."""

    @pytest.fixture
    def sample_sms_df(self):
        """
        Create a small SMS-like dataset.

        - Contains duplicates (to test deduplication)
        - Has both classes (0/1) to allow stratified splits
        """
        return pd.DataFrame(
            {
                "message": [
                    "Hello, how are you?",
                    "WIN a free prize now!!!",
                    "Call me tonight",
                    "WIN a free prize now!!!",  # duplicate row
                    "See you soon",
                    "Claim your reward!!!",
                ],
                "label": [0, 1, 0, 1, 0, 1],
            }
        )

    @pytest.fixture
    def sample_email_df(self):
        """
        Create a small Email-like dataset.

        - Contains duplicates (to test deduplication)
        - Has both classes (0/1) to allow stratified splits
        """
        return pd.DataFrame(
            {
                "message": [
                    "Meeting rescheduled to tomorrow.",
                    "Limited offer! Buy now!",
                    "Please find attached the report.",
                    "Limited offer! Buy now!",  # duplicate row
                    "Invoice for your purchase",
                    "You won a gift card, click here",
                ],
                "label": [0, 1, 0, 1, 0, 1],
            }
        )

    @pytest.fixture
    def processor_with_temp_files(self, sample_sms_df, sample_email_df, tmp_path, monkeypatch):
        """
        Build a DataProcessor configured to load data from temporary CSV files.

        We patch the constants imported inside pipeline.data_processor
        (DATA_PATH / SMS_FILE / EMAIL_FILE / SMS_SEPARATOR).
        """
        # Create temporary data folder + files
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        sms_path = data_dir / "sms_spam.csv"
        email_path = data_dir / "email_spam.csv"

        # SMS dataset in notebook uses sep=';'
        sample_sms_df.to_csv(sms_path, index=False, sep=";")
        sample_email_df.to_csv(email_path, index=False)

        # Patch module-level constants used by DataProcessor.load_data()
        monkeypatch.setattr("pipeline.data_processor.DATA_PATH", data_dir)
        monkeypatch.setattr("pipeline.data_processor.SMS_FILE", "sms_spam.csv")
        monkeypatch.setattr("pipeline.data_processor.EMAIL_FILE", "email_spam.csv")
        monkeypatch.setattr("pipeline.data_processor.SMS_SEPARATOR", ";")

        # Patch required column names (to align with our synthetic data)
        monkeypatch.setattr("pipeline.data_processor.TEXT_COL", "message")
        monkeypatch.setattr("pipeline.data_processor.LABEL_COL", "label")

        # Patch split config for deterministic results
        monkeypatch.setattr("pipeline.data_processor.RANDOM_STATE", 42)
        monkeypatch.setattr("pipeline.data_processor.TRAIN_TEST_SPLIT_SIZE", 0.2)

        return DataProcessor()

    # Loading / schema / base preprocessing
    def test_load_data(self, processor_with_temp_files):
        """Test that load_data returns two DataFrames with expected columns."""
        sms_df, email_df = processor_with_temp_files.load_data()

        assert isinstance(sms_df, pd.DataFrame), "SMS data should be a DataFrame"
        assert isinstance(email_df, pd.DataFrame), "Email data should be a DataFrame"

        assert "message" in sms_df.columns and "label" in sms_df.columns
        assert "message" in email_df.columns and "label" in email_df.columns

        assert len(sms_df) > 0, "SMS data should not be empty"
        assert len(email_df) > 0, "Email data should not be empty"

    def test_validate_schema_ok(self, processor_with_temp_files, sample_sms_df):
        """Test schema validation passes when required columns exist."""
        processor_with_temp_files.validate_schema(sample_sms_df, dataset_name="SMS")

    def test_validate_schema_missing_cols_raises(self, processor_with_temp_files):
        """Test schema validation raises when required columns are missing."""
        bad_df = pd.DataFrame({"text": ["a", "b"], "target": [0, 1]})

        with pytest.raises(ValueError):
            processor_with_temp_files.validate_schema(bad_df, dataset_name="BAD")

    def test_remove_duplicates(self, processor_with_temp_files, sample_sms_df, sample_email_df):
        """Test duplicate removal reduces or keeps size and removes duplicated rows."""
        sms_dedup, email_dedup = processor_with_temp_files.remove_duplicates(sample_sms_df, sample_email_df)

        assert isinstance(sms_dedup, pd.DataFrame)
        assert isinstance(email_dedup, pd.DataFrame)

        assert sms_dedup.duplicated().sum() == 0, "SMS duplicates should be removed"
        assert email_dedup.duplicated().sum() == 0, "Email duplicates should be removed"

        assert len(sms_dedup) <= len(sample_sms_df)
        assert len(email_dedup) <= len(sample_email_df)

    def test_extract_messages_and_labels(self, processor_with_temp_files, sample_sms_df):
        """Test extracting messages/labels returns Series with matching lengths."""
        messages, labels = processor_with_temp_files.extract_messages_and_labels(sample_sms_df, dataset_name="SMS")

        assert isinstance(messages, pd.Series), "Messages should be a pandas Series"
        assert isinstance(labels, pd.Series), "Labels should be a pandas Series"
        assert len(messages) == len(labels), "Messages and labels should have same length"
        assert len(messages) == len(sample_sms_df), "Extraction should keep same number of rows"

    def test_load_and_prepare_base(self, processor_with_temp_files):
        """Test the end-to-end base preparation helper."""
        artifacts = processor_with_temp_files.load_and_prepare_base(deduplicate=True)

        required_keys = {
            "sms_df",
            "email_df",
            "sms_messages",
            "sms_labels",
            "email_messages",
            "email_labels",
        }
        assert required_keys.issubset(set(artifacts.keys())), "Missing expected keys in artifacts dict"

        assert isinstance(artifacts["sms_df"], pd.DataFrame)
        assert isinstance(artifacts["email_df"], pd.DataFrame)

        assert isinstance(artifacts["sms_messages"], pd.Series)
        assert isinstance(artifacts["sms_labels"], pd.Series)

        assert artifacts["sms_df"].duplicated().sum() == 0, "SMS should be deduplicated"
        assert artifacts["email_df"].duplicated().sum() == 0, "Email should be deduplicated"

    # Split strategies (Notebook Part 3)
    def test_split_train_eval_sms(self, processor_with_temp_files, sample_sms_df):
        """Test SMS train/test split returns 4 objects with coherent sizes."""
        sms_messages = sample_sms_df["message"]
        sms_labels = sample_sms_df["label"]

        train_m, test_m, train_y, test_y = processor_with_temp_files.split_train_eval_sms(
            sms_messages, sms_labels, test_size=0.33, random_state=42
        )

        assert len(train_m) + len(test_m) == len(sms_messages)
        assert len(train_y) + len(test_y) == len(sms_labels)
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)

    def test_split_train_eval_email(self, processor_with_temp_files, sample_email_df):
        """Test Email train/test split returns 4 objects with coherent sizes."""
        email_messages = sample_email_df["message"]
        email_labels = sample_email_df["label"]

        train_m, test_m, train_y, test_y = processor_with_temp_files.split_train_eval_email(
            email_messages, email_labels, test_size=0.33, random_state=42
        )

        assert len(train_m) + len(test_m) == len(email_messages)
        assert len(train_y) + len(test_y) == len(email_labels)
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)

    def test_split_train_sms_eval_email(self, processor_with_temp_files, sample_sms_df, sample_email_df):
        """Test cross-domain split uses full SMS for train and full Email for test."""
        sms_messages, sms_labels = sample_sms_df["message"], sample_sms_df["label"]
        email_messages, email_labels = sample_email_df["message"], sample_email_df["label"]

        train_m, test_m, train_y, test_y = processor_with_temp_files.split_train_sms_eval_email(
            sms_messages, sms_labels, email_messages, email_labels
        )

        assert len(train_m) == len(sms_messages)
        assert len(train_y) == len(sms_labels)
        assert len(test_m) == len(email_messages)
        assert len(test_y) == len(email_labels)

    def test_split_train_eval_combined(self, processor_with_temp_files, sample_sms_df, sample_email_df):
        """Test combined split merges both datasets then splits."""
        sms_messages, sms_labels = sample_sms_df["message"], sample_sms_df["label"]
        email_messages, email_labels = sample_email_df["message"], sample_email_df["label"]

        train_m, test_m, train_y, test_y = processor_with_temp_files.split_train_eval_combined(
            sms_messages, sms_labels, email_messages, email_labels, test_size=0.25, random_state=42
        )

        total = len(sms_messages) + len(email_messages)
        assert len(train_m) + len(test_m) == total
        assert len(train_y) + len(test_y) == total
        assert len(train_m) == len(train_y)
        assert len(test_m) == len(test_y)

    # Oversampling / balancing (Notebook Part 3)
    def test_balance_training_data_balances_labels(self, processor_with_temp_files):
        """Test oversampling results in equal class counts."""
        # Create an imbalanced training set
        training_messages = pd.Series(
            [
                "hello",
                "how are you",
                "meeting tomorrow",
                "win prize now!!!",  # minority class
            ]
        )
        training_labels = pd.Series([0, 0, 0, 1])

        balanced_m, balanced_y = processor_with_temp_files.balance_training_data(
            training_messages, training_labels, text_col="message", label_col="label", random_state=42
        )

        assert isinstance(balanced_m, pd.Series)
        assert isinstance(balanced_y, pd.Series)
        assert len(balanced_m) == len(balanced_y)

        counts = balanced_y.value_counts()
        assert counts.min() == counts.max(), "Balanced labels should have equal class counts"

    def test_balance_training_data_no_change_if_already_balanced(self, processor_with_temp_files):
        """Test oversampling returns unchanged series if already balanced."""
        training_messages = pd.Series(["a", "b", "c", "d"])
        training_labels = pd.Series([0, 0, 1, 1])

        balanced_m, balanced_y = processor_with_temp_files.balance_training_data(
            training_messages, training_labels, text_col="message", label_col="label", random_state=42
        )

        assert len(balanced_m) == len(training_messages)
        assert len(balanced_y) == len(training_labels)
        assert balanced_y.value_counts().min() == balanced_y.value_counts().max()


def run_dataprocessor_tests():
    """
    Run all DataProcessor tests programmatically.

    This allows running:
        python test_data_processor.py
    """
    import pytest

    result = pytest.main([__file__, "-v", "--tb=short"])

    if result == 0:
        print("✅ All DataProcessor tests passed!")
        return True

    print("❌ Some DataProcessor tests failed!")
    return False


if __name__ == "__main__":
    run_dataprocessor_tests()
