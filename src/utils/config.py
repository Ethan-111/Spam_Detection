"""
Configuration for Spam Detection ML Pipeline.

This module contains all configuration constants used throughout
the pipeline. Students don't need to modify this file.
"""

from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================

# Base project directory (automatically detected)
# Note: keep the same convention as the first project (Air Quality)
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Data directory
DATA_PATH = PROJECT_ROOT / "data"

# Artifacts directory (optional but pipeline-friendly)
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts"
MODELS_PATH = ARTIFACTS_PATH / "models"
REPORTS_PATH = ARTIFACTS_PATH / "reports"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Dataset files (as used in the notebook)
SMS_FILE = "sms_spam.csv"
EMAIL_FILE = "email_spam.csv"

# CSV parsing
SMS_SEPARATOR = ";"  # notebook uses sep=';'
EMAIL_SEPARATOR = ","  # default CSV separator

# Main columns used throughout the notebook
TEXT_COL = "message"
LABEL_COL = "label"

# Label semantics (as implied by the notebook & datasets)
# 0 = ham, 1 = spam
POS_LABEL = 1
NEG_LABEL = 0

# =============================================================================
# SPLITTING CONFIGURATION
# =============================================================================

# Reproducibility
RANDOM_STATE = 42

# Train-test split ratio (not explicitly set in the notebook cells, but referenced as a global constant)
# Keep a sensible and standard default for workshop pipelines.
TRAIN_TEST_SPLIT_SIZE = 0.2

# =============================================================================
# FEATURE ENGINEERING CONFIGURATION (Notebook section 4.x)
# =============================================================================

# Token extraction regex (notebook default)
# Must contain exactly one capturing group.
TOKEN_REGEX = r"(\S+)"

# CountVectorizer size (notebook default)
NB_FEATURES = 5000

# =============================================================================
# MODEL CONFIGURATION (Notebook section 5.x)
# =============================================================================

# Logistic Regression hyperparameter (notebook default)
NB_ITERATIONS = 1000

# =============================================================================
# TRACKING / MLFLOW CONFIGURATION (pipeline-friendly)
# =============================================================================

# Whether to enable MLflow logging (can be used later in model_trainer/evaluator)
ENABLE_MLFLOW = True
MLFLOW_EXPERIMENT_NAME = "spam_detection_nlp_pipeline"

# =============================================================================
# EVALUATION CONFIGURATION (pipeline-friendly)
# =============================================================================

# Metrics to calculate (classification)
# (You implemented these later in the notebook; keeping them here for the evaluator)
METRICS = ["accuracy", "precision", "recall"]
N_SPLITS = 5  # Standard number of folds for cross-validation

# =============================================================================
# HELPERS
# =============================================================================

def get_data_file_path(filename: str) -> Path:
    """Get full path to a data file."""
    return DATA_PATH / filename
