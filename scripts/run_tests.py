#!/usr/bin/env python3
"""
Test Runner Script for Spam Detection ML Pipeline (Technical Validation)

This script runs the technical validation tests for the Spam Detection project
and prints a clear, readable summary.

- Runs each test_*.py module (pytest-based)
- Aggregates pass/fail results
- Returns a non-zero exit code if any test fails
"""

import sys
import argparse
import time
import platform
from pathlib import Path


# Project root = repo_root (scripts/../)
PROJECT_ROOT = Path(__file__).parent.parent

# Ensure project imports work (align with common repo layout)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


class TestRunner:
    """Test runner for Spam Detection project (pytest-based)."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.project_root = PROJECT_ROOT
        self.tests_dir = self.project_root / "tests"
        self.start_time = None
        self.results = {}

        # Lazy import (so we can show a friendly error if missing)
        self._pytest = None

    # Printing helpers
    def print_header(self, title: str) -> None:
        print("\n" + "=" * 70)
        print(f"🧪 {title}")
        print("=" * 70)
        print(f"📁 Project root : {self.project_root}")
        print(f"🧩 Python       : {platform.python_version()}")
        print("=" * 70 + "\n")

    def print_step(self, msg: str) -> None:
        print(f"🔹 {msg}")

    def print_success(self, msg: str) -> None:
        print(f"✅ {msg}")

    def print_warning(self, msg: str) -> None:
        print(f"⚠️  {msg}")

    def print_error(self, msg: str) -> None:
        print(f"❌ {msg}")

    # Setup checks
    def check_dependencies(self) -> bool:
        """Check required dependencies (pytest)."""
        try:
            import pytest  # noqa: F401

            self._pytest = pytest
            return True
        except Exception:
            self.print_error(
                "pytest is not available. Install it to run the test suite (e.g., `pip install pytest`)."
            )
            return False

    def check_project_structure(self) -> bool:
        """Basic structure checks."""
        if not self.tests_dir.exists():
            self.print_error(f"Tests directory not found: {self.tests_dir}")
            return False

        # We intentionally focus on the Spam Detection suite only.
        spam_tests = list(self.tests_dir.glob("test_*.py"))
        if not spam_tests:
            self.print_error(
                f"No Spam Detection test files found in {self.tests_dir} "
                f"(expected something like test_*.py)."
            )
            return False

        return True