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
    


    # Test discovery & execution
    def get_available_modules(self):
        """Return available Spam Detection test modules (without the 'test_' prefix)."""
        modules = []
        for test_file in sorted(self.tests_dir.glob("test_*.py")):
            # test_<module>.py -> <module>
            modules.append(test_file.stem[5:])
        return modules

    def run_pytest_module(self, module_name: str) -> bool:
        """
        Run tests for a specific module using pytest.

        module_name: name without "test_" prefix (e.g. "data_processor")
        """
        test_file = self.tests_dir / f"test_{module_name}.py"
        if not test_file.exists():
            self.print_warning(f"Test file not found: {test_file}")
            return False

        self.print_step(f"Running {module_name} tests...")

        pytest_args = [
            str(test_file),
            "--tb=short",
        ]
        if self.verbose:
            pytest_args.extend(["-v", "-s"])

        try:
            rc = self._pytest.main(pytest_args)
            if rc == 0:
                self.print_success(f"{module_name} tests passed")
                return True
            self.print_error(f"{module_name} tests failed")
            return False
        except Exception as e:
            self.print_error(f"Error running {module_name} tests: {e}")
            return False

    def run_all_tests(self) -> bool:
        """Run all discovered Spam Detection test modules."""
        modules = self.get_available_modules()
        if not modules:
            self.print_warning("No test modules found")
            return False

        self.print_step(f"Discovered {len(modules)} Spam Detection test module(s):")
        for m in modules:
            print(f"  • {m}")
        print("")

        all_ok = True
        for module in modules:
            ok = self.run_pytest_module(module)
            self.results[module] = ok
            all_ok = all_ok and ok
            print("")

        return all_ok

    def print_summary(self) -> None:
        """Print test execution summary."""
        if not self.results:
            return

        elapsed = time.time() - self.start_time if self.start_time else 0.0
        passed = sum(1 for ok in self.results.values() if ok)
        total = len(self.results)

        print("\n📋 TEST SUMMARY")
        print("=" * 40)

        for module, ok in self.results.items():
            status = "PASSED" if ok else "FAILED"
            icon = "✅" if ok else "❌"
            print(f"{icon} {module:<35} {status}")

        print("-" * 40)
        print(f"Total modules : {total}")
        print(f"Passed        : {passed}")
        print(f"Failed        : {total - passed}")
        print(f"Time          : {elapsed:.2f}s")

        if passed == total:
            print("\n🎉 All tests passed!")
        else:
            print("\n❌ Some tests failed!")

    def main() -> int:
        parser = argparse.ArgumentParser(
            description="Run technical validation tests for Spam Detection ML Pipeline",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
    Examples:
    python scripts/run_tests.py
    python scripts/run_tests.py --verbose
    python scripts/run_tests.py -m data_processor
    python scripts/run_tests.py --list
            """,
        )

        parser.add_argument(
            "-m",
            "--module",
            type=str,
            default=None,
            help="Run a specific test module (without 'test_' prefix), e.g. data_processor",
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="Enable verbose pytest output",
        )
        parser.add_argument(
            "--list",
            action="store_true",
            help="List discovered Spam Detection test modules and exit",
        )

        args = parser.parse_args()

        runner = TestRunner(verbose=args.verbose)
        runner.start_time = time.time()

        runner.print_header("Spam Detection ML Pipeline - Test Runner")

        if not runner.check_dependencies() or not runner.check_project_structure():
            return 1

        modules = runner.get_available_modules()
        if args.list:
            runner.print_step("Available Spam Detection test modules:")
            for m in modules:
                print(f"  • {m}")
            return 0

        success = False
        if args.module:
            if args.module not in modules:
                runner.print_error(
                    f"Unknown module '{args.module}'. Use --list to see available modules."
                )
                return 1
            success = runner.run_pytest_module(args.module)
            runner.results[args.module] = success
        else:
            success = runner.run_all_tests()

        runner.print_summary()
        return 0 if success else 1


    if __name__ == "__main__":
        raise SystemExit(main())