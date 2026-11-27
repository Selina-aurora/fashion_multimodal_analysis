"""Test the archive validator without importing any experiment module."""

import sys
import unittest
from pathlib import Path

# Import the archive tool explicitly; no GPU project installation is required.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_archive import (  # noqa: E402
    ArchiveValidationError,
    ast_signature,
    safe_source_path,
    verify_archive,
)


class ArchiveValidatorTests(unittest.TestCase):
    """Cover path safety, documentation-only changes and frozen identity."""

    def test_documentation_only_change(self) -> None:
        """A docstring does not alter the normalized executable AST."""
        original = "def run():\n    return 1\n"
        reviewed = 'def run():\n    """Return one."""\n    return 1\n'
        self.assertEqual(ast_signature(original), ast_signature(reviewed))

    def test_logic_change(self) -> None:
        """Changing a return value is detected by the AST comparison."""
        original = "def run():\n    return 1\n"
        changed = "def run():\n    return 2\n"
        self.assertNotEqual(ast_signature(original), ast_signature(changed))

    def test_path_escape(self) -> None:
        """Manifest entries may not escape the intended source directory."""
        with self.assertRaises(ArchiveValidationError):
            safe_source_path(ROOT, "../other.py")

    def test_frozen_archive(self) -> None:
        """Verify every original file and its Python reading counterpart."""
        results = verify_archive(ROOT)
        self.assertEqual(results["verified_sources"], 159)
        self.assertEqual(results["verified_python_copies"], 158)
