#!/usr/bin/env python3
"""Validate frozen source identity and the review copy's executable AST.

The validator reads files as data only. It does not import experiment modules,
load model assets, call endpoints, or execute training and inference.
"""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


class ArchiveValidationError(ValueError):
    """Indicate that an archive file or review copy failed validation."""


class StripDocstrings(ast.NodeTransformer):
    """Remove docstring nodes before comparing executable AST structures."""

    def generic_visit(self, node: ast.AST) -> ast.AST:
        """Traverse the tree and remove only module/class/function docstrings.

        Args:
            node: Current AST node.

        Returns:
            Transformed node, preserving non-documentation children.
        """
        result = super().generic_visit(node)
        if isinstance(
            result, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ) and ast.get_docstring(result, clean=False) is not None:
            result.body = result.body[1:]
        return result


def safe_source_path(root: Path, relative: str) -> Path:
    """Resolve a manifest path only within the frozen source directory.

    Args:
        root: Stage archive root.
        relative: Manifest destination, relative to the root.

    Returns:
        Validated source path.

    Raises:
        ArchiveValidationError: Path escapes the intended source directory.
    """
    candidate = (root / relative).resolve()
    source_root = (root / "src" / "experiments").resolve()
    if not candidate.is_relative_to(source_root):
        raise ArchiveValidationError(f"Source path escapes archive: {relative}")
    return candidate


def ast_signature(source: str) -> str:
    """Create a structural signature, ignoring docstrings and line locations.

    Args:
        source: Python source text, not executable input.

    Returns:
        Normalized AST representation for comparison.
    """
    tree = StripDocstrings().visit(ast.parse(source))
    return ast.dump(tree, include_attributes=False)


def verify_archive(root: Path) -> dict[str, int]:
    """Validate manifest entries, file hashes and review-copy AST equivalence.

    Args:
        root: Root of the stage archive.

    Returns:
        Counts of verified files and Python review copies.

    Raises:
        ArchiveValidationError: Missing, unexpected or changed source files.
        OSError: Archive files cannot be read.
        SyntaxError: A Python source cannot be parsed.
    """
    manifest = root / "source_manifest.csv"
    seen: set[Path] = set()
    python_count = 0
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            source = safe_source_path(root, row["destination"])
            if source in seen or not source.is_file():
                raise ArchiveValidationError(f"Duplicate or missing: {source.name}")
            seen.add(source)
            content = source.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != row["sha256"] or len(content) != int(row["bytes"]):
                raise ArchiveValidationError(f"Source drift: {source.name}")
            if source.suffix == ".py":
                # Review copies can improve documentation, never frozen logic.
                relative = source.relative_to((root / "src").resolve())
                review = root / "review_src" / relative
                before = ast_signature(content.decode("utf-8-sig"))
                after = ast_signature(review.read_text(encoding="utf-8-sig"))
                if before != after:
                    raise ArchiveValidationError(f"Review AST drift: {relative}")
                python_count += 1
    present = {
        path.resolve()
        for path in (root / "src" / "experiments").rglob("*")
        if path.is_file()
    }
    if not seen or seen != present:
        raise ArchiveValidationError("Manifest does not cover the exact source tree")
    return {"verified_sources": len(seen), "verified_python_copies": python_count}


def main() -> None:
    """Parse the archive root and display validation counts on success."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    result = verify_archive(args.root.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
