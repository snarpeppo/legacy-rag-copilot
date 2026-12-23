"""Repository-relative path helpers independent of the current working directory."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root resolved from this package's location."""
    return Path(__file__).resolve().parents[2]


def prompts_dir() -> Path:
    """Return the versioned prompt directory at the repository root."""
    return repo_root() / "prompts"


def web_dir() -> Path:
    """Return the static web asset directory at the repository root."""
    return repo_root() / "web"
