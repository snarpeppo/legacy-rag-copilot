"""Load versioned prompt templates from the repository ``prompts/`` directory."""

from __future__ import annotations

from copilot.paths import prompts_dir

ANSWER_PROMPT_VERSION = "answer.v1"
JUDGE_PROMPT_VERSION = "judge.v1"


def load_prompt(filename: str) -> str:
    """Return the UTF-8 prompt file contents from the repo ``prompts/`` directory."""
    name = filename.strip()
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("prompt filename must be a plain file name")
    path = prompts_dir() / name
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"prompt file not found: {path}") from exc


def answer_prompt() -> str:
    """Return the current answer system prompt."""
    return load_prompt(f"{ANSWER_PROMPT_VERSION}.md")


def judge_prompt() -> str:
    """Return the current evaluation judge system prompt."""
    return load_prompt(f"{JUDGE_PROMPT_VERSION}.md")
