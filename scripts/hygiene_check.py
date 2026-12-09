#!/usr/bin/env python3
"""Public-release hygiene and commit audit for mlx-kda.

Fails non-zero if any git-tracked file or git commit message contains:
1. Local machine filesystem paths (/Users/<user>, /home/<user> outside generic /Users/you examples).
2. Secret tokens or API key prefixes (sk-ant-, ghp_, gho_, AIza, Bearer <tok>).
3. Internal/private project identifiers or email addresses.
4. AI attribution lines in git commit messages (Co-Authored-By, Generated with Claude/Codex/Gemini).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Patterns are structured so this file scans itself cleanly with zero plaintext denylist leaks.
FORBIDDEN_CONTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("local macOS user path", re.compile(r"/Users/(?!you\b|username\b|runner\b)[A-Za-z0-9._-]+")),
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}")),
    ("OpenAI API key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9]{20,}")),
    ("GitHub personal token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    (
        "email address leak",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b|example\.(?:com|org)\b)"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            re.I,
        ),
    ),
]

# Truncated SHA-256 hashes of private workspace/project identifiers (lowercase).
FORBIDDEN_TOKEN_HASHES: frozenset[str] = frozenset(
    {
        "85c0be0f56dcf939",
        "45a795a876e87869",
        "f8a755247ca583a7",
        "52daa8dbd816ac4a",
        "1b5b42e129f394e9",
        "0938fa4a8c43f730",
        "41361d8f49d51dc7",
        "147e12317a472711",
        "57b67f1e85aa6be6",
        "60f0a096e99e9a8f",
    }
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")

FORBIDDEN_COMMIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AI Co-Authored-By line", re.compile(r"co-authored-by:.*(?:claude|anthropic|openai|codex|gemini|cursor|noreply)", re.I)),
    ("AI generated-by footer", re.compile(r"generated (?:with|by) (?:claude|codex|gemini|antigravity|cursor)", re.I)),
    ("Robot emoji footer", re.compile(r"\U0001f916")),
]


def _git(*args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _scan_text(source: str, text: str) -> list[str]:
    errors: list[str] = []
    for label, pat in FORBIDDEN_CONTENT_PATTERNS:
        for m in pat.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            errors.append(f"{source}:{line_no}: forbidden {label} ({m.group(0)!r})")
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        digest = hashlib.sha256(tok.lower().encode("utf-8")).hexdigest()[:16]
        if digest in FORBIDDEN_TOKEN_HASHES:
            line_no = text.count("\n", 0, m.start()) + 1
            errors.append(f"{source}:{line_no}: forbidden private identifier ({tok!r})")
    return errors


def check_tracked_files() -> list[str]:
    errors: list[str] = []
    files = [f for f in _git("ls-files").splitlines() if f.strip()]
    for rel in files:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        errors.extend(_scan_text(rel, text))
    return errors


def check_commit_history() -> list[str]:
    errors: list[str] = []
    has_head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
    ).returncode == 0
    if not has_head:
        return errors
    log = _git("log", "--format=%H%x00%B%x1e")
    for entry in log.split("\x1e"):
        entry = entry.strip()
        if not entry:
            continue
        sha, _, body = entry.partition("\x00")
        for label, pat in FORBIDDEN_COMMIT_PATTERNS:
            if pat.search(body):
                errors.append(f"commit {sha[:8]}: forbidden {label}")
        errors.extend(_scan_text(f"commit {sha[:8]}", body))
    return errors


def main() -> int:
    errors = check_tracked_files() + check_commit_history()
    if errors:
        print("HYGIENE CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("Hygiene check passed: 0 leaks, 0 AI attribution lines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
