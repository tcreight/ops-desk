"""Refuse commits that would put the real rack's details into the repo.

The repo is public and uses only the fictional Base rack, so the real rack's
details (addresses, paths, hostnames) must not be committed. The strings to
refuse are listed OUTSIDE the repo, one regular expression per line, in
``~/.config/ops-desk/public-denylist`` (or the file named by
``OPS_DESK_PUBLIC_DENYLIST``). Committing that list would publish exactly
the strings it protects. Blank lines and lines starting with ``#`` are
ignored.

Copied from opnsense-agent's tools/public_denylist.py; only the path, the
environment variable and the wording differ.

Run by pre-commit at two stages:
- ``pre-commit``: pre-commit passes the staged files (it stashes unstaged
  changes first, so their contents are what will be committed);
- ``commit-msg``: pre-commit passes the commit message file.

No denylist file means nothing to check: a fresh clone without the owner's
list passes, and the hook says it was skipped.

The output names the file, line and pattern, not the matching text, so the
hook does not echo the lab detail into terminal logs.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DENYLIST = Path("~/.config/ops-desk/public-denylist")
ENV_VAR = "OPS_DESK_PUBLIC_DENYLIST"


@dataclass(frozen=True)
class Match:
    line: int
    pattern_index: int  # 1-based line number in the denylist file


def parse_denylist(text: str) -> list[tuple[int, re.Pattern[str]]]:
    """Compile each non-blank, non-comment line; keep its denylist line number.

    A pattern that does not compile is an error, not a skip: silently
    dropping it would stop protecting whatever it was meant to catch.
    """
    patterns: list[tuple[int, re.Pattern[str]]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            patterns.append((number, re.compile(line)))
        except re.error as e:
            raise ValueError(f"denylist line {number} is not a valid regex: {e}") from e
    return patterns


def find_matches(text: str, patterns: Sequence[tuple[int, re.Pattern[str]]]) -> list[Match]:
    matches: list[Match] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for pattern_index, pattern in patterns:
            if pattern.search(line):
                matches.append(Match(line_number, pattern_index))
    return matches


def denylist_path() -> Path:
    return Path(os.environ.get(ENV_VAR) or DEFAULT_DENYLIST).expanduser()


def main(argv: Sequence[str] | None = None) -> int:
    files = list(sys.argv[1:] if argv is None else argv)
    path = denylist_path()
    if not path.is_file():
        print(f"public-denylist: {path} not found; skipped.", file=sys.stderr)
        return 0
    try:
        patterns = parse_denylist(path.read_text())
    except ValueError as e:
        print(f"public-denylist: {path}: {e}", file=sys.stderr)
        return 1
    found = False
    for name in files:
        try:
            text = Path(name).read_text(encoding="utf-8")
        except UnicodeDecodeError, OSError:
            continue  # binary or vanished file: nothing textual to leak
        for match in find_matches(text, patterns):
            found = True
            print(
                f"public-denylist: {name}:{match.line} matches denylist pattern "
                f"#{match.pattern_index} ({path})",
                file=sys.stderr,
            )
    if found:
        print(
            "public-denylist: a real-rack detail would be committed. Replace it with a "
            "Base rack example (see AGENTS.md, 'Keep the real rack out of the repo').",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
