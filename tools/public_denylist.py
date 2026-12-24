"""Refuse commits that would put the real rack's details into the repo.

The repo is public and uses only the fictional Base rack, so the real rack's
details (addresses, paths, hostnames) must not be committed. The strings to
refuse are listed OUTSIDE the repo, one regular expression per line, in
``~/.config/ops-desk/public-denylist`` (or the file named by
``OPS_DESK_PUBLIC_DENYLIST``). Committing that list would publish exactly
the strings it protects. Blank lines and lines starting with ``#`` are
ignored.

Started as a copy of opnsense-agent's tools/public_denylist.py. Besides the
path, the environment variable and the wording, it differs in three ways that
the original lacks: it scans files that are not UTF-8, it fails closed on read
errors other than a vanished file, and it fails when the environment variable
names a missing file. Keep these in mind when syncing fixes between the two.

Run by pre-commit at two stages:
- ``pre-commit``: pre-commit passes the staged files (it stashes unstaged
  changes first, so their contents are what will be committed);
- ``commit-msg``: pre-commit passes the commit message file.

No denylist file at the default path means nothing to check: a fresh clone
without the owner's list (and CI) passes, and the hook says it was skipped. A
file named by the environment variable must exist, so a typo there can't turn
the guard off.

Files are scanned even when they are not valid UTF-8: a lenient UTF-8 decode
always, plus the same with NUL bytes removed, which exposes ASCII text in
UTF-16 and UTF-32. Only a file that vanished is skipped; any other read error
fails.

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


def decodings(data: bytes) -> list[str]:
    """Every reading of `data` worth scanning.

    errors="replace" keeps the ASCII a hostname or address is made of, even
    when other bytes are not UTF-8. In UTF-16 and UTF-32 (with or without a
    byte-order mark) each ASCII character is padded with NUL bytes, so a file
    with NULs in it is also read with them removed. Non-ASCII text in those
    encodings is not recovered; real-rack details are ASCII.
    """
    texts = [data.decode("utf-8", errors="replace")]
    if b"\0" in data:
        texts.append(data.replace(b"\0", b"").decode("utf-8", errors="replace"))
    return texts


def main(argv: Sequence[str] | None = None) -> int:
    files = list(sys.argv[1:] if argv is None else argv)
    path = denylist_path()
    if not path.is_file():
        if os.environ.get(ENV_VAR):
            print(f"public-denylist: {ENV_VAR} names {path}, which is not a file.", file=sys.stderr)
            return 1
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
            data = Path(name).read_bytes()
        except FileNotFoundError:
            continue  # vanished file: nothing to leak
        except OSError as e:
            # Failing closed: a file the guard can't read is a file it can't clear.
            print(f"public-denylist: cannot read {name}: {e.strerror}", file=sys.stderr)
            found = True
            continue
        matches: set[Match] = set()
        for text in decodings(data):
            matches.update(find_matches(text, patterns))
        for match in sorted(matches, key=lambda m: (m.line, m.pattern_index)):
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
