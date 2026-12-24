"""tools/public_denylist.py: the local guard against committing the real rack.

The patterns here are synthetic. The real denylist lives outside the repo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.public_denylist import (
    ENV_VAR,
    Match,
    denylist_path,
    find_matches,
    main,
    parse_denylist,
)

DENYLIST = "# lab details\n\nexample-lab\\.invalid\n10\\.255\\.254\\.\n"


def test_default_path_is_this_repos_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert denylist_path() == Path("~/.config/ops-desk/public-denylist").expanduser()


def test_env_var_overrides_the_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "list"))
    assert denylist_path() == tmp_path / "list"


def test_blank_and_comment_lines_are_skipped_and_numbering_kept() -> None:
    patterns = parse_denylist(DENYLIST)
    assert [number for number, _ in patterns] == [3, 4]


def test_invalid_regex_is_an_error_not_a_skip() -> None:
    with pytest.raises(ValueError, match="line 2"):
        parse_denylist("ok\n(unclosed\n")


def test_matches_report_line_and_pattern() -> None:
    patterns = parse_denylist(DENYLIST)
    text = "fine\nhost = example-lab.invalid\nip 10.255.254.7 and example-lab.invalid\n"
    assert find_matches(text, patterns) == [Match(2, 3), Match(3, 3), Match(3, 4)]


def test_regex_metacharacters_are_honoured() -> None:
    patterns = parse_denylist(DENYLIST)
    # "10.255.254." is escaped, so a look-alike with other separators passes.
    assert find_matches("10x255x254x1", patterns) == []


@pytest.fixture
def denylist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "denylist"
    path.write_text(DENYLIST)
    monkeypatch.setenv(ENV_VAR, str(path))
    return path


def test_main_refuses_a_matching_file_without_echoing_it(
    denylist: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    leaky = tmp_path / "leaky.md"
    leaky.write_text("see https://example-lab.invalid/\n")
    assert main([str(leaky)]) == 1
    err = capsys.readouterr().err
    assert f"{leaky}:1 matches denylist pattern #3" in err
    assert "example-lab" not in err  # names the pattern, never the lab string


def test_main_passes_clean_and_vanished_files(denylist: Path, tmp_path: Path) -> None:
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")
    assert main([str(clean), str(tmp_path / "gone.txt")]) == 0


@pytest.mark.parametrize(
    "payload",
    [
        b"caf\xe9 at example-lab.invalid\n",  # Latin-1: not valid UTF-8
        b"\xff\xfe\x00 example-lab.invalid",  # stray non-UTF-8 bytes
        "host example-lab.invalid\n".encode("utf-16"),  # BOM + NUL-padded text
        "host example-lab.invalid\n".encode("utf-16-le"),  # no BOM
        "host example-lab.invalid\n".encode("utf-16-be"),  # no BOM, big-endian
        "host example-lab.invalid\n".encode("utf-32"),  # BOM, four bytes a char
    ],
)
def test_main_still_scans_files_that_are_not_utf8(
    denylist: Path, tmp_path: Path, payload: bytes
) -> None:
    # Skipping undecodable files would let a non-UTF-8 file carry a real
    # rack detail straight past the guard.
    odd = tmp_path / "odd.txt"
    odd.write_bytes(payload)
    assert main([str(odd)]) == 1


def test_main_fails_on_an_unreadable_path(denylist: Path, tmp_path: Path) -> None:
    # A directory stands in for any read error other than "file is gone".
    assert main([str(tmp_path)]) == 1


def test_main_skips_when_the_default_denylist_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # CI has no copy of the denylist, so a missing default file must pass, loudly.
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    leaky = tmp_path / "leaky.md"
    leaky.write_text("example-lab.invalid\n")
    assert main([str(leaky)]) == 0
    assert "skipped" in capsys.readouterr().err


def test_main_fails_when_the_env_var_names_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Setting the variable says "check against this list"; a typo in it must
    # not quietly turn the guard off.
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "missing"))
    assert main([]) == 1


def test_main_fails_on_a_broken_denylist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = tmp_path / "denylist"
    broken.write_text("(unclosed\n")
    monkeypatch.setenv(ENV_VAR, str(broken))
    assert main([]) == 1
