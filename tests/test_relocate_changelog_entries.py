"""Tests for moving changelog entries stranded under a released version."""

import subprocess
import sys
from difflib import unified_diff
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = spec_from_file_location(
    "relocate_changelog_entries", _SCRIPTS / "relocate_changelog_entries.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
relocate_entries = _MODULE.relocate_entries

import validate_changelog  # noqa: E402

_BASE = (
    "# Changelog\n\n## [Unreleased]\n\n"
    "## [v1.1.0] - 2026-02-01\n\n- released two.\n\n"
    "## [v1.0.0] - 2026-01-01\n\n- released one.\n"
)


def _diff(base: str, head: str) -> str:
    """Build a zero-context diff matching the validator's input."""

    return "".join(
        unified_diff(
            base.splitlines(keepends=True),
            head.splitlines(keepends=True),
            fromfile="a/CHANGELOG.md",
            tofile="b/CHANGELOG.md",
            n=0,
        )
    )


def _relocate(base: str, head: str) -> tuple[str, list[str]]:
    """Run the relocation on a base and head changelog."""

    return relocate_entries(base, head, _diff(base, head))


def test_moves_stranded_entry_to_unreleased():
    """An entry added under a released version moves to the top of Unreleased."""

    head = _BASE.replace("- released two.\n", "- released two.\n- stranded.\n")

    text, moved = _relocate(_BASE, head)

    assert moved == ["- stranded."]
    assert text == _BASE.replace(
        "## [Unreleased]\n\n", "## [Unreleased]\n\n- stranded.\n\n", 1
    )


def test_result_passes_the_validator():
    """The repaired changelog has nothing left for the validator to reject."""

    head = _BASE.replace("- released two.\n", "- released two.\n- stranded.\n")

    text, _ = _relocate(_BASE, head)

    errors = validate_changelog.validate_changelog_diff(_BASE, text, _diff(_BASE, text))
    assert errors == []


def test_keeps_existing_unreleased_entries_after_moved_ones():
    """Moved entries go above entries that are already pending."""

    base = _BASE.replace("## [Unreleased]\n\n", "## [Unreleased]\n\n- pending.\n\n", 1)
    head = base.replace("- released two.\n", "- released two.\n- stranded.\n")

    text, moved = _relocate(base, head)

    assert moved == ["- stranded."]
    assert "## [Unreleased]\n\n- stranded.\n- pending.\n\n## [v1.1.0]" in text


def test_moves_several_entries_in_order():
    """Entries from different released sections keep their order."""

    head = _BASE.replace("- released two.\n", "- released two.\n- first.\n").replace(
        "- released one.\n", "- released one.\n- second.\n"
    )

    text, moved = _relocate(_BASE, head)

    assert moved == ["- first.", "- second."]
    assert "## [Unreleased]\n\n- first.\n- second.\n\n## [v1.1.0]" in text


def test_moves_a_multi_line_entry_together():
    """Continuation lines of a stranded entry move with it."""

    head = _BASE.replace(
        "- released two.\n", "- released two.\n- stranded\n  continued here.\n"
    )

    text, moved = _relocate(_BASE, head)

    assert moved == ["- stranded", "  continued here."]
    assert "## [Unreleased]\n\n- stranded\n  continued here.\n\n" in text
    assert "- released two.\n\n## [v1.0.0]" in text


def test_does_not_leave_a_double_blank_line():
    """Removing an entry that sat in its own paragraph keeps one blank line."""

    head = _BASE.replace("- released two.\n", "- released two.\n\n- stranded.\n")

    text, _ = _relocate(_BASE, head)

    assert "\n\n\n" not in text


def test_does_not_duplicate_an_entry_already_in_unreleased():
    """A stranded line that is also pending is removed, not added twice."""

    base = _BASE.replace("## [Unreleased]\n\n", "## [Unreleased]\n\n- same.\n\n", 1)
    head = base.replace("- released two.\n", "- released two.\n- same.\n")

    text, moved = _relocate(base, head)

    assert moved == ["- same."]
    assert text == base


def test_leaves_a_typo_fix_in_history_alone():
    """A paired edit inside a released section is not an entry to move."""

    head = _BASE.replace("- released one.", "- released one, fixed.")

    text, moved = _relocate(_BASE, head)

    assert moved == []
    assert text == head


def test_does_nothing_without_stranded_entries():
    """A changelog with entries only under Unreleased is returned unchanged."""

    head = _BASE.replace("## [Unreleased]\n\n", "## [Unreleased]\n\n- new.\n\n", 1)

    text, moved = _relocate(_BASE, head)

    assert moved == []
    assert text == head


def test_is_idempotent():
    """Running the relocation on its own output moves nothing."""

    head = _BASE.replace("- released two.\n", "- released two.\n- stranded.\n")
    once, _ = _relocate(_BASE, head)

    twice, moved = _relocate(_BASE, once)

    assert moved == []
    assert twice == once


def test_main_repairs_the_file_in_a_git_repository(tmp_path, monkeypatch, capsys):
    """The command line moves a stranded entry in a real git checkout."""

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(_BASE, encoding="utf-8")
    git("add", "CHANGELOG.md")
    git("commit", "-q", "-m", "release")
    git("tag", "v1.1.0")
    changelog.write_text(
        _BASE.replace("- released two.\n", "- released two.\n- stranded.\n"),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["relocate_changelog_entries.py", "--base", "v1.1.0"]
    )

    _MODULE.main()

    assert "Moved 1 changelog line(s)" in capsys.readouterr().out
    assert changelog.read_text(encoding="utf-8") == _BASE.replace(
        "## [Unreleased]\n\n", "## [Unreleased]\n\n- stranded.\n\n", 1
    )


def test_validator_sees_the_uncommitted_repair(tmp_path, monkeypatch):
    """After the repair, ``--head WORKTREE`` passes and ``--head HEAD`` does not.

    The release job repairs the file but only commits it later, so the
    validation step must read the working tree.
    """

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(_BASE, encoding="utf-8")
    git("add", "CHANGELOG.md")
    git("commit", "-q", "-m", "release")
    git("tag", "v1.1.0")
    changelog.write_text(
        _BASE.replace("- released two.\n", "- released two.\n- stranded.\n"),
        encoding="utf-8",
    )
    git("commit", "-q", "-am", "merge a stale branch")
    monkeypatch.chdir(tmp_path)

    def validate(head: str) -> int:
        monkeypatch.setattr(
            sys,
            "argv",
            ["validate_changelog.py", "--base", "v1.1.0", "--head", head],
        )
        try:
            validate_changelog.main()
        except SystemExit as exc:
            return 1 if exc.code else 0
        return 0

    assert validate("WORKTREE") == 1
    monkeypatch.setattr(sys, "argv", ["relocate", "--base", "v1.1.0"])
    _MODULE.main()

    assert validate("WORKTREE") == 0
    assert validate("HEAD") == 1
