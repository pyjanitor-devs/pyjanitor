"""Tests for pull-request and release-time changelog validation."""

import subprocess
import sys
from difflib import unified_diff
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_changelog.py"
_SPEC = spec_from_file_location("validate_changelog", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
validate_changelog_diff = _MODULE.validate_changelog_diff


def _diff(base: str, head: str) -> str:
    """Build a zero-context diff matching the CI validator's input."""

    return "".join(
        unified_diff(
            base.splitlines(keepends=True),
            head.splitlines(keepends=True),
            fromfile="a/CHANGELOG.md",
            tofile="b/CHANGELOG.md",
            n=0,
        )
    )


def test_accepts_entry_under_unreleased():
    """Accept a new entry in the unreleased section."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    head = base.replace("## [Unreleased]\n", "## [Unreleased]\n\n- New feature.\n")

    assert validate_changelog_diff(base, head, _diff(base, head)) == []


def test_cli_validates_whole_pr_through_merge_commit(tmp_path, monkeypatch):
    """The entry may sit in an earlier commit; HEAD^1..HEAD covers the PR.

    GitHub checks out a pull request as a merge commit into the base branch,
    so the first parent is the base tip and the diff spans every PR commit.
    """

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    changelog = tmp_path / "CHANGELOG.md"
    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    changelog.write_text(base)
    git("init", "-b", "dev")
    git("config", "user.email", "ci@example.test")
    git("config", "user.name", "ci")
    git("add", ".")
    git("commit", "-m", "base")
    git("checkout", "-b", "pr")
    changelog.write_text(base.replace("[Unreleased]\n", "[Unreleased]\n\n- Entry.\n"))
    git("commit", "-am", "entry")
    (tmp_path / "later.txt").write_text("later")
    git("add", ".")
    git("commit", "-m", "later commit without changelog change")
    git("checkout", "dev")
    (tmp_path / "other.txt").write_text("dev moved")
    git("add", ".")
    git("commit", "-m", "dev moves on")
    git("checkout", "--detach", "dev")
    git("merge", "--no-ff", "pr", "-m", "merge ref")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate_changelog", "--base", "HEAD^1", "--head", "HEAD", "--require-entry"],
    )
    _MODULE.main()

    # The same range fails once the PR carries no entry at all.
    git("checkout", "dev")
    git("checkout", "-b", "empty")
    (tmp_path / "docs.txt").write_text("docs")
    git("add", ".")
    git("commit", "-m", "docs only")
    git("checkout", "--detach", "dev")
    git("merge", "--no-ff", "empty", "-m", "merge ref")
    with pytest.raises(SystemExit, match="no entry added under"):
        _MODULE.main()


def test_rejects_new_entry_under_versioned_section():
    """Reject a new entry added under a released version."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    head = base.replace(
        "## [v1.0.0] - 2026-01-01\n", "## [v1.0.0] - 2026-01-01\n\n- Misfiled entry.\n"
    )

    errors = validate_changelog_diff(base, head, _diff(base, head))

    assert errors == [
        "CHANGELOG.md:7: entry added under [v1.0.0]; "
        "new entries must be under [Unreleased]"
    ]


def test_reproduces_release_race():
    """Catch an entry stranded under a version after release rotation."""

    base = (
        "# Changelog\n\n## [Unreleased]\n\n## [v1.1.0] - 2026-10-25\n\n"
        "- entry1\n\n[Unreleased]: https://example.test/v1.1.0...HEAD\n"
    )
    head = base.replace("- entry1\n", "- entry1\n- entry2\n")

    errors = validate_changelog_diff(base, head, _diff(base, head))

    assert errors == [
        "CHANGELOG.md:8: entry added under [v1.1.0]; "
        "new entries must be under [Unreleased]"
    ]


def test_allows_explicit_backfill_override():
    """Allow an explicit manual override for historical backfills."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    head = base.replace(
        "## [v1.0.0] - 2026-01-01\n",
        "## [v1.0.0] - 2026-01-01\n\n- Backfill.\n",
    )

    assert (
        validate_changelog_diff(
            base,
            head,
            _diff(base, head),
            allow_backfill=True,
        )
        == []
    )


def test_allows_typo_fix_in_historical_section():
    """Allow a paired typo replacement in an old release section."""

    base = (
        "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n\n- recive data\n"
    )
    head = base.replace("- recive data", "- receive data")

    assert validate_changelog_diff(base, head, _diff(base, head)) == []


def test_does_not_exempt_new_entry_matching_unreleased_text():
    """Do not exempt a new entry based only on matching text."""

    base = (
        "# Changelog\n\n## [Unreleased]\n\n- Shared wording.\n\n"
        "## [v1.0.0] - 2026-01-01\n"
    )
    head = base.replace(
        "## [v1.0.0] - 2026-01-01\n",
        "## [v1.0.0] - 2026-01-01\n\n- Shared wording.\n",
    )

    assert validate_changelog_diff(base, head, _diff(base, head))


def test_accepts_link_definition_updates():
    """Ignore comparison-link definition changes."""

    base = "# Changelog\n\n## [Unreleased]\n\n[Unreleased]: https://example.test/v1...HEAD\n"
    head = base.replace("v1...HEAD", "v2...HEAD")

    assert validate_changelog_diff(base, head, _diff(base, head)) == []


def test_handles_added_line_starting_with_double_plus():
    """Parse added content beginning with two plus signs."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    head = base.replace(
        "## [v1.0.0] - 2026-01-01\n", "## [v1.0.0] - 2026-01-01\n\n++ Misfiled.\n"
    )

    assert validate_changelog_diff(base, head, _diff(base, head))


def test_rejects_colored_or_unparsed_diff():
    """Fail closed for colored or otherwise unparseable diffs."""

    base = "# Changelog\n\n## [Unreleased]\n"
    colored = "\x1b[1mdiff --git a/CHANGELOG.md b/CHANGELOG.md\x1b[m\n"

    with pytest.raises(ValueError, match="colored"):
        validate_changelog_diff(base, base, colored)

    with pytest.raises(ValueError, match="could not parse"):
        validate_changelog_diff(base, base, "+- Misfiled\n")


def test_main_uses_base_and_head_revisions(monkeypatch):
    """Read both revisions and request an uncolored git diff."""

    calls = []

    class Result:
        """Minimal subprocess result for the command mock."""

        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(command, **kwargs):
        """Return changelog text or an empty diff for each mocked command."""

        calls.append(command)
        if command[1] == "show":
            return Result("# Changelog\n\n## [Unreleased]\n")
        return Result("")

    monkeypatch.setattr(_MODULE.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys, "argv", ["validate_changelog", "--base", "base", "--head", "head"]
    )

    _MODULE.main()

    assert calls == [
        ["git", "show", "head:CHANGELOG.md"],
        ["git", "show", "base:CHANGELOG.md"],
        [
            "git",
            "diff",
            "--no-color",
            "--unified=0",
            "--no-ext-diff",
            "base",
            "head",
            "--",
            "CHANGELOG.md",
        ],
    ]


def test_does_not_require_entry_by_default():
    """Leave the entry requirement off unless it is requested."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"

    assert validate_changelog_diff(base, base, "") == []


def test_require_entry_rejects_missing_entry():
    """Report a pull request that leaves the changelog untouched."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"

    errors = validate_changelog_diff(base, base, "", require_entry=True)

    assert len(errors) == 1
    assert "no entry added under [Unreleased]" in errors[0]
    assert "skip-changelog" in errors[0]


def test_require_entry_accepts_entry_under_unreleased():
    """Accept a pull request that adds an entry to the unreleased section."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    head = base.replace("## [Unreleased]\n", "## [Unreleased]\n\n- New feature.\n")

    assert (
        validate_changelog_diff(base, head, _diff(base, head), require_entry=True) == []
    )


def test_require_entry_rejects_edit_to_historical_section_only():
    """A typo fix in a released section is not an entry for this pull request."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n\n- Typo.\n"
    head = base.replace("Typo", "Fixed")

    errors = validate_changelog_diff(base, head, _diff(base, head), require_entry=True)

    assert len(errors) == 1
    assert "no entry added under [Unreleased]" in errors[0]


def test_require_entry_rejects_link_definition_only_change():
    """Structural changes such as link definitions do not count as entries."""

    base = "# Changelog\n\n## [Unreleased]\n\n[Unreleased]: https://x/a...b\n"
    head = base.replace("a...b", "a...c")

    errors = validate_changelog_diff(base, head, _diff(base, head), require_entry=True)

    assert len(errors) == 1


def test_main_passes_require_entry(monkeypatch):
    """Fail the command when the flag is set and no entry was added."""

    class Result:
        """Minimal subprocess result for the command mock."""

        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(command, **kwargs):
        """Return changelog text or an empty diff for each mocked command."""

        if command[1] == "show":
            return Result("# Changelog\n\n## [Unreleased]\n")
        return Result("")

    monkeypatch.setattr(_MODULE.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate_changelog", "--base", "base", "--head", "head", "--require-entry"],
    )

    with pytest.raises(SystemExit, match="no entry added under"):
        _MODULE.main()
