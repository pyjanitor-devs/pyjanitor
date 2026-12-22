"""Tests for the changelog conflict resolver."""

import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "resolve_changelog.py"
_SPEC = spec_from_file_location("resolve_changelog", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
sys.modules["resolve_changelog"] = _MODULE
_SPEC.loader.exec_module(_MODULE)
resolve_changelog = _MODULE.resolve_changelog
ChangelogResolveError = _MODULE.ChangelogResolveError

BASE = """# Changelog

## [Unreleased]

-   [DOC] Existing entry. - PR #1

## [v1.0.0] - 2026-01-01

-   [ENH] Old. - PR #0
"""


def _with_entries(text: str, *entries: str) -> str:
    """Insert entries directly under the `[Unreleased]` heading."""

    block = "".join(f"{entry}\n" for entry in entries)
    return text.replace("## [Unreleased]\n\n", f"## [Unreleased]\n\n{block}", 1)


def test_adds_entry_to_a_dev_that_gained_entries():
    """Keep dev's new entries and put the PR's entry on top."""

    ours = _with_entries(BASE, "-   [BUG] Mine. - PR #5")
    theirs = _with_entries(BASE, "-   [ENH] Theirs. - PR #2")

    merged = resolve_changelog(BASE, ours, theirs)

    assert merged == _with_entries(
        BASE, "-   [BUG] Mine. - PR #5", "-   [ENH] Theirs. - PR #2"
    )


def test_adds_entry_after_a_release_moved_the_unreleased_entries():
    """Place the entry under `[Unreleased]`, not under the new release."""

    ours = _with_entries(BASE, "-   [BUG] Mine. - PR #5")
    theirs = (
        "# Changelog\n\n## [Unreleased]\n\n## [v1.1.0] - 2026-02-01\n\n"
        "-   [DOC] Existing entry. - PR #1\n\n"
        "## [v1.0.0] - 2026-01-01\n\n-   [ENH] Old. - PR #0\n"
    )

    merged = resolve_changelog(BASE, ours, theirs)

    assert merged.startswith(
        "# Changelog\n\n## [Unreleased]\n\n-   [BUG] Mine. - PR #5\n\n"
        "## [v1.1.0] - 2026-02-01\n"
    )
    assert merged.count("Mine.") == 1


def test_keeps_the_order_of_several_added_entries():
    """Keep the PR's own entries in the order the PR wrote them."""

    ours = _with_entries(BASE, "-   [BUG] A. - PR #5", "-   [BUG] B. - PR #5")

    merged = resolve_changelog(BASE, ours, BASE)

    assert merged.index("] A.") < merged.index("] B.") < merged.index("Existing")


def test_empty_unreleased_section():
    """Handle an `[Unreleased]` section with no entries on either side."""

    base = "# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-01-01\n"
    ours = base.replace("## [Unreleased]\n", "## [Unreleased]\n\n-   [DOC] Mine.\n")

    merged = resolve_changelog(base, ours, base)

    assert merged == ours


def test_is_idempotent():
    """Resolving twice, or when dev has the entry, changes nothing."""

    ours = _with_entries(BASE, "-   [BUG] Mine. - PR #5")
    once = resolve_changelog(BASE, ours, BASE)

    assert resolve_changelog(BASE, ours, once) == once


def test_multi_line_entry_sharing_lines_with_dev_is_kept_whole():
    """Drop only a whole duplicate entry, never lines shared with another."""

    fence = "    ```python\n    x()\n    ```"
    ours = _with_entries(BASE, f"-   [ENH] mine\n{fence}")
    theirs = _with_entries(BASE, f"-   [ENH] other\n{fence}")

    merged = resolve_changelog(BASE, ours, theirs)

    assert merged == _with_entries(
        BASE, f"-   [ENH] mine\n{fence}", f"-   [ENH] other\n{fence}"
    )


def test_drops_a_whole_entry_dev_already_has():
    """Skip an entry that dev already contains, continuation lines included."""

    entry = "-   [ENH] mine\n    continued"
    ours = _with_entries(BASE, entry)

    assert resolve_changelog(BASE, ours, ours) == ours


def test_refuses_edits_outside_unreleased():
    """Do not guess when the PR changed a released section."""

    ours = BASE.replace("Old.", "Edited.")

    with pytest.raises(ChangelogResolveError, match="outside"):
        resolve_changelog(BASE, ours, BASE)


def test_refuses_to_edit_or_remove_an_existing_entry():
    """Do not guess when the PR rewrote an entry it did not add."""

    ours = BASE.replace("Existing entry.", "Reworded entry.")

    with pytest.raises(ChangelogResolveError, match="existing entries"):
        resolve_changelog(BASE, ours, BASE)


def test_requires_one_unreleased_heading():
    """Fail loudly when the heading is missing."""

    with pytest.raises(ChangelogResolveError, match="Unreleased"):
        resolve_changelog(BASE, BASE, "# Changelog\n")


def _git(cwd: Path, *args: str) -> str:
    """Run git in a test repository."""

    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_command_line_resolves_a_real_merge_conflict(tmp_path):
    """Resolve the conflict git reports when dev gains an entry."""

    _git(tmp_path, "init", "-q", "-b", "dev")
    (tmp_path / "CHANGELOG.md").write_text(BASE)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "checkout", "-qb", "pr")
    (tmp_path / "CHANGELOG.md").write_text(
        _with_entries(BASE, "-   [BUG] Mine. - PR #5")
    )
    _git(tmp_path, "commit", "-qam", "pr")
    _git(tmp_path, "checkout", "-q", "dev")
    (tmp_path / "CHANGELOG.md").write_text(
        _with_entries(BASE, "-   [ENH] Theirs. - PR #2")
    )
    _git(tmp_path, "commit", "-qam", "dev")
    _git(tmp_path, "checkout", "-q", "pr")
    with pytest.raises(subprocess.CalledProcessError):
        _git(tmp_path, "merge", "--no-commit", "--no-ff", "dev")

    subprocess.run(
        [sys.executable, str(_SCRIPT), "--dev", "dev"], cwd=tmp_path, check=True
    )

    text = (tmp_path / "CHANGELOG.md").read_text()
    assert "<<<<<<<" not in text
    assert text.index("Mine.") < text.index("Theirs.") < text.index("Existing")
