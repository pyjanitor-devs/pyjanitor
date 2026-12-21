"""Re-apply a pull request's changelog entries on top of the latest ``dev``.

Every pull request adds its entry directly under ``## [Unreleased]``, and the
release automation rewrites that spot on each release, so any open pull
request conflicts in ``CHANGELOG.md`` after a release. This script resolves
only that conflict: it takes ``dev``'s changelog and inserts the lines the
pull request added to its ``[Unreleased]`` section at the top of ``dev``'s
``[Unreleased]`` section.

It refuses, and exits non-zero, when the pull request changed the changelog
anywhere else, or removed or edited an entry it did not add. A maintainer
resolves those by hand.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

_UNRELEASED = re.compile(r"^## \[Unreleased\]\s*$")
_SECTION = re.compile(r"^## \[")
_BULLET = re.compile(r"^-\s")


class ChangelogResolveError(ValueError):
    """Raised when the changelog cannot be resolved automatically."""


def _split(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split a changelog into the lines before, in, and after ``[Unreleased]``.

    The heading itself belongs to the lines before.
    """

    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if _UNRELEASED.match(line)]
    if len(starts) != 1:
        raise ChangelogResolveError(
            f"expected exactly one '## [Unreleased]' heading, found {len(starts)}"
        )
    start = starts[0] + 1
    end = next(
        (i for i in range(start, len(lines)) if _SECTION.match(lines[i])),
        len(lines),
    )
    return lines[:start], lines[start:end], lines[end:]


def _trim(lines: list[str]) -> list[str]:
    """Drop blank lines from both ends."""

    first = 0
    last = len(lines)
    while first < last and not lines[first].strip():
        first += 1
    while last > first and not lines[last - 1].strip():
        last -= 1
    return lines[first:last]


def _entries(lines: list[str]) -> list[tuple[str, ...]]:
    """Group lines into entries: a bullet and the lines that continue it."""

    entries: list[list[str]] = []
    for line in lines:
        if _BULLET.match(line) or not entries:
            entries.append([line])
        else:
            entries[-1].append(line)
    return [tuple(_trim(entry)) for entry in entries if _trim(entry)]


def _added_lines(base: list[str], ours: list[str]) -> list[str]:
    """Return the lines ``ours`` added to ``base``, or raise if it did more."""

    chunks: list[list[str]] = []
    matcher = SequenceMatcher(a=base, b=ours, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert":
            raise ChangelogResolveError(
                "the pull request removed or edited existing entries under "
                f"[Unreleased]: {base[i1:i2]!r}"
            )
        chunk = _trim(ours[j1:j2])
        if chunk:
            chunks.append(chunk)
    added: list[str] = []
    for chunk in chunks:
        added.extend(chunk)
    return added


def resolve_changelog(base: str, ours: str, theirs: str) -> str:
    """Return ``theirs`` with the entries ``ours`` added to ``base``.

    Args:
        base: The changelog at the merge base.
        ours: The changelog on the pull request branch.
        theirs: The changelog on ``dev``.

    Returns:
        The merged changelog text.

    Raises:
        ChangelogResolveError: If the pull request changed anything but
            adding lines under ``[Unreleased]``.
    """

    base_before, base_body, base_after = _split(base)
    ours_before, ours_body, ours_after = _split(ours)
    theirs_before, theirs_body, theirs_after = _split(theirs)

    if base_before != ours_before or base_after != ours_after:
        raise ChangelogResolveError(
            "the pull request changed the changelog outside [Unreleased]"
        )

    present = set(_entries(theirs_body))
    added = [
        line
        for entry in _entries(_added_lines(base_body, ours_body))
        if entry not in present
        for line in entry
    ]
    if not added:
        return theirs if theirs.endswith("\n") else theirs + "\n"

    inner = _trim(theirs_body)
    body = ["", *added, *inner]
    if theirs_after:
        body.append("")
    merged = [*theirs_before, *body, *theirs_after]
    return "\n".join(merged) + "\n"


def _git_show(revision: str, path: str) -> str:
    """Return a file's contents at a git revision."""

    return subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def main() -> None:
    """Resolve ``CHANGELOG.md`` in the working tree against ``dev``."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", default="origin/dev", help="revision of dev")
    parser.add_argument(
        "--ours", default="HEAD", help="revision of the pull request branch"
    )
    parser.add_argument("--path", default="CHANGELOG.md")
    args = parser.parse_args()

    merge_base = subprocess.run(
        ["git", "merge-base", args.ours, args.dev],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    try:
        merged = resolve_changelog(
            _git_show(merge_base, args.path),
            _git_show(args.ours, args.path),
            _git_show(args.dev, args.path),
        )
    except ChangelogResolveError as error:
        print(f"Cannot resolve {args.path} automatically: {error}", file=sys.stderr)
        sys.exit(1)
    Path(args.path).write_text(merged, encoding="utf-8")


if __name__ == "__main__":
    main()
