"""Move changelog entries stranded under a released version to ``[Unreleased]``.

A pull request that branched before a release can merge cleanly and still land
its changelog line inside the section of a version that has already shipped.
The release validation then rejects the entry, and no later release can be cut
until someone moves it by hand. This script does that move, so the release job
can repair the changelog and carry on.

Only lines that ``validate_changelog.py`` would reject are moved: new lines in a
released section, compared with the previous release. Edits to history, such as
typo fixes, are left alone.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_changelog import misplaced_entries  # noqa: E402

_UNRELEASED = re.compile(r"^## \[Unreleased\]\s*$")
_SECTION = re.compile(r"^## \[")


def relocate_entries(base: str, head: str, diff: str) -> tuple[str, list[str]]:
    """Return the changelog with stranded entries moved, and the moved lines.

    Moved lines keep their order and go to the top of ``[Unreleased]``. A line
    that is already in ``[Unreleased]`` is removed from the released section
    without being added twice.
    """

    numbers = {number for number, _ in misplaced_entries(base, head, diff)}
    if not numbers:
        return head, []

    lines = head.splitlines()
    moved = [lines[number - 1] for number in sorted(numbers)]

    kept: list[str] = []
    removed_since_kept = False
    for number, line in enumerate(lines, start=1):
        if number in numbers:
            removed_since_kept = True
            continue
        if removed_since_kept and not line.strip() and kept and not kept[-1].strip():
            continue  # do not leave a double blank line where entries were
        kept.append(line)
        removed_since_kept = False

    heading = next(
        (index for index, line in enumerate(kept) if _UNRELEASED.match(line)), None
    )
    if heading is None:
        raise ValueError("expected a '## [Unreleased]' heading in the changelog")
    end = next(
        (
            index
            for index in range(heading + 1, len(kept))
            if _SECTION.match(kept[index])
        ),
        len(kept),
    )
    existing = {line for line in kept[heading + 1 : end] if line.strip()}
    new = [line for line in moved if line not in existing]

    if new:
        body_start = heading + 1
        while body_start < end and not kept[body_start].strip():
            body_start += 1
        insertion = list(new)
        if (
            body_start >= end
        ):  # empty [Unreleased]: keep a blank line before the next section
            insertion.append("")
        kept[heading + 1 : body_start] = [""] + insertion
    text = "\n".join(kept)
    if head.endswith("\n"):
        text += "\n"
    return text, moved


def _git_diff_to_worktree(base: str, path: Path) -> str:
    """Return the uncolored diff from a revision to the working-tree file."""

    return subprocess.run(
        [
            "git",
            "diff",
            "--no-color",
            "--unified=0",
            "--no-ext-diff",
            base,
            "--",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def main() -> None:
    """Move stranded entries in the changelog file, in place."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="previous release revision, such as v0.32.90"
    )
    parser.add_argument("--path", default="CHANGELOG.md", type=Path)
    args = parser.parse_args()

    head = args.path.read_text(encoding="utf-8")
    base = subprocess.run(
        ["git", "show", f"{args.base}:{args.path.as_posix()}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    updated, moved = relocate_entries(
        base, head, _git_diff_to_worktree(args.base, args.path)
    )
    if not moved:
        print("No changelog entries to move.")
        return
    args.path.write_text(updated, encoding="utf-8")
    print(f"Moved {len(moved)} changelog line(s) to [Unreleased]:")
    for line in moved:
        print(f"  {line[:100]}")


if __name__ == "__main__":
    main()
