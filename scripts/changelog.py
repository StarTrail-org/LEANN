#!/usr/bin/env python3
"""Assemble docs/CHANGELOG.md from per-pull-request fragments in docs/changelog.d/.

Why fragments: CHANGELOG.md is append-only, so two pull requests that both add an
entry touch the same lines and conflict even when their code does not overlap.
One file per pull request removes the shared path entirely. docs/changelog.d/README.md
has the full rationale, including why the merge=union driver tried in #504 was not
enough.

Commands:

  check [--changed-files F ...]
      Validate every fragment: filename shape, heading shape, filename date equal to
      heading date, at least one bullet, no duplicate heading already in CHANGELOG.md.
      With --changed-files, also reject a change that edits CHANGELOG.md directly
      without consuming fragments, which is what CI runs on a pull request.

  release [--date YYYY-MM-DD]
      Append every fragment to CHANGELOG.md in date order, oldest first, and delete
      the fragments it consumed.

  --self-test
      Run the unit checks for this script's own parsing and assembly.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date as date_cls
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = REPO_ROOT / "docs" / "CHANGELOG.md"
FRAGMENT_DIR = REPO_ROOT / "docs" / "changelog.d"

# <YYYY-MM-DD>-<slug>.md -- the slug keeps two same-day fragments apart and makes
# the file recognisable in a diff.
FILENAME_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-([a-z0-9][a-z0-9-]*)\.md$")
HEADING_RE = re.compile(r"^## (\d{4}-\d{2}-\d{2}): (.+)$")


class FragmentError(Exception):
    """A fragment that cannot be released as written."""


def parse_fragment(path: Path, text: str) -> tuple[date_cls, str, str]:
    """Return (date, heading line, body) for one fragment, or raise FragmentError.

    The filename and the heading both carry the date deliberately: the filename so
    ordering needs no parsing, the heading so the released entry reads correctly on
    its own. They must agree, because a copy-pasted fragment that keeps the old
    heading would otherwise release under the wrong date.
    """
    name_match = FILENAME_RE.match(path.name)
    if not name_match:
        raise FragmentError(
            f"{path.name}: name must be <YYYY-MM-DD>-<lowercase-slug>.md, "
            "for example 2026-12-07-hnsw-swig-type-table.md"
        )
    year, month, day, _slug = name_match.groups()
    try:
        file_date = date_cls(int(year), int(month), int(day))
    except ValueError as exc:
        raise FragmentError(f"{path.name}: {exc}") from exc

    lines = text.splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        raise FragmentError(f"{path.name}: file is empty")

    heading_match = HEADING_RE.match(lines[first])
    if not heading_match:
        raise FragmentError(
            f"{path.name}: first line must be '## YYYY-MM-DD: summary', got {lines[first]!r}"
        )
    heading_date, summary = heading_match.groups()
    if heading_date != file_date.isoformat():
        raise FragmentError(
            f"{path.name}: heading date {heading_date} does not match the filename date "
            f"{file_date.isoformat()}"
        )
    if not summary.strip():
        raise FragmentError(f"{path.name}: heading has no summary")

    body = "\n".join(lines[first + 1 :]).strip("\n")
    if not any(line.lstrip().startswith(("-", "*")) for line in body.splitlines()):
        raise FragmentError(f"{path.name}: needs at least one '- ' bullet describing the change")
    return file_date, lines[first], body


def load_fragments(fragment_dir: Path = FRAGMENT_DIR) -> list[tuple[date_cls, Path, str, str]]:
    """Every fragment, oldest first, ties broken by filename so the order is stable."""
    found = []
    errors = []
    for path in sorted(fragment_dir.glob("*.md")):
        if path.name == "README.md":
            continue
        try:
            file_date, heading, body = parse_fragment(path, path.read_text(encoding="utf-8"))
        except FragmentError as exc:
            errors.append(str(exc))
            continue
        found.append((file_date, path, heading, body))
    if errors:
        raise FragmentError("\n".join(errors))
    return sorted(found, key=lambda item: (item[0], item[1].name))


def render(fragments: list[tuple[date_cls, Path, str, str]]) -> str:
    """The text to append to CHANGELOG.md for these fragments."""
    blocks = [f"{heading}\n\n{body}".rstrip() for _d, _p, heading, body in fragments]
    return "\n\n".join(blocks)


def append_to_changelog(changelog_text: str, addition: str) -> str:
    """Append one blank line then the addition, leaving a single trailing newline."""
    if not addition:
        return changelog_text
    return changelog_text.rstrip("\n") + "\n\n" + addition.strip("\n") + "\n"


def existing_headings(changelog_text: str) -> set[str]:
    return {line for line in changelog_text.splitlines() if line.startswith("## ")}


def cmd_check(changed_files: list[str] | None) -> int:
    problems: list[str] = []
    try:
        fragments = load_fragments()
    except FragmentError as exc:
        print(exc, file=sys.stderr)
        return 1

    changelog_text = CHANGELOG.read_text(encoding="utf-8") if CHANGELOG.exists() else ""
    already = existing_headings(changelog_text)
    for _d, path, heading, _body in fragments:
        if heading in already:
            problems.append(
                f"{path.name}: CHANGELOG.md already has this heading; it was probably "
                "released already -- delete the fragment or change its summary"
            )

    if changed_files:
        touches_changelog = any(Path(f).as_posix() == "docs/CHANGELOG.md" for f in changed_files)
        touches_fragments = any(
            Path(f).as_posix().startswith("docs/changelog.d/") and not Path(f).name == "README.md"
            for f in changed_files
        )
        if touches_changelog and not touches_fragments:
            problems.append(
                "docs/CHANGELOG.md is assembled at release time and must not be edited "
                "in a pull request: add docs/changelog.d/<YYYY-MM-DD>-<slug>.md instead. "
                "See docs/changelog.d/README.md. A release change is exempt because it "
                "consumes fragments in the same commit."
            )

    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    print(f"changelog: {len(fragments)} fragment(s) OK")
    return 0


def cmd_release() -> int:
    try:
        fragments = load_fragments()
    except FragmentError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not fragments:
        print("changelog: no fragments to release")
        return 0

    changelog_text = CHANGELOG.read_text(encoding="utf-8")
    already = existing_headings(changelog_text)
    clashes = [path.name for _d, path, heading, _b in fragments if heading in already]
    if clashes:
        print(
            "error: CHANGELOG.md already contains the heading of: " + ", ".join(clashes),
            file=sys.stderr,
        )
        return 1

    CHANGELOG.write_text(append_to_changelog(changelog_text, render(fragments)), encoding="utf-8")
    for _d, path, _h, _b in fragments:
        path.unlink()
    print(
        f"changelog: released {len(fragments)} fragment(s) into {CHANGELOG.relative_to(REPO_ROOT)}"
    )
    for _d, _path, heading, _b in fragments:
        print(f"  {heading}")
    return 0


def self_test() -> int:
    import tempfile

    fails: list[str] = []

    def check(label: str, got, want) -> None:
        if got != want:
            fails.append(f"{label}: got {got!r}, want {want!r}")

    def raises(label: str, path_name: str, text: str, needle: str) -> None:
        try:
            parse_fragment(Path(path_name), text)
        except FragmentError as exc:
            if needle not in str(exc):
                fails.append(f"{label}: message {str(exc)!r} lacks {needle!r}")
        else:
            fails.append(f"{label}: expected FragmentError")

    good = "## 2026-12-07: A thing changed\n\n- It was broken.\n- Now it is not.\n"
    d, heading, body = parse_fragment(Path("2026-12-07-a-thing.md"), good)
    check("date parsed", d, date_cls(2026, 12, 7))
    check("heading parsed", heading, "## 2026-12-07: A thing changed")
    check("body parsed", body, "- It was broken.\n- Now it is not.")

    # Leading blank lines are tolerated; the heading still has to be the first
    # non-blank line, and its date still has to match the filename.
    _d2, h2, _b = parse_fragment(Path("2026-12-07-x.md"), "\n\n" + good)
    check("leading blanks tolerated", h2, "## 2026-12-07: A thing changed")

    raises("bad filename", "nope.md", good, "must be <YYYY-MM-DD>")
    raises("uppercase slug", "2026-12-07-Bad.md", good, "must be <YYYY-MM-DD>")
    raises("impossible date", "2026-02-30-x.md", good, "day is out of range")
    raises("empty", "2026-12-07-x.md", "   \n\n", "file is empty")
    raises("no heading", "2026-12-07-x.md", "Just prose\n", "first line must be")
    raises(
        "date mismatch",
        "2026-12-08-x.md",
        good,
        "does not match the filename date",
    )
    raises("no bullets", "2026-12-07-x.md", "## 2026-12-07: S\n\nprose only\n", "at least one")

    # Ordering is by date, then filename, so same-day fragments are deterministic.
    with tempfile.TemporaryDirectory() as td:
        dir_ = Path(td)
        for name, day in [
            ("2026-12-07-b.md", "2026-12-07"),
            ("2026-12-07-a.md", "2026-12-07"),
            ("2026-11-01-z.md", "2026-11-01"),
        ]:
            (dir_ / name).write_text(f"## {day}: {name}\n\n- x\n", encoding="utf-8")
        (dir_ / "README.md").write_text("not a fragment\n", encoding="utf-8")
        got = [p.name for _d, p, _h, _b in load_fragments(dir_)]
        check(
            "ordered by date then name",
            got,
            ["2026-11-01-z.md", "2026-12-07-a.md", "2026-12-07-b.md"],
        )

    # Assembly keeps one blank line between entries and one trailing newline.
    frags = [
        (date_cls(2026, 11, 1), Path("2026-11-01-z.md"), "## 2026-11-01: Z", "- one"),
        (date_cls(2026, 12, 7), Path("2026-12-07-a.md"), "## 2026-12-07: A", "- two"),
    ]
    out = append_to_changelog("# Changelog\n\n## 2026-10-01: Old\n\n- zero\n", render(frags))
    check(
        "assembled text",
        out,
        "# Changelog\n\n## 2026-10-01: Old\n\n- zero\n\n"
        "## 2026-11-01: Z\n\n- one\n\n## 2026-12-07: A\n\n- two\n",
    )
    check("single trailing newline", out.endswith("- two\n") and not out.endswith("\n\n"), True)
    check("no addition is a no-op", append_to_changelog("# C\n", ""), "# C\n")
    check(
        "existing headings found",
        existing_headings("## a\ntext\n## b\n"),
        {"## a", "## b"},
    )

    for f in fails:
        print(f"FAIL  {f}")
    print(f"\n{len(fails)} failure(s)" if fails else "changelog self-test: OK")
    return 1 if fails else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="command")
    check_parser = sub.add_parser("check", help="validate fragments")
    check_parser.add_argument(
        "--changed-files",
        nargs="*",
        default=None,
        help="paths changed by this pull request; rejects a direct CHANGELOG.md edit",
    )
    sub.add_parser("release", help="assemble fragments into CHANGELOG.md")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if args.command == "check":
        return cmd_check(args.changed_files)
    if args.command == "release":
        return cmd_release()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
