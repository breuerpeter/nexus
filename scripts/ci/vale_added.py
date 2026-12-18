#!/usr/bin/env python3
"""Vale on the lines a branch adds: the check CI's vale-changed makes with reviewdog, run before the push.

Every alert, a suggestion included, on a line the branch adds to a Markdown or Python file fails the check, and
an alert on a line the branch never touched does not, so the alerts main still carries stay out of the way. The
lines are the working tree's against the merge base with ``origin/main``, or with ``--base``. The pre-commit hook
``vale-added`` runs it, so ``uvx pre-commit run -a`` runs it too.

    python3 scripts/ci/vale_added.py
    python3 scripts/ci/vale_added.py --base origin/main
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# The files Vale reads, as .vale.ini scopes them, but the changelog release-please writes, as CI's glob leaves it out.
SUFFIXES = {".md", ".py"}
EXCLUDED = {"CHANGELOG.md"}
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_STRIPPED_GIT_ENV = frozenset(
    {
        "GIT_LITERAL_PATHSPECS",
        "GIT_GLOB_PATHSPECS",
        "GIT_NOGLOB_PATHSPECS",
        "GIT_ICASE_PATHSPECS",
        "GIT_DIFF_OPTS",
        "GIT_EXTERNAL_DIFF",
    }
)


def _git(*args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _STRIPPED_GIT_ENV}
    # Capture bytes and decode directly so CPython's text-mode universal newlines never turn bare CR into LF.
    return subprocess.run(["git", *args], env=env, capture_output=True, check=True).stdout.decode("utf-8")


_GIT_ESCAPES = {
    "a": b"\a",
    "b": b"\b",
    "f": b"\f",
    "n": b"\n",
    "r": b"\r",
    "t": b"\t",
    "v": b"\v",
    "\\": b"\\",
    '"': b'"',
}


def _decode_dst_header(header: str) -> str:
    """Decode the path from a unified diff ``+++ `` header, including Git C-quoted filenames."""
    raw = header[4:].removesuffix("\t")
    if raw.startswith('"') and raw.endswith('"'):
        out = bytearray()
        i, body = 0, raw[1:-1]
        while i < len(body):
            if body[i] == "\\" and i + 1 < len(body):
                nxt = body[i + 1]
                if nxt in _GIT_ESCAPES:
                    out.extend(_GIT_ESCAPES[nxt])
                    i += 2
                elif i + 3 < len(body) and all(c in "01234567" for c in body[i + 1 : i + 4]):
                    out.append(int(body[i + 1 : i + 4], 8))
                    i += 4
                else:
                    raise RuntimeError(f"unrecognized escape in diff header: {header!r}")
            else:
                out.extend(body[i].encode("utf-8"))
                i += 1
        return out.decode("utf-8")
    return raw


def _parse_diff(diff: str) -> dict[str, set[int]]:
    """Parse unified diff output into added 1-based line numbers by repository-relative path."""
    lines: dict[str, set[int]] = {}
    path: str | None = None
    old_rem = 0
    new_rem = 0
    dst_line = 0
    # Split on LF only: git counts LF-delimited lines, whereas str.splitlines() also splits on \f and U+2028/U+2029.
    for line in diff.split("\n"):
        if old_rem > 0 or new_rem > 0:
            if line.startswith("+"):
                if path is not None:
                    lines.setdefault(path, set()).add(dst_line)
                dst_line += 1
                new_rem -= 1
            elif line.startswith("-"):
                old_rem -= 1
            elif line.startswith(" ") or line == "":
                dst_line += 1
                old_rem -= 1
                new_rem -= 1
            continue
        if line.startswith("diff --git "):
            path = None
        elif line.startswith("+++ "):
            decoded = _decode_dst_header(line)
            if decoded == "/dev/null":
                path = None
            elif decoded.startswith("b/"):
                candidate = decoded[2:]
                path = candidate if Path(candidate).name not in EXCLUDED else None
            else:
                raise RuntimeError(f"unrecognized diff header: {line!r}")
        elif hunk := HUNK.match(line):
            old_rem = int(hunk.group(2)) if hunk.group(2) is not None else 1
            dst_line = int(hunk.group(3))
            new_rem = int(hunk.group(4)) if hunk.group(4) is not None else 1
    return {p: ls for p, ls in lines.items() if ls}


def added_lines(base: str) -> dict[str, set[int]]:
    """The lines the working tree adds to each Markdown or Python file against the merge base with ``base``, by
    path: a new or typechanged file's every line, and a changed file's added ones.
    """
    merge_base = _git("merge-base", base, "HEAD").strip()
    diff = _git(
        "-c",
        "core.quotePath=false",
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "diff.interHunkContext=0",
        "-c",
        "diff.suppressBlankEmpty=false",
        "diff",
        "-U0",
        "--no-color",
        "--no-ext-diff",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--diff-filter=AMRT",
        merge_base,
        "--",
        *(f"*{s}" for s in SUFFIXES),
    )
    return _parse_diff(diff)


def alerts_on(lines: dict[str, set[int]]) -> list[str]:
    """Vale's alerts on the ``lines`` of each file, one line each: the path, the line and column, the severity, the
    message and the rule.
    """
    if not lines:
        return []
    run = subprocess.run(["vale", "--output=JSON", *lines], check=False, capture_output=True, encoding="utf-8")
    if run.returncode not in (0, 1) or not run.stdout.strip():  # 1 is Vale's exit on an error-level alert
        sys.exit(f"vale failed: {run.stderr.strip() or run.stdout.strip()}")
    out = []
    for reported, found in json.loads(run.stdout).items():
        path = str(Path(reported).resolve().relative_to(Path.cwd()))
        for alert in found:
            if alert["Line"] in lines.get(path, ()):
                out.append((path, alert["Line"], alert["Span"][0], alert["Severity"], alert["Message"], alert["Check"]))
    return [
        f"{path}:{line}:{col}  {severity}  {message}  ({check})"
        for path, line, col, severity, message, check in sorted(out)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/main", help="the branch the diff is against, origin/main by default")
    args = parser.parse_args()
    if shutil.which("vale") is None:
        sys.exit("vale is not installed: see docs/guide/contributing/documentation.md, then run `vale sync` once")
    found = alerts_on(added_lines(args.base))
    for line in found:
        print(line)
    if found:
        print(f"{len(found)} vale alert(s) on lines the branch adds: CI's vale-changed fails on each", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
