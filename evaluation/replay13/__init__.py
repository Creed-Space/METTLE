"""Verify frozen Suite 13 inputs before offline recomputation."""

import csv
import hashlib
from pathlib import Path

# Public SHA-256 pin for the frozen file catalogue.
MANIFEST = "e30da316628a589ed1b1c19bf6209110e06b73ed41b0ea613cc92bb5581a4a1e"  # pragma: allowlist secret
BEHAVIOUR = "C1 C1a C2 C2b C3 C3a C3b"
A = "C5 C5a C5b"
B = "C6 C6a C6b"
JOIN = "C7 C7a C7b"
DEPENDENT = f"{BEHAVIOUR} C4 {A} {B} {JOIN}"


def historical(archive, study, filename):
    day = {
        "agency-holdout": 15,
        "identification": 15,
        "judgement": 15,
        "separate-scores": 15,
        "active-route": 16,
    }.get(study, 14)
    return archive / "output" / f"suite13-{study}-202612{day}" / filename


def affected(path):
    folder, _, file = path.partition("/")
    if folder in ("main", "corrected"):
        return {"A": A, "B": B, "changes": A, "twins": "C6a"}.get(
            file.partition(".")[0], f"{A} {B}"
        )
    if (
        folder in ("join", "integration.csv", "assigned.jsonl")
        or path == "freeze/families.json"
    ):
        return JOIN
    if path == "freeze/files.csv":
        return BEHAVIOUR + " C4"
    if folder == "behaviour":
        return {
            "groups.csv": "C1 C1a",
            "cube.csv": "C3b",
            "controls.json": "C3a",
            "intervals.csv": "C2b",
        }.get(file, "C2 C2b C3")
    if folder.startswith("suite13-"):
        return {
            "separate-scores": "C1 C1a",
            "identification": "C1 C1a",
            "judgement": "C2 C2b",
            "agency-holdout": "C3" if file.endswith("/accounts.csv") else "C3b",
            "reviewers": "C3a",
            "active-route": "C4",
        }.get(folder[8:].rsplit("-", 1)[0], "inventory")
    return {"states.json": "C8 archive comparison", "verified.log": "C4"}.get(
        folder, "inventory"
    )


def matches(path, expected):
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected
    except OSError:
        return False


def verify_archive(archive: Path) -> Path:
    root = archive / "output/completion13-20261216"
    manifest = root / "SHA256SUMS"
    if not matches(manifest, MANIFEST):
        raise SystemExit(
            f"Missing or changed completion manifest. Cannot verify {DEPENDENT}"
        )
    failures: dict[str, str] = {}

    def check(name, digest):
        if not matches(archive / name, digest):
            relative = name.removeprefix("output/").removeprefix(root.name + "/")
            failures.setdefault(affected(relative), relative)
            return False
        return True

    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if check(name, digest) and name.endswith("/freeze/files.csv"):
            with (archive / name).open() as f:
                for row in csv.DictReader(f):
                    check(row["path"], row["expected"])
    if failures:
        raise SystemExit(
            "Missing or changed evidence (first per group):\n"
            + "\n".join(f"{claims}: {name}" for claims, name in failures.items())
        )
    return root
