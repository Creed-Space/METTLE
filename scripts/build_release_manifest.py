#!/usr/bin/env python3
"""Build a SHA-bound, version-aware release manifest and curated release body."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_protocol_versions(path: Path) -> tuple[str, str]:
    """Read release constants without importing the runtime package graph."""
    required = {"CREDENTIAL_SCHEMA_VERSION", "SUITE_POLICY_VERSION"}
    values: dict[str, str] = {}
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for statement in module.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if not isinstance(target, ast.Name) or target.id not in required:
            continue
        value = ast.literal_eval(statement.value)
        if not isinstance(value, str) or not value:
            raise ValueError(f"protocol version {target.id} must be a nonempty string")
        values[target.id] = value
    if set(values) != required:
        missing = sorted(required - set(values))
        raise ValueError(f"protocol version constants are missing: {missing}")
    return values["CREDENTIAL_SCHEMA_VERSION"], values["SUITE_POLICY_VERSION"]


CREDENTIAL_SCHEMA_VERSION, SUITE_POLICY_VERSION = load_protocol_versions(
    ROOT / "mettle/protocol.py"
)

REQUIRED_SECTIONS = (
    "Credential schema",
    "Suite policy",
    "Public key changes",
    "Compatibility",
    "Known limitations",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_distribution_evidence(dist: Path, source_sha: str) -> None:
    """Rebind the final wheel and sdist to every earlier release receipt."""
    reproducibility_path = dist / "DISTRIBUTION-REPRODUCIBILITY.json"
    release_receipt_path = dist / "DISTRIBUTION-RELEASE-RECEIPT.json"
    present = {
        path.name
        for path in (reproducibility_path, release_receipt_path)
        if path.exists()
    }
    if not present:
        return
    if present != {reproducibility_path.name, release_receipt_path.name}:
        raise ValueError("final release bundle has incomplete distribution evidence")

    reproducibility = json.loads(reproducibility_path.read_text(encoding="utf-8"))
    release_receipt = json.loads(release_receipt_path.read_text(encoding="utf-8"))
    if (
        reproducibility.get("source_sha") != source_sha
        or release_receipt.get("source_sha") != source_sha
        or release_receipt.get("reproducibility", {}).get("source_sha") != source_sha
    ):
        raise ValueError("distribution evidence does not bind the final source SHA")

    reproducible_hashes = {
        item["name"]: item["sha256"]
        for item in reproducibility.get("artifacts", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    public_hashes = {
        item["filename"]: item["sha256"]
        for item in release_receipt.get("pypi", {}).get("artifacts", [])
        if isinstance(item, dict) and isinstance(item.get("filename"), str)
    }
    if len(reproducible_hashes) != 2 or public_hashes != reproducible_hashes:
        raise ValueError("distribution receipts do not agree on exact artifacts")
    final_hashes = {
        name: sha256(dist / name)
        for name in reproducible_hashes
        if (dist / name).is_file()
    }
    if final_hashes != reproducible_hashes:
        raise ValueError("final release distributions differ from reviewed receipts")


def release_section(notes: str, version: str) -> tuple[str, dict[str, str]]:
    heading = re.compile(rf"^## \[{re.escape(version)}\]\s*$", re.MULTILINE)
    match = heading.search(notes)
    if match is None:
        raise ValueError(f"release notes do not contain version {version}")
    next_release = re.search(r"^## \[", notes[match.end() :], re.MULTILINE)
    end = match.end() + next_release.start() if next_release else len(notes)
    rendered = notes[match.start() : end].strip() + "\n"
    sections: dict[str, str] = {}
    for title in REQUIRED_SECTIONS:
        section_match = re.search(
            rf"^### {re.escape(title)}\s*$\n(.*?)(?=^### |\Z)",
            rendered,
            re.MULTILINE | re.DOTALL,
        )
        if section_match is None or not section_match.group(1).strip():
            raise ValueError(f"release notes section {title!r} is missing or empty")
        sections[title] = section_match.group(1).strip()
    return rendered, sections


# Each scope names the outstanding decision, including compound requirements.
GATES = {
    "C1": ("human", "protocol", "External replay and harvesting review"),
    "C2": (
        "production",
        "credentials",
        "Published issuer keys and independent staging verification",
    ),
    "C3": ("production", "runtime", "Holder soak and failover replay rejection"),
    "C4": ("production", "runtime", "Restart, backup, restore and failover drills"),
    "C5": ("production", "security", "Deployed log and edge redaction review"),
    "C6": ("production", "privacy", "Configured retention and deletion verification"),
    "C7": (
        "human",
        "protocol",
        "Rights-cleared held-out evaluation and independent protocol review",
    ),
    "C8": ("human", "accessibility", "Accessibility, privacy and bilateral review"),
    "C9": (
        "production",
        "release",
        "Both public revisions and eleven-tool MCP re-probe",
    ),
}


def open_index(source_sha: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "source_sha": source_sha,
        "claims": [
            {
                "claim": claim,
                "source_sha": source_sha,
                "evidence_class": kind,
                "owner": owner,
                "scope": scope,
                "disposition": "open",
                "open_limitation": f"Pending evidence for {scope}",
                "receipt_sha256": None,
            }
            for claim, (kind, owner, scope) in GATES.items()
        ],
    }


def assurance_index(dist: Path, source_sha: str, *, required: bool) -> dict[str, Any]:
    """Check preserved evidence without deriving approval from build success."""
    path = dist / "ASSURANCE-INDEX.json"
    if not required and not path.exists():
        return open_index(source_sha)
    if not path.is_file():
        raise ValueError("missing assurance index")
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("schema_version") != "1.0" or index.get("source_sha") != source_sha:
        raise ValueError("unsupported or stale assurance index")
    entries = index.get("claims", [])
    if len(entries) != len(GATES) or {e.get("claim") for e in entries} != set(GATES):
        raise ValueError("assurance index requires exactly one entry per claim C1-C9")
    for entry in entries:
        claim = entry["claim"]
        kind, owner, scope = GATES[claim]
        binding = {
            "claim": claim,
            "source_sha": source_sha,
            "evidence_class": kind,
            "owner": owner,
            "scope": scope,
        }
        if any(entry.get(k) != v for k, v in binding.items()):
            raise ValueError(f"{claim} wrong evidence binding")
        receipt = dist / f"ASSURANCE-{claim}.json"
        if entry.get("disposition") == "open":
            limitation = entry.get("open_limitation")
            if (
                not isinstance(limitation, str)
                or not limitation.strip()
                or entry.get("receipt_sha256") is not None
                or receipt.exists()
            ):
                raise ValueError(
                    f"{claim} needs an explicit open limitation without a receipt"
                )
            continue
        if (
            entry.get("disposition") != "satisfied"
            or entry.get("open_limitation", "") != ""
            or not receipt.is_file()
            or receipt.is_symlink()
            or entry.get("receipt_sha256") != sha256(receipt)
        ):
            raise ValueError(f"{claim} missing or inconsistent receipt")
        proof = json.loads(receipt.read_text(encoding="utf-8"))
        if (
            any(proof.get(k) != v for k, v in binding.items())
            or proof.get("disposition") != "satisfied"
            or proof.get("superseded") is not False
        ):
            raise ValueError(f"{claim} stale, superseded or wrong-class receipt")
        fields = ["reviewer", "observed_at", "evidence"]
        if kind == "production":
            fields.append("topology")
        if any(
            not isinstance(proof.get(k), str) or not proof[k].strip() for k in fields
        ):
            raise ValueError(f"{claim} incomplete receipt")
    return index


def build_manifest(
    *,
    dist: Path,
    notes_path: Path,
    source_sha: str,
    tag: str,
    output: Path,
    release_body: Path,
    require_evidence: bool = False,
) -> dict[str, Any]:
    if not dist.is_dir():
        raise ValueError(f"release artifact directory does not exist: {dist}")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    if tag != f"v{version}":
        raise ValueError(f"tag {tag!r} does not match package version v{version}")
    if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", source_sha) is None:
        raise ValueError("source SHA must be a full 40 or 64 character lowercase hash")

    _validate_distribution_evidence(dist, source_sha)
    index = assurance_index(dist, source_sha, required=require_evidence)

    notes_text = notes_path.read_text(encoding="utf-8")
    rendered_notes, sections = release_section(notes_text, version)
    release_body.write_text(rendered_notes, encoding="utf-8")

    excluded = {output.resolve(), release_body.resolve()}
    artifacts = []
    for artifact in sorted(path for path in dist.iterdir() if path.is_file()):
        if artifact.resolve() in excluded or artifact.name == "SHA256SUMS":
            continue
        artifacts.append(
            {
                "name": artifact.name,
                "bytes": artifact.stat().st_size,
                "sha256": sha256(artifact),
            }
        )
    if not artifacts:
        raise ValueError("release manifest requires at least one built artifact")

    manifest = {
        "manifest_schema_version": "1.1",
        "assurance_index": index,
        "source_sha": source_sha,
        "tag": tag,
        "package_version": version,
        "credential_schema_version": CREDENTIAL_SCHEMA_VERSION,
        "suite_policy_version": SUITE_POLICY_VERSION,
        "public_key_changes": sections["Public key changes"],
        "compatibility": sections["Compatibility"],
        "known_limitations": sections["Known limitations"],
        "release_notes_sha256": hashlib.sha256(
            rendered_notes.encode("utf-8")
        ).hexdigest(),
        "artifacts": artifacts,
    }
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--notes", type=Path, default=ROOT / "RELEASE_NOTES.md")
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--release-body", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-evidence", action="store_true")
    mode.add_argument("--require-evidence", action="store_true")
    args = parser.parse_args()
    if args.prepare_evidence:
        if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
            parser.error("expected full candidate SHA")
        index = assurance_index(args.dist, args.source_sha, required=False)
        path = args.dist / "ASSURANCE-INDEX.json"
        if not path.exists():
            path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        return 0
    output = args.output or args.dist / "RELEASE-MANIFEST.json"
    release_body = args.release_body or args.dist / "RELEASE-NOTES.md"
    manifest = build_manifest(
        dist=args.dist,
        notes_path=args.notes,
        source_sha=args.source_sha,
        tag=args.tag,
        output=output,
        release_body=release_body,
        require_evidence=args.require_evidence,
    )
    print(
        f"Release manifest covers {len(manifest['artifacts'])} artifacts at "
        f"{manifest['source_sha']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
