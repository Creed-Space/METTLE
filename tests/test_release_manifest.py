"""Release manifests bind protocol metadata, notes, artifacts, and source SHA."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.build_release_manifest import (
    assurance_index,
    build_manifest,
    load_protocol_versions,
    open_index,
)


def test_release_manifest_reads_protocol_versions_without_runtime_imports(
    tmp_path: Path,
) -> None:
    protocol = tmp_path / "protocol.py"
    protocol.write_text(
        'CREDENTIAL_SCHEMA_VERSION = "1.0"\nSUITE_POLICY_VERSION = "policy-1"\n',
        encoding="utf-8",
    )
    assert load_protocol_versions(protocol) == ("1.0", "policy-1")

    protocol.write_text('CREDENTIAL_SCHEMA_VERSION = "1.0"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="constants are missing"):
        load_protocol_versions(protocol)


def test_release_manifest_records_artifact_hashes_and_policy(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "mettle.whl").write_bytes(b"wheel")
    output = dist / "RELEASE-MANIFEST.json"
    body = dist / "RELEASE-NOTES.md"

    manifest = build_manifest(
        dist=dist,
        notes_path=Path("RELEASE_NOTES.md"),
        source_sha="a" * 40,
        tag="v0.5.13",
        output=output,
        release_body=body,
    )

    assert manifest["source_sha"] == "a" * 40
    assert manifest["credential_schema_version"] == "1.1"
    assert manifest["suite_policy_version"] == "2026-08-14"
    assert manifest["artifacts"][0]["name"] == "mettle.whl"
    assert len(manifest["artifacts"][0]["sha256"]) == 64
    assert output.is_file()
    assert body.read_text(encoding="utf-8").startswith("## [0.5.13]")


def test_release_manifest_rejects_tag_or_sha_drift(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "artifact").write_text("x", encoding="utf-8")

    def build(source_sha: str, tag: str) -> None:
        build_manifest(
            dist=dist,
            notes_path=Path("RELEASE_NOTES.md"),
            output=dist / "manifest.json",
            release_body=dist / "notes.md",
            source_sha=source_sha,
            tag=tag,
        )

    with pytest.raises(ValueError, match="does not match"):
        build(source_sha="a" * 40, tag="v9.9.9")
    with pytest.raises(ValueError, match="source SHA"):
        build(source_sha="short", tag="v0.5.13")


def test_release_manifest_rebinds_final_distributions_to_receipts(
    tmp_path: Path,
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "mettle.whl"
    sdist = dist / "mettle.tar.gz"
    wheel.write_bytes(b"wheel")
    sdist.write_bytes(b"sdist")
    source_sha = "a" * 40
    hashes = {
        wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest(),
        sdist.name: hashlib.sha256(sdist.read_bytes()).hexdigest(),
    }
    artifacts = [{"name": name, "sha256": digest} for name, digest in hashes.items()]
    (dist / "DISTRIBUTION-REPRODUCIBILITY.json").write_text(
        json.dumps({"source_sha": source_sha, "artifacts": artifacts}),
        encoding="utf-8",
    )
    (dist / "DISTRIBUTION-RELEASE-RECEIPT.json").write_text(
        json.dumps(
            {
                "source_sha": source_sha,
                "reproducibility": {"source_sha": source_sha},
                "pypi": {
                    "artifacts": [
                        {"filename": name, "sha256": digest}
                        for name, digest in hashes.items()
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    wheel.write_bytes(b"substituted")

    with pytest.raises(ValueError, match="final release distributions differ"):
        build_manifest(
            dist=dist,
            notes_path=Path("RELEASE_NOTES.md"),
            source_sha=source_sha,
            tag="v0.5.13",
            output=dist / "manifest.json",
            release_body=dist / "notes.md",
        )


def test_offline_assurance_rehearsal(tmp_path):
    sha = "a" * 40
    (tmp_path / "candidate.whl").write_bytes(b"local fixture")
    cmd = [
        sys.executable,
        "scripts/build_release_manifest.py",
        "--dist",
        str(tmp_path),
        "--source-sha",
        sha,
        "--tag",
        "v0.5.13",
    ]
    with pytest.raises(ValueError, match="missing assurance"):
        assurance_index(tmp_path, sha, required=True)
    subprocess.run([*cmd, "--prepare-evidence"], check=True)
    subprocess.run([*cmd, "--require-evidence"], check=True)
    manifest = json.loads((tmp_path / "RELEASE-MANIFEST.json").read_text())
    claims = manifest["assurance_index"]["claims"]
    assert {e["claim"] for e in claims} == {f"C{i}" for i in range(1, 10)}
    assert all(e["disposition"] == "open" and e["open_limitation"] for e in claims)
    assert manifest["assurance_index"] == json.loads(
        (tmp_path / "ASSURANCE-INDEX.json").read_text()
    )


def test_claim_binding_and_receipt_drift(tmp_path):
    sha = "a" * 40
    index = open_index(sha)
    path = tmp_path / "ASSURANCE-INDEX.json"
    entry = index["claims"][-1]
    entry.update(disposition="satisfied", open_limitation="")
    receipt = tmp_path / "ASSURANCE-C9.json"
    proof = dict(
        entry,
        reviewer="test fixture",
        observed_at="2026-01-01T00:00:00Z",
        evidence="synthetic report",
        topology="test",
        superseded=False,
    )
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="receipt"):
        assurance_index(tmp_path, sha, required=True)
    for change in (
        {},
        {"superseded": True},
        {"source_sha": "b" * 40},
        {"evidence_class": "machine"},
        {"scope": "build"},
        {"topology": ""},
    ):
        receipt.write_text(json.dumps({**proof, **change}))
        entry["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
        path.write_text(json.dumps(index))
        if not change:
            assert assurance_index(tmp_path, sha, required=True) == index
            receipt.write_text("{}")
        with pytest.raises(ValueError, match="receipt"):
            assurance_index(tmp_path, sha, required=True)
    index["claims"][0] = entry
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="exactly one"):
        assurance_index(tmp_path, sha, required=True)


def test_hetzner_dispatch_and_two_domain_observations(tmp_path):
    workflow = Path(".github/workflows/deploy-hetzner.yml")
    config = yaml.safe_load(workflow.read_text())
    jobs = config["jobs"]
    assert config["concurrency"]["cancel-in-progress"] is False
    assert jobs["validate-candidate"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["deploy"]["needs"] == ["identity", "validate-candidate"]
    assert jobs["deploy"]["environment"] == "production"
    guard = jobs["identity"]["steps"][0]["run"]
    for branch, reviewed, success in (
        ("main", "a" * 40, True),
        ("main", "b" * 40, False),
        ("other", "a" * 40, False),
    ):
        result = subprocess.run(
            ["bash", "-c", guard],
            env={
                "GITHUB_SHA": "a" * 40,
                "REVIEWED_SHA": reviewed,
                "GITHUB_REF": "refs/heads/" + branch,
            },
        )
        assert (result.returncode == 0) == success

    # Run only the public observation step with a shell fixture in place of curl.
    mock = r"""
    sleep() { :; }
    curl() {
      local revision="$GITHUB_SHA"
      if [[ "${!#}" = "https://$STALE/api/health/ready" ]]; then revision=stale; fi
      printf 'X-METTLE-Source-Revision: %s\r\n' "$revision" > headers
      printf '{"source_revision":"%s","status":"ready"}' "$revision" > ready.json
      printf 200
    }
    """
    import os

    (tmp_path / workflow).parent.mkdir(parents=True)
    (tmp_path / workflow).write_text(workflow.read_text())
    for stale in ("mettle.is", "mettle.sh", ""):
        result = subprocess.run(
            ["bash", "-c", mock + jobs["deploy"]["steps"][-2]["run"]],
            cwd=tmp_path,
            env={
                **os.environ,
                "STALE": stale,
                "GITHUB_SHA": "a" * 40,
                "GITHUB_SERVER_URL": "local",
                "GITHUB_REPOSITORY": "test",
                "GITHUB_RUN_ID": "1",
                "GITHUB_RUN_ATTEMPT": "1",
            },
        )
        receipt = tmp_path / "HETZNER-DEPLOYMENT.json"
        assert (result.returncode == 0) == receipt.exists() == (not stale)
    observations = json.loads(receipt.read_text())["observations"]
    assert [row["host"] for row in observations] == ["mettle.sh", "mettle.is"]
