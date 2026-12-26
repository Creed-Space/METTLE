"""Offline evidence checks with synthetic policy labels and no private archives."""

import csv
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

from evaluation import replay13
from evaluation.completion_states import explore
from scripts.evaluate_policy_dataset import aggregate, load_rows

PUBLIC = Path(replay13.__file__).parent


def test_public_replay(tmp_path, monkeypatch):
    for entry in (PUBLIC / "SHA256SUMS").read_text().splitlines():
        digest, name = entry.split("  ")
        assert hashlib.sha256((PUBLIC / name).read_bytes()).hexdigest() == digest
    with (PUBLIC / "claims.csv").open() as f:
        assert {r["id"] for r in csv.DictReader(f)} == set(
            replay13.DEPENDENT.split() + ["C8", "C8a", "C9"]
        )
    states_sha256 = "785546b0cb3c0fd7fa4e55c48fd7157ce8d1d33e977379afa27ba01ce96de420"  # pragma: allowlist secret
    assert (
        hashlib.sha256(json.dumps(explore(), indent=1).encode()).hexdigest()
        == states_sha256
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="C1 .*C7b"):
        replay13.verify_archive(tmp_path)


def test_missing_replay_inputs(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    folder = archive / "output/completion13-20261216"
    folder.mkdir(parents=True)
    manifest = folder / "SHA256SUMS"
    manifest.write_text(
        "0  output/completion13-20261216/main/A.csv\n0  output/completion13-20261216/integration.csv\n"
    )
    monkeypatch.setattr(
        replay13, "MANIFEST", hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        SystemExit, match=r"(?s)C5 C5a C5b: main/A.csv.*C7 C7a C7b: integration.csv"
    ):
        replay13.verify_archive(archive)


def test_cohort_tier_and_suppression(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    rows = [
        dict(
            dataset_version="demo",
            subject_class="human-assisted",
            cohort=code,
            expected_pass=expected,
            observed_pass=observed,
            **target,
        )
        for target in ({"tier": "bronze"}, {"suite": "adversarial"})
        for code, observed in (("a", True), ("b", False))
        for expected in (True, False)
        for _ in range(30)
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    data = load_rows(path)
    with pytest.raises(ValueError, match="undeclared"):
        aggregate(data)
    report = aggregate(data, ("a", "b", "c"))
    schema = json.loads(Path("evaluation/aggregate-schema-v1.json").read_text())
    Draft202012Validator(schema).validate(report)
    suite, tier = report["results"]
    assert suite["suite"] == "adversarial" and tier["tier"] == "bronze"
    assert tier["counts"] == {"tp": 30, "fp": 30, "tn": 30, "fn": 30}
    assert tier["missing_cohorts"] == ["c"]
    assert tier["false_accept_rate_gap"] == tier["false_reject_rate_gap"] == 1
    assert tier["cohort_results"][0]["false_reject_ci95"] == pytest.approx(
        [0, 0.11351], abs=0.00001
    )
    data[-1].pop("cohort")
    small = aggregate(data, ("a", "b"))["results"][0]
    assert small["cohorts_suppressed"] and small["cohort_results"] == []
    assert small["false_accept_rate_gap"] is None
    path.write_text(json.dumps(dict(rows[0], suite="adversarial")))
    with pytest.raises(ValueError, match="exactly one"):
        load_rows(path)


def test_paired_transitions_and_missing_baseline(tmp_path):
    path = tmp_path / "paired.jsonl"
    rows = [
        dict(
            dataset_version="paired",
            subject_class="human-assisted",
            cohort=code,
            expected_pass=expected,
            baseline_pass=baseline,
            observed_pass=observed,
            **target,
        )
        for target in ({"suite": "adversarial"}, {"tier": "bronze"})
        for code, baseline in (("a", False), ("b", True))
        for expected in (False, True)
        for observed in [True] * 10 + [False] * 20
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    report = aggregate(load_rows(path), ("a", "b"))
    schema = json.loads(Path("evaluation/aggregate-schema-v1.json").read_text())
    Draft202012Validator(schema).validate(report)
    for result in report["results"]:
        paired = result["paired"]
        assert paired["transitions"] == {
            "fail_to_fail": 40,
            "fail_to_pass": 20,
            "pass_to_fail": 40,
            "pass_to_pass": 20,
        }
        assert paired["disagreement_rate"] == 0.5
        assert paired["disagreement_ci95"] == pytest.approx(
            [0.41194, 0.58806], abs=0.00001
        )
        assert result["cohort_results"][0]["paired"]["disagreement_rate"] == 1 / 3
    assert aggregate(rows[:-1], ("a", "b"))["results"][1]["cohort_results"] == []
    with pytest.raises(ValueError, match="Boolean"):
        aggregate([*rows[:-1], {**rows[-1], "baseline_pass": 1}], ("a", "b"))
    del rows[-1]["baseline_pass"]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="all rows or none"):
        load_rows(path)
    assert "paired" not in aggregate(rows[-1:], ("b",))["results"][0]
