"""Synthetic publisher and independent, commit-aware witness. No participants."""

from collections import Counter
import csv
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from evaluation import copy_guard as cg
from evaluation import copy_guard_results as scores
from evaluation import copy_guard_study as study


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("guards")
    study.collect(root / "run", 1)
    scores.assess(root / "run", root / "results", 1)
    return root


@pytest.fixture(scope="module")
def fixed(experiment):
    data = rows(experiment / "results" / "fixed.csv")
    assert len(data) == 118
    return data


def test_copier_snapshot_and_advisory_guard_are_different(fixed):
    clean = [r for r in fixed if r["arm"] == "clean"]
    assert len(clean) == 4 and all(r["terminal_exact"] == "1" for r in clean)
    data = [r for r in fixed if r["arm"] == "source"]
    assert len(data) == 48
    for r in data:
        reserved = r["mode"] in ("reserve", "full")
        pinned = r["mode"] in ("snapshot", "full")
        admitted = r["actor"] == "outside" or not reserved
        substituted = admitted and not pinned
        assert (r["writer"] == "written") == admitted
        assert int(r["guard"]) == reserved
        assert (r["terminal_exact"] == "0") == substituted
        assert (r["stamp"] == "different") == (substituted and r["kind"] == "marker")
        assert (r["continuity"] == "broken") == (substituted and r["kind"] == "winner")
        assert int(r["restarts"]) == (substituted and r["cut"] != "ready")
        assert r["receipt"] == "committed"


def test_outside_writer_during_native_done_and_after_return(fixed):
    data = [r for r in fixed if r["arm"] == "target" and r["mode"] == "full"]
    assert len(data) == 14
    for r in data:
        assert r["guard"] == "1" and r["stamp"] == "correct"
        assert r["winner_at_copy"] == "continuous"
        if r["actor"] == "member":
            assert r["writer"] == "guard_busy"
        elif r["cut"] in ("first", "last"):
            assert r["writer"] == "sqlite_busy"
        else:
            assert r["writer"] == "written"
        after = r["actor"] == "outside" and r["cut"] in ("done", "returned")
        assert (r["continuity"] == "broken") == after
        assert (r["final"] == "unknown") == (after and r["kind"] == "lasting")
        assert int(r["prior_writes"]) == 2 * (
            r["actor"] == "outside" and r["cut"] == "ready"
        )
        assert int(r["commits"]) == 1 + (r["writer"] == "written") * (
            1 + (r["kind"] == "temporary")
        )


def test_contested_ballot_and_both_deterministic_orders(fixed, experiment):
    races = rows(experiment / "results" / "races.csv")
    forced = [r for r in fixed if r["cut"].startswith("cancel_")]
    assert len(races) == 2 and len(forced) == 6
    for r in forced + races:
        assert r["cancel_requested"] == "1" and r["guard"] == "1"
        assert r["decision"] in ("cancel", "finish")
        cancelled = r["decision"] == "cancel"
        if r in forced:
            assert cancelled == (
                r["cut"] in ("cancel_ready", "cancel_first", "cancel_last")
            )
        assert int(r["published"]) == int(r["commits"]) == (not cancelled)
        assert (
            r["receipt"] == r["report"] == ("cancelled" if cancelled else "committed")
        )
        assert r["follow"] == "1"


def test_interruptions_and_exits_allow_only_proven_empty_retries(fixed):
    failures = [r for r in fixed if r["report"] in ("exit", "interrupted")]
    assert len(failures) == 9
    for r in failures:
        cut = r["cut"].split("_")[1]
        assert (r["decision"] == "finish") == (cut in ("sealed", "done", "returned"))
        assert int(r["published"]) == (cut in ("done", "returned"))
        assert r["receipt"] == "unknown"
        assert r["follow"] == "1"
    retries = [r for r in fixed if r["arm"] == "retry"]
    assert len(retries) == 6 and all(r["terminal_exact"] == "1" for r in retries)
    assert Counter(r["prior"] for r in retries) == Counter(
        r["cut"] for r in failures if r["published"] == "0"
    )
    (lost,) = [r for r in fixed if r["cut"] == "lose_ack"]
    assert lost["delivered"] == "0" and lost["receipt"] == "committed"
    refusals = [r for r in fixed if r["cut"] in ("withhold", "cross")]
    assert len(refusals) == 2
    assert all(r["published"] == "0" and r["receipt"] == "unknown" for r in refusals)


def test_signed_receipt_identity_and_common_replacement(experiment):
    data = rows(experiment / "results" / "openings.csv")
    both = {r["case"]: r["result"] for r in data if r["rule"] == "both"}
    assert both.pop("own") == "right"
    assert both.pop("both_moved") == "wrong"
    assert len(both) == 5 and set(both.values()) == {"unknown"}
    assert len(data) == 28 and all(r["n"] == "6" for r in data)


def test_lost_binding_changed_commit_or_bad_observer_fails(experiment, tmp_path):
    src = experiment / "run"
    witness, records = scores.read_ledgers(src)
    t = next(scores.stream(src / "trials.jsonl"))
    rec = records[t["nonce"]]
    anchor = json.loads((src / t["fixture"] / "anchor.json").read_text())
    assert scores.verified(src, anchor, t, witness, rec) == "committed"
    for key in ("local", "opening", "terminal", "outcome", "permit"):
        packet = deepcopy(rec[key])
        packet[1] = "00" * 64
        with pytest.raises((ValueError, TypeError)):
            scores.verified(src, anchor, t, witness, rec | {key: packet})
    for wrong in (
        dict(challenge="a"),
        dict(winner="cancel"),
        dict(commits=[]),
        dict(delivered=None),
    ):
        with pytest.raises(ValueError):
            scores.verified(src, anchor, t | wrong, witness, rec)
    p = src / "logs" / (t["nonce"] + ".wal")
    wal = p.read_bytes()
    assert sha256(wal).hexdigest() == t["commits"][0]["tip"]
    # Corrupt only a disposable observation. Never rewrite archived SQLite inputs.
    (tmp_path / t["fixture"]).symlink_to(
        (src / t["fixture"]).resolve(), target_is_directory=True
    )
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / p.name).write_bytes(wal[:-1])
    with pytest.raises(ValueError):
        scores.verified(tmp_path, anchor, t, witness, rec)


def test_invalid_or_missing_receipts_never_count_as_rejection():
    sk, peer = cg.Ed25519PrivateKey.generate(), cg.Ed25519PrivateKey.generate()
    issuer, witness = sk.public_key(), peer.public_key()
    key = [["a"], "b", "c", "d", "e", "f"]
    opened = cg.sign(sk, "opening", key)
    attested = cg.sign(peer, "witness", key)
    for bad in [
        None,
        opened,
        cg.sign(sk, "permit", key),
        cg.sign(peer, "outcome", [key, "committed"]),
        cg.sign(sk, "outcome", [key, "cancel"]),
        cg.sign(sk, "outcome", [key[:-1], "committed"]),
    ]:
        assert cg.attribute(issuer, witness, opened, attested, bad) == "unknown"
