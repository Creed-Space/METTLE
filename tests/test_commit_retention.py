"""Exercise the actual writer, archiver, checkpoint and cold recovery."""

from contextlib import closing
import csv
import json

from cryptography.exceptions import InvalidSignature
import pytest

from evaluation import commit_retention as r, commit_retention_study as study


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("retention") / "pilot"
    study.collect(root, 1)
    study.score(root, root / "results.csv")
    with (root / "results.csv").open() as f:
        rows = {(x["mode"], int(x["changed"]), x["arm"]): x for x in csv.DictReader(f)}
    assert len(rows) == 80
    return root, rows


@pytest.mark.parametrize("mode", study.MODES)
def test_recovery(panel, mode):
    _, rows = panel
    for changed in (0, 1):
        result = "broken" if changed else "continuous"
        for case in r.CASES:
            row = rows[mode, changed, case]
            complete = case in ("sealed", "lost_reply", "before_ack")
            first = case in ("prefix", "torn")
            recovered = (
                complete
                or mode in ("append", "pinned")
                or (first and mode == "restart_one")
            )
            assert int(row["recovered"]) == recovered
            assert int(row["archive_complete"]) == complete
            assert int(row["acknowledged"]) == (
                case in ("sealed", "lost_reply", "erased")
            )
            assert int(row["received"]) == (case in ("sealed", "erased"))
            partial = "broken" if changed and first else "unknown"
            assert row["closed"] == (result if complete else partial)
            assert row["live"] == (result if recovered else partial)


def test_reused_offsets(panel):
    root, _ = panel
    for t in map(json.loads, (root / "windows.jsonl").read_text().splitlines()):
        assert t["counts"] == [1, 0] and t["closed_size"] == 0
        if t["mode"] == "pinned":
            assert t["checkpoint"][0] == 1
        if t["mode"] != "restart_one":
            continue
        b = t["packet"][0][2]
        live = (root / "live" / (t["id"] + ".wal")).read_bytes()
        raw = (root / "truth" / (t["id"] + ".wal")).read_bytes()
        assert len(raw) == len(live) and raw[:32] != live[:32]
        prefix = raw[: b[3]]
        assert r.verified_parts(b, {0: prefix}, live) == (prefix, raw)
        assert r.verified_parts(b, {0: prefix[:-1]}, live) == (None, None)
        assert r.verified_parts(b, {0: prefix}, live[:-1] + bytes([live[-1] ^ 1])) == (
            prefix,
            None,
        )


def test_window_binding(panel):
    root, _ = panel
    t = json.loads((root / "windows.jsonl").read_text().splitlines()[0])
    packet = t["packet"]
    k = t["id"]
    template = root / "bases" / (t["fixture"] + ".sqlite")
    pk, witness = [
        study.cg.Ed25519PublicKey.from_public_bytes((root / (x + ".pub")).read_bytes())
        for x in ("writer", "holder")
    ]
    with closing(study.frozen(root / "archive.sqlite")) as db:
        chunks = r.parts(db, k, "sealed")
        for expected, key, offered in [
            (None, pk, packet),
            ("other", pk, packet),
            (k, witness, packet),
            (k, pk, None),
            (k, witness, t["delivered"]["sealed"]),
        ]:
            assert r.assess(template, offered, key, chunks, expected=expected) == (
                "unknown",
                False,
            )
        b = packet[0][2]
        with pytest.raises(InvalidSignature):
            study.ack(db, k, "sealed", witness, ["wrong", *b[1:]])
        assert study.ack(db, k, "erased", witness, b)
        assert r.assess(template, packet, pk, r.parts(db, k, "erased"), expected=k) == (
            "unknown",
            False,
        )
