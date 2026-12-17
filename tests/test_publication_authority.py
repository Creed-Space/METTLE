import csv
from hashlib import sha256

import pytest

from evaluation import copy_guard as cg, publication_authority as a
from evaluation import publication_authority_study as study


@pytest.fixture
def enrolled(tmp_path):
    sk = cg.Ed25519PrivateKey.generate()
    p = tmp_path / "destination.sqlite"
    digest = sha256(b"sample").hexdigest()
    a.create(
        p,
        [
            (j, 1, digest, sk.public_key().public_bytes_raw(), "test-ticket")
            for j in ("one", "two")
        ],
    )
    return p, sk, ["one", 1, digest, "test-ticket"]


def test_stale_and_crossed_proof_and_duplicate(enrolled):
    p, sk, g = enrolled
    r = a.Destination(p, "live")
    saved = []

    def reply(c):
        saved.append(cg.sign(sk, a.DOMAIN, c))
        return saved[-1]

    assert r.submit(g, b"sample", reply, interrupt=True) == "interrupted"
    assert a.inspect(p)["one"] == (1, "open", None)
    for job in ("one", "two"):
        assert r.submit([job, *g[1:]], b"sample", lambda _: saved[0]) == "unproven"
    wrong = cg.Ed25519PrivateKey.generate()
    assert r.submit(g, b"sample", lambda c: cg.sign(wrong, a.DOMAIN, c)) == "unproven"
    assert r.submit(g, b"sample", reply) == "posted"
    receipt = a.inspect(p)
    assert not a.change(p, "one", 1, "cancel")
    assert a.Destination(p, "live").submit(g, b"sample", reply) == "spent"
    assert a.inspect(p) == receipt


@pytest.mark.parametrize("event", ["cancel", "replace"])
def test_change_while_signature_pending(enrolled, event):
    p, sk, g = enrolled

    def pause(c):
        signed = cg.sign(sk, a.DOMAIN, c)
        assert a.change(
            p, "one", 1, event, replacement="new" if event == "replace" else None
        )
        return signed

    r = a.Destination(p, "live")
    assert r.submit(g, b"sample", pause) == (
        "cancelled" if event == "cancel" else "stale"
    )
    assert a.inspect(p)["one"][2] is None
    if event == "replace":

        def sign(c):
            return cg.sign(sk, a.DOMAIN, c)

        g[1] = 2
        assert r.submit(g, b"sample", sign) == "stale"
        g[3] = "new"
        assert r.submit(g, b"different", sign) == "wrong_image"
        assert r.submit(g, b"sample", sign) == "posted"


def test_distinct_processes_and_raw_write_boundary(tmp_path):
    root = tmp_path / "run"
    study.collect(root, 1)
    with (root / "results.csv").open() as f:
        rows = {(x["mode"], x["case"]): x for x in csv.DictReader(f)}
    assert len(rows) == 16
    for mode in study.MODES:
        cancel = rows[mode, "cancel"]
        assert cancel["raw_exact"] == "1" and cancel["outside"] == "cancelled"
        assert rows[mode, "lost_reply"]["repeat"] == "spent"
        assert rows[mode, "replace"]["outside"] == "stale"
        assert rows[mode, "tamper"]["outside"] == "wrong_image"
        x = rows[mode, "race"]
        assert (x["initial"], x["cancel"]) in (
            ("posted", "late"),
            ("cancelled", "accepted"),
        )
        for key in ("clean", "interrupted"):
            assert rows[mode, key]["outside"] == (
                "unproven" if mode == "live" else "posted"
            )
            assert rows[mode, key]["corrected"] == (
                "posted" if mode == "live" else "spent"
            )
    with (root / "boundaries.csv").open() as f:
        controls = {x["case"]: x for x in csv.DictReader(f)}
    assert (
        controls["cancel"]["prior"] == "cancelled"
        and controls["cancel"]["direct"] == "spent"
    )
    assert controls["lost_reply"]["restored_fresh"] == "posted"
