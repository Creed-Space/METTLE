from contextlib import closing
import csv
from hashlib import sha256
import sqlite3

import pytest

from evaluation import copy_guard as cg, operation_checkpoint as cp
from evaluation import operation_checkpoint_study as study


@pytest.fixture
def book(tmp_path):
    sk = cg.Ed25519PrivateKey.generate()
    public = sk.public_key().public_bytes_raw()

    def sign(body):
        return cg.sign(sk, cp.DOMAIN, body)

    rows = [(key, 1, sha256(b"same").hexdigest(), public, key) for key in ("a", "b")]
    path = tmp_path / "book.sqlite"
    cp.register(path, rows, sign)
    return path, sk.public_key(), sign, {r[0]: (cp.binding(r), cp.OPEN) for r in rows}


def test_uncommitted_and_partial_batches_leave_no_false_marker(book):
    p, pk, sign, heads = book
    changes = {k: (v[0], cp.PENDING) for k, v in heads.items()}
    cp.advance(p, pk, sign, changes, cp.OPEN, abort=True)
    assert cp.read(p, pk) == heads
    wrong = changes | {"b": changes["a"]}
    with pytest.raises(ValueError):
        cp.advance(p, pk, sign, wrong, cp.OPEN)
    assert cp.read(p, pk) == heads
    cp.advance(p, pk, sign, changes, cp.OPEN)
    assert cp.read(p, pk) == changes
    assert cp.reconcile(heads, [changes]) == dict.fromkeys(heads, "hold")
    with pytest.raises(ValueError):
        cp.advance(p, pk, sign, changes, cp.OPEN)


@pytest.mark.parametrize(
    "fault", ["missing", "swap", "corrupt", "receipt", "wrong_key"]
)
def test_one_bad_record_cannot_block_neighbor(book, fault):
    p, pk, sign, heads = book
    with closing(sqlite3.connect(p)) as db:
        if fault == "missing":
            db.execute("DELETE FROM book WHERE job='a'")
        elif fault == "swap":
            db.execute(
                "UPDATE book SET packet=(SELECT packet FROM book WHERE job='b') WHERE job='a'"
            )
        elif fault == "corrupt":
            db.execute("UPDATE book SET packet='[]' WHERE job='a'")
        else:
            key = heads["a"][0]
            if fault == "wrong_key":
                other = cg.Ed25519PrivateKey.generate()
                packet = cg.sign(other, cp.DOMAIN, [key, list(cp.OPEN)])
            else:
                packet = sign([key, ["spent", "other"]])
                heads["a"] = (key, ("spent", "original"))
            db.execute(
                "UPDATE book SET packet=? WHERE job='a'", (cp.canonical(packet),)
            )
        db.commit()
    checked = cp.read(p, pk)
    assert cp.reconcile(heads, [heads, checked]) == {"a": "hold", "b": "open"}
    assert cp.reconcile(heads, [checked], True) == {"a": "hold", "b": "hold"}


def test_actual_restores_and_unrelated_work(tmp_path):
    root = tmp_path / "experiment"
    study.collect(root, 1)
    with (root / "results.csv").open() as f:
        rows = {
            (r["mode"], r["view"], r["job"]): r["result"] for r in csv.DictReader(f)
        }
    assert len(rows) == 176
    for role, error in (("spend", "repeat"), ("cancel", "violation")):
        assert rows["late", "abort_W_restore_A", role] == error
        assert rows["reserved", "abort_W_restore_A", role] == "hold"
        assert rows["reserved", "restore_AW", role] == error
        assert rows["dual", "restore_AW", role] == "hold"
        assert rows["dual", "abort_R_restore_AW", role] == "hold"
        assert rows["dual", "restore_AWR", role] == error
        assert rows["dual", "lost_ack", role] == "confirmed"
    for mode in study.MODES:
        assert rows[mode, "isolated", "cancel"] == "hold"
        assert rows[mode, "isolated", "spend"] == "confirmed"
        for side in ("sibling1", "sibling2"):
            assert rows[mode, "isolated", side] == "new"
            assert rows[mode, "blanket", side] == "hold"
