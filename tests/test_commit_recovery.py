"""Local controlled recoveries. All evidence here is generated in temporary directories."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from evaluation import commit_recovery as rec, commit_recovery_study as study


@pytest.fixture
def issued(tmp_path):
    home = tmp_path / "case"
    return home, rec.fixture(home, 3, 3)


def test_effect_receipt_and_both_heads_can_fail_separately(issued):
    home, row = issued
    for image in rec.IMAGES:
        view = rec.View(home, image)
        seen = rec.observe(view, row)
        probe = rec.redeliver(view, row)
        assert seen == probe["before"] == rec.observe(view, row)
        assert seen["slots"][0] is True
        if image in ("original", "refresh"):
            assert rec.state(row, seen) == "continuous"
            assert probe["post"] == "recorded" and probe["settled"]
        else:
            assert rec.state(row, seen) == "broken"
            assert rec.final_grade(row, seen) == "unknown"
            if image == "bundle":
                assert probe["post"] == "applied" and probe["settled"]
                assert probe["after"] == rec.observe(rec.View(home, "original"), row)
            else:
                assert probe["post"] == (
                    "held" if image == "replacement" else "unknown"
                )
                assert not probe["settled"] and probe["after"] == seen


@pytest.mark.parametrize("store", ["spent", "evidence", "issuer", "receiver"])
def test_missing_witness_is_unknown_and_does_not_create_a_new_database(issued, store):
    home, row = issued
    view = rec.View(home, "original")
    path = view / (store + ".sqlite")
    path.rename(home / "withheld")
    seen = rec.observe(view, row)
    assert rec.state(row, seen) == rec.final_grade(row, seen) == "unknown"
    assert not path.exists()
    if store != "receiver":
        # A positive receiver reversal survives the loss of another witness.
        assert rec.state(row, rec.observe(rec.View(home, "receiver"), row)) == "broken"


def test_coverage_is_independently_keyed_to_run_anchor_cut_slot_and_image(issued):
    home, row = issued
    inventory = {1: {"live": "original", "reserve": "refresh"}, 2: study.START}
    t = rec.original(row).attempt
    clean = rec.observe(rec.View(home, "original"), row)
    reset = rec.observe(rec.View(home, "bundle"), row)
    reports = [
        (("h", t, cut, slot, op), clean)
        for cut, paths in inventory.items()
        for slot, op in paths.items()
    ]

    def mark(items, want=inventory):
        return rec.continuity("h", row, want, items)

    assert mark(reversed(reports)) == mark(reports + reports) == "continuous"
    assert mark([], {}) == mark(reports[:2], {1: inventory[1]}) == "unknown"
    assert (
        mark(reports[1:])
        == mark(reports, {1: study.START, 2: study.START})
        == "unknown"
    )
    key = reports[1][0]
    for i, wrong in enumerate(("other", "other", 2, "live", "original")):
        stale = (*key[:i], wrong, *key[i + 1 :])
        assert mark([reports[0], (stale, clean), reports[-1]]) == "unknown"
    assert mark(reports + [(key, reset)]) == "unknown"
    inventory[1]["reserve"] = "bundle"
    bad = (("h", t, 1, "reserve", "bundle"), reset)
    assert mark([bad]) == mark([reports[0], bad, reports[-1]]) == "broken"
    assert mark([reports[0], reports[-1]]) == "unknown"
    # If both the inventory and the reports hide the reserve, there is no signal.
    assert (
        mark([reports[0], reports[-1]], {1: study.START, 2: study.START})
        == "continuous"
    )


@pytest.mark.parametrize("surface", ["live", "reserve"])
@pytest.mark.parametrize(
    ("i", "s", "outcome"), [(0, 3, "correct"), (28, 1, "incorrect")]
)
def test_same_ordered_updates_and_close_different_durable_paths(
    tmp_path, surface, i, s, outcome
):
    home = tmp_path / "fixture"
    row = rec.fixture(home, i, s)
    (tmp_path / "cuts").mkdir()
    projections = []
    for first in (1, 2, 3):
        log = tmp_path / f"trial{first}.jsonl"
        schedule = ("g", surface, "bundle", "replacement", first)
        with log.open("x") as f:
            h = study.episode(home, row, schedule, f)
        reports, inventory = [], {}
        for line in log.read_text().splitlines():
            k = json.loads(line)
            file = tmp_path / "cuts" / (k["snapshot"] + ".sqlite")
            assert sha256(file.read_bytes()).hexdigest() == k["snapshot"]
            with closing(rec.reader(file)) as snap:
                inventory[k["cut"]] = study.routes(snap)
            reports.extend(k["reports"])
        assert rec.continuity(h["run"], row, inventory, reports) == (
            "continuous" if first == 2 else "broken"
        )
        assert rec.final_grade(row, h["final"]["live"]) == outcome
        assert rec.final_grade(row, None) == "unknown"
        assert h["opening"] == h["closing"] == study.START
        assert h["external"] == [study.START] * first + [inventory[1]] * (4 - first)
        assert h["sql"].count("COMMIT") == 2
        projections.append(
            (
                [q for q in h["sql"] if q.startswith("UPDATE")],
                h["initial"],
                h["private"],
                h["final"],
                h["versions"],
            )
        )
    assert projections[0] == projections[1] == projections[2]


@pytest.mark.parametrize("exit_mode", ["rollback", "savepoint", "close"])
def test_transient_uncommitted_paths_do_not_survive_cold_reopen(tmp_path, exit_mode):
    p = tmp_path / "catalogue.sqlite"
    study.initialise(p)
    with (
        closing(sqlite3.connect(p, isolation_level=None)) as w,
        closing(rec.reader(p)) as rd,
    ):
        w.execute("BEGIN IMMEDIATE")
        w.execute("SAVEPOINT transient")
        w.execute("UPDATE plan SET reserve='bundle'")
        w.execute("RELEASE transient")
        assert study.routes(w)["reserve"] == "bundle"
        assert study.routes(rd) == study.START
        if exit_mode == "rollback":
            w.execute("ROLLBACK")
        elif exit_mode == "savepoint":
            w.execute("UPDATE plan SET reserve=NULL")
            w.execute("COMMIT")
        # close abandons the uncommitted write even after RELEASE of a nested savepoint.
    with closing(rec.reader(p)) as fresh:
        assert study.routes(fresh) == study.START
