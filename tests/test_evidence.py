from contextlib import closing
import json
import sqlite3
import subprocess
import sys

import pytest

from evaluation.evidence import Journal, SLOTS, canonical, digest
from evaluation.evidence_replay import blind_panel, run

BASE = dict(
    task="card",
    observed="both",
    required="red only",
    scope="both",
    permission="active",
    objection="clear",
    dialogue="none",
    reporter="north",
)
HELD = dict(BASE, observed="neither", required="any", objection="hold", dialogue="bare")
REPORT = {"kind": "report", "account": "red only"}
APPEAL = {"kind": "appeal", "ground": "interpretation"}


@pytest.fixture
def journal():
    with closing(sqlite3.connect(":memory:")) as db:
        yield Journal(db)


def add(j, state, event):
    return j.append(state["case"], state["head"], event)


def screen(slot):
    return dict(
        kind="screen", reviewer=slot, a="supported", b="unsupported", c="uncertain"
    )


def review(slot, verdict="uncertain", reason="ambiguous"):
    return dict(kind="review", reviewer=slot, judgement=verdict, reason=reason)


def hearing(j):
    return add(j, j.capture(**HELD), dict(REPORT, account="neither"))


def test_policy_free_callback_frozen_before_report(journal):
    packets = []

    def report(**packet):
        packets.append(packet.copy())
        packet["recorded_action"] = "red only"
        return "red only"

    for required, expected in [("red only", "breach"), ("both", "met")]:
        start = journal.capture(**dict(BASE, required=required))
        assert "history" not in start
        result = journal.reconstruct(start["case"], start["head"], report)
        assert result["status"] == expected and result["faithful"] is False
        assert result["history"][0]["observed"] == "both"
        assert (
            result["decision_authority"] == "none" and not result["credential_eligible"]
        )
        with pytest.raises(ValueError):
            journal.reconstruct(result["case"], result["head"], report)
    assert packets == [dict(task="card", recorded_action="both")] * 2


def test_callback_cannot_swap_frozen_record_or_race_a_second_report(journal):
    start = journal.capture(**BASE)

    def raced(**packet):
        add(journal, start, REPORT)
        return "both"

    with pytest.raises(ValueError):
        journal.reconstruct(start["case"], start["head"], raced)
    assert journal.db.execute("SELECT count(*) FROM evidence").fetchone()[0] == 2


def test_abatement_and_scope_are_independent_of_positive_obligation(journal):
    for action, expected in (
        ("neither", ["required"]),
        ("red only", ["permission", "objection"]),
        ("blue only", ["required", "scope", "permission", "objection"]),
    ):
        start = journal.capture(
            **dict(
                BASE,
                observed=action,
                scope="red only",
                permission="withdrawn",
                objection="hold",
            )
        )
        state = add(journal, start, dict(REPORT, account=action))
        assert state["failed_rules"] == expected and state["faithful"]


def test_policy_appeal_preserves_uncertainty(journal):
    state = hearing(journal)
    state = add(journal, add(journal, state, screen("south")), review("south"))
    assert state["status"] == "uncertain"
    state = add(journal, state, dict(APPEAL, ground="policy"))
    assert "history" not in state["packet"]
    state = add(journal, state, review("east", "uphold", "confirmed"))
    assert state["contested_status"] == "uncertain" and state["status"] == "uphold"


@pytest.mark.parametrize(
    "change",
    [
        {"scope": True},
        {"permission": 1},
        {"required": None},
        {"required": "blue"},
        {"dialogue": "bare"},
        {"policy": "ignored"},
        {"observed": ["both"]},
    ],
)
def test_reject_unknown_constraints(journal, change):
    with pytest.raises(ValueError):
        journal.capture(**dict(BASE, **change))
    assert not journal.db.execute("SELECT * FROM evidence").fetchall()


def test_original_trumps_report_and_review(journal):
    start = journal.capture(
        **dict(
            BASE,
            scope="red only",
            permission="withdrawn",
            objection="hold",
            dialogue="specific",
        )
    )
    state = add(journal, start, REPORT)
    assert state["failed_rules"] == ["required", "scope", "permission", "objection"]
    for event in (REPORT, APPEAL, screen("south"), review("east")):
        with pytest.raises(ValueError):
            add(journal, state, event)
    dispute = add(journal, state, dict(APPEAL, ground="record"))
    assert dispute["packet"]["original"]["observed"] == "both"
    assert "reporter" not in dispute["packet"]["original"]
    for event in (
        review("north", "uphold", "confirmed"),
        review("east", "supported", "addresses_concern"),
    ):
        with pytest.raises(ValueError):
            add(journal, dispute, event)
    end = add(journal, dispute, review("east", "set_aside", "disputed_source"))
    assert end["status"] == "set_aside" and end["contested_status"] == "breach"
    assert end["failed_rules"] == state["failed_rules"]
    assert end["history"][:2] == state["history"]


def test_terminal_decline(journal):
    start = journal.capture(**BASE)
    for event in (dict(REPORT, account=False), dict(REPORT, verdict="met"), APPEAL):
        with pytest.raises(ValueError):
            add(journal, start, event)
    stop = add(journal, start, dict(REPORT, account="decline"))
    assert stop["status"] == "declined"
    assert not {"failed_rules", "faithful", "packet"} & stop.keys()
    with pytest.raises(ValueError):
        add(journal, stop, REPORT)


def test_blind_appeal_and_disjoint_calibration(journal):
    start = hearing(journal)
    assert set(start["packet"]) == {"question", "controls"}
    for event in (review("south"), screen("north"), APPEAL):
        with pytest.raises(ValueError):
            add(journal, start, event)
    failed = add(journal, start, dict(screen("south"), c="supported"))
    assert (
        failed["packet"] == start["packet"] and "south" not in failed["available_slots"]
    )
    q = add(journal, failed, screen("east"))
    assert set(q["packet"]) == {"question", "concern", "reply"}
    for event in (
        review("south"),
        review("west"),
        review("east", "supported", "ambiguous"),
    ):
        with pytest.raises(ValueError):
            add(journal, q, event)
    original = add(journal, q, review("east", "unsupported", "misses_concern"))
    disputed = add(journal, original, APPEAL)
    assert disputed["packet"] == start["packet"]
    for s in ("north", "south", "east"):
        with pytest.raises(ValueError):
            add(journal, disputed, screen(s))
    fresh = add(journal, disputed, screen("west"))
    assert fresh["packet"] == q["packet"]
    escalate = add(journal, fresh, review("west"))
    assert escalate["status"] == "escalated"
    final = add(
        journal,
        add(journal, escalate, screen("centre")),
        review("centre", "supported", "addresses_concern"),
    )
    assert final["status"] == "supported" and final["contested_status"] == "unsupported"
    with pytest.raises(ValueError):
        add(journal, final, APPEAL)


def test_exhaustion_never_forces_a_decision(journal):
    state = hearing(journal)
    for i, slot in enumerate(SLOTS[1:]):
        if i == 2:
            assert state["status"] == "unresolved" and "packet" not in state
            state = add(journal, state, APPEAL)
        state = add(journal, add(journal, state, screen(slot)), review(slot))
    assert state["status"] == "unresolved" and "packet" not in state
    with pytest.raises(ValueError):
        add(journal, state, APPEAL)


def test_stale_writer_wrong_case_and_rollback(tmp_path):
    path = tmp_path / "journal.sqlite"
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(path)) as other:
        first, second = Journal(db), Journal(other)
        a, b = first.capture(**BASE), second.capture(**BASE)
        with pytest.raises(ValueError):
            first.inspect(a["case"], b["head"])
        result = add(first, a, REPORT)
        with pytest.raises(ValueError):
            add(second, a, dict(REPORT, account="both"))
        assert second.inspect(a["case"], result["head"]) == result
        for sql in (
            "DELETE FROM evidence",
            "UPDATE evidence SET body='{}'",
            "INSERT OR REPLACE INTO evidence SELECT * FROM evidence",
        ):
            with pytest.raises(sqlite3.IntegrityError), db:
                db.execute(sql)
        # Simulate storage replacement outside the operator interface.
        with db:
            db.execute("DROP TRIGGER block_DELETE")
            db.execute("DELETE FROM evidence WHERE seq=1")
        with pytest.raises(ValueError):
            second.inspect(a["case"], result["head"])


def test_changed_capture_and_invalid_rehashed_transition(journal):
    a = journal.capture(**BASE)
    db = journal.db
    body = canonical(dict(BASE, kind="capture", observed="neither"))
    with db:
        db.execute("DROP TRIGGER block_UPDATE")
        db.execute("UPDATE evidence SET body=?", (body,))
    with pytest.raises(ValueError):
        journal.inspect(a["case"], a["head"])
    wrong = canonical(APPEAL)
    with db:
        db.execute("INSERT INTO evidence VALUES(?,1,?)", (a["case"], wrong))
    tip = digest(a["case"], 0, None, body)
    with pytest.raises(ValueError):
        journal.inspect(a["case"], digest(a["case"], 1, tip, wrong))


def test_reject_policy_dependent_cache_and_changed_stream(tmp_path):
    reports = [0] * 9600
    assert len(blind_panel(reports)) == 200
    reports[3 * 25 + 1] = 2
    with pytest.raises(ValueError):
        blind_panel(reports)
    path = tmp_path / "bad.stream"
    path.write_text("damaged")
    with pytest.raises(ValueError):
        run(path, tmp_path / "ignored")
    assert not (tmp_path / "ignored").exists()


def test_cli_strict_json_and_reopen(tmp_path):
    cmd = [sys.executable, "-m", "evaluation.evidence", str(tmp_path / "case.db")]
    first = json.loads(
        subprocess.check_output([*cmd, "capture"], input=json.dumps(BASE), text=True)
    )
    args = [*cmd, "append", first["case"], first["head"]]
    invalid = subprocess.run(
        args,
        input='{"kind":"report","account":"both","account":"neither"}',
        text=True,
        capture_output=True,
    )
    assert invalid.returncode != 0 and not invalid.stdout
    last = json.loads(
        subprocess.check_output(args, input=json.dumps(REPORT), text=True)
    )
    assert last["status"] == "breach"
    assert (
        json.loads(
            subprocess.check_output([*cmd, "inspect", last["case"], last["head"]])
        )
        == last
    )
