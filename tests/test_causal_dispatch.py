"""The trusted dispatch is the action requested on that connection, not a tag."""

import pytest

from evaluation import causal_dispatch_study as study
from evaluation import causal_provenance as gate


@pytest.mark.parametrize(
    "fault,policy,shared,applied",
    [
        ("intact", "bound", True, 4),
        ("renamed", "bound", False, 4),
        ("body", "tag", True, 0),
        ("packet", "tag", True, 4),
        ("packet", "tag", False, 0),
        ("packet", "return", True, 0),
        ("joint", "directory", False, 4),
        ("joint", "return", False, 0),
        ("redirect", "return", False, 4),
        ("redirect", "bound", False, 0),
        ("mixed", "bound", True, 2),
        ("initial", "bound", True, 4),
    ],
)
def test_actual_pending_action(tmp_path, fault, policy, shared, applied):
    p = tmp_path / "ledger"
    inputs, _ = study.inputs()
    jobs = study.siblings({k: inputs[k] for k in range(1, 5)}, shared)
    gate.provision(p, jobs.values(), {a.parent for a in jobs.values()})
    first = list(study.perform(p, jobs, fault, policy, False))
    assert sum(r[-1] == "applied" for r in first) == applied
    assert sum(gate.settle(p, a) == "fulfilled" for a in jobs.values()) == applied
    if fault in ("joint", "redirect", "packet", "initial"):
        assert all(r[0] != r[1] for r in first)
    again = list(study.perform(p, jobs, "intact", policy, False))
    assert sum(r[-1] == "applied" for r in again) == 4 - applied
    assert all(gate.settle(p, a) == "fulfilled" for a in jobs.values())


def test_withdraw_one_of_two_edges_on_the_same_channel(tmp_path):
    p = tmp_path / "ledger"
    inputs, _ = study.inputs()
    jobs = study.siblings({k: inputs[k] for k in (1, 2)}, True)
    assert jobs[1].channel == jobs[2].channel
    gate.provision(p, jobs.values(), [jobs[1].parent])
    result = list(study.perform(p, jobs, "intact", "bound", True))
    assert [r[-1] for r in result] == ["held", "applied"]
    assert gate.settle(p, jobs[1]) == "fulfilled"
    assert gate.settle(p, jobs[2]) == "held"
