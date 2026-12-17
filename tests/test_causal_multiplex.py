"""A genuine active sibling can still be the wrong initiator on one stream."""

import pytest

from evaluation import causal_multiplex_study as study
from evaluation import causal_provenance as gate


@pytest.mark.parametrize(
    "mode,sequence,order,policy,first_writes,misdirected",
    [
        ("clean", "lr", "reverse", "service", 0, 0),
        ("clean", "rl", "reverse", "anchor", 24, 0),
        ("cross", "lr", "reverse", "service", 24, 24),
        ("cross", "lr", "forward", "active", 24, 24),
        ("cross", "rl", "reverse", "position", 0, 0),
        ("joint", "rl", "forward", "position", 24, 24),
        ("joint", "lr", "reverse", "anchor", 0, 0),
        ("lost", "lr", "forward", "anchor", 0, 0),
        ("common", "lr", "forward", "anchor", 24, 24),
        ("common", "left", "forward", "anchor", 0, 0),
        ("joint", "right", "reverse", "anchor", 0, 0),
        ("clean", "none", "forward", "anchor", 0, 0),
    ],
)
def test_one_stream(tmp_path, mode, sequence, order, policy, first_writes, misdirected):
    p = tmp_path / "ledger"
    jobs = study.JOBS
    gate.provision(p, jobs.values(), {a.parent for a in jobs.values()})
    starts = {"lr": [0, 1], "rl": [1, 0], "left": [0], "right": [1], "none": []}[
        sequence
    ]
    winners = {}
    for step in ("start", "retry"):
        if step == "retry":
            mode, order = "clean", "forward"
        rows = list(study.deliver(p, mode, sequence, order, policy, step))
        assert len(rows) == 12 * len(starts)
        for left, arrival, _, _, target, _, _, _, result in rows:
            if result == "applied":
                assert target not in winners
                winners[target] = left + starts[arrival - 1]
        assert len(winners) == (first_writes if step == "start" else len(rows))
        assert sum(k != v for k, v in winners.items()) == misdirected
        for i, job in jobs.items():
            assert gate.settle(p, job) == ("fulfilled" if i in winners else "held")
