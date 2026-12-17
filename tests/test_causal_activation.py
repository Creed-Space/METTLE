"""Two pending effects on one logical channel. Only a GO on this request starts it."""

from contextlib import ExitStack
from itertools import product
from select import select
import socket
from uuid import uuid4

import pytest

from evaluation import causal_provenance as gate
from evaluation.receiver_freshness import transaction

JOBS = (
    gate.Action("root", "notice", "blue", 1, 1),
    gate.Action("root", "copy", "green", 1, 1),
)


def release(p, active, policy, redirect):
    """Return physical source per attempt. This trace is kept out of the gate."""
    with ExitStack() as stack:
        senders, receivers = {}, {}
        for i in range(2):
            tx, rx = socket.socketpair()
            senders[i] = stack.enter_context(tx)
            receivers[i] = stack.enter_context(rx)
            tx.settimeout(3)
            rx.settimeout(3)
            if i in active:
                tx.sendall(b"GO")
        trace = {}
        for i, peer in reversed(list(receivers.items())):
            if not select([peer], [], [], 0)[0]:
                continue
            assert peer.recv(2, socket.MSG_WAITALL) == b"GO"
            target = 1 - i if redirect else i
            attempt = uuid4().hex
            route = peer if policy == "pinned" else receivers[target]
            route.sendall(attempt.encode())
            [ready] = select(list(senders.values()), [], [], 3)[0]
            source = next(j for j, endpoint in senders.items() if endpoint is ready)
            tag = ready.recv(32, socket.MSG_WAITALL).decode()
            assert tag == attempt
            if policy == "standing" or source in active:
                gate.observe(p, tag, JOBS[source])
            gate.execute(p, gate.Delivery(JOBS[target], attempt, JOBS[i].channel))
            trace[attempt] = i
        return trace


def outcomes(p, trace):
    for job in JOBS:
        result = gate.settle(p, job)
        with transaction(p) as c:
            uses, attempt = c.execute(
                "SELECT uses,attempt FROM rx.effects WHERE parent=? AND edge=?", job[:2]
            ).fetchone()
        assert uses in (0, 1)
        assert (result == "fulfilled") == bool(uses)
        yield trace[attempt] if uses else None


@pytest.mark.parametrize("policy", ["standing", "active", "pinned"])
@pytest.mark.parametrize("left,right", list(product([False, True], repeat=2)))
def test_only_the_initiating_request_may_win(tmp_path, policy, left, right):
    active = {i for i, start in enumerate((left, right)) if start}
    p = tmp_path / "ledger"
    gate.provision(p, JOBS, ["root"])
    trace = release(p, active, policy, redirect=True)
    first = list(outcomes(p, trace))
    for i in range(2):
        wrong = 1 - i in active and (
            policy == "standing" or (policy == "active" and i in active)
        )
        assert first[i] == (1 - i if wrong else None)

    # A repaired retry can restore the right counts without restoring the cause.
    trace.update(release(p, active, policy, redirect=False))
    final = list(outcomes(p, trace))
    for i, cause in enumerate(first):
        assert final[i] == (cause if cause is not None else i if i in active else None)
    if policy == "pinned":
        assert final == [i if i in active else None for i in range(2)]
