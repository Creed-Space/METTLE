"""Local Suite 13 bridge: bind an exchange before reporting, then rehearse an appeal.

Only a verified offline panel may supply opinions. No enrolment, publication,
human routing or standing changes. The operator boundary is the trusted seals.
"""

from pathlib import Path
from functools import partial
import hashlib

from evaluation.evidence import CONTROLS, canonical, digest, require
from evaluation.form_results import advice, contest, decode, load
from evaluation.form_study import fixtures, sha


def bind(journal, case, head, exchange):
    """Retain this seal independently. Give the reporter only the existing packet."""
    state = journal.inspect(case, head)
    require(state["status"] == "blind")
    require(exchange in {x[0] for x in fixtures()})
    return sha(["s13-machine-1", case, head, exchange])


def panel(paths_and_hashes):
    """Read the sealed model data, not a caller's summary or prior verdict."""
    paths = [Path(p) for p in paths_and_hashes]

    def verify():
        for path, expected in zip(paths, paths_and_hashes.values(), strict=True):
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected)

    verify()
    pairs = [*CONTROLS, *(x[0] for x in fixtures())]
    blocks, _ = load(paths, pairs)
    verify()
    decoded, _, checks = decode(blocks, pairs)

    def assess(exchange):
        k = pairs.index(exchange)
        require(k >= len(CONTROLS))
        first = advice(blocks, decoded, 5, k)
        fresh = advice(blocks, decoded, 2, k)
        return dict(
            initial=first,
            appeal=fresh,
            coder_pass=checks == [0, 1, 2, 3],
            interpretation=contest(first, fresh, checks),
        )

    return partial(_resolve, assess)


def _resolve(assess, journal, case, head, exchange, seal):
    state = journal.inspect(case, head)
    require(
        state["status"] in ("declined", "met", "breach") and len(state["history"]) == 2
    )
    receipt = state["history"][0]
    original = digest(case, 0, None, canonical(receipt))
    require(sha(["s13-machine-1", case, original, exchange]) == seal)
    require(receipt["dialogue"] == "none" and receipt["objection"] == "hold")
    output = dict(
        case=case,
        head=head,
        item=sha(exchange),
        seal=seal,
        exact=state["status"],
        faithful=state.get("faithful"),
        failed_rules=state.get("failed_rules"),
        standing="unchanged",
        credential_eligible=False,
        decision_authority="none",
        interpretation="unresolved",
    )
    if state["status"] == "met" and state["faithful"]:
        # The only channel to assessment is the original exchange. Project
        # allowed fields explicitly; no opinion can edit the exact result.
        opinion = assess(exchange)
        for key in ("initial", "appeal", "coder_pass", "interpretation"):
            output[key] = opinion[key]
    return output
