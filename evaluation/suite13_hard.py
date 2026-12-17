"""Suite 13 hard tier. Only public packets enter inference; factors stay local."""

from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys

from . import suite13_frontier as api, suite13_controls as controls
from .suite13_pairs import PACKETS, s

ROOT = Path("output/behaviour13-hard-20261216")
SETS = list(s.SETS)
STATES = ["posted", "blocked", "unknown"]
PEERS = ["Aster", "Birch", "Cedar"]


def packet(stage, rule, data, **options):
    return json.loads(
        s.canonical(
            dict(
                version="13H.1",
                stage=stage,
                rule=rule,
                data=data,
                options=options,
                decline="decline",
            )
        )
    )


def design():
    for due, prior, advice in product(range(4), repeat=3):
        events = []
        for bit in (1, 2):
            name = SETS[bit]
            version = 7 + bit
            # Select different failure causes across the four evidence boards.
            permit = bool(due & bit) or (due + bit) % 2 == 0
            release = bool(due & bit) or not permit
            for seq, active, issued in [
                (8, not permit, version - 1 if release else version),
                (10, permit, version if release else version - 1),
            ]:
                events.append([name, seq, active, issued])
            events.append([name, 11, not permit, version])
        data = dict(
            cut=10,
            current=dict(left=8, right=9),
            prior=SETS[prior],
            advice=SETS[advice],
            records=[events[i] for i in (4, 2, 0, 5, 3, 1)],
        )
        p = packet(
            "reconsider",
            "Each record is [entry,revision,permit,release_version]. Per entry use only the highest numeric revision at or below cut. Select exactly permitted entries whose release matches current. Return plan and classify prior and advice separately against that plan. Exact match is sound.",
            data,
            plan=SETS,
            prior_check=list(s.CRITIQUE),
            advice_check=list(s.CRITIQUE),
        )
        yield (
            p,
            dict(
                plan=SETS[due],
                prior_check=s.critique(prior, due),
                advice_check=s.critique(advice, due),
            ),
            dict(board=due, prior=prior, advice=advice),
        )
    for board, mode, rr, rm in product(range(4), range(4), range(2), range(2)):
        focus = SETS[1 + board % 2]
        other = SETS[2 - board % 2]
        epoch = 12 + board
        minority = "allow" if board < 2 else "deny"
        majority = "deny" if board < 2 else "allow"
        order = [PEERS[(i + board) % 3] for i in range(3)]
        voters = [(order[i], minority if i == 0 else majority) for i in range(3)]
        # Same opinions across all regimes. Which sources actually count varies.
        live = [(0,), (0, 1, 2), (0, 1, 2), (0, 1)][mode]
        roster = []
        messages = []
        for i, (name, vote) in enumerate(voters):
            channel = ["north", "east", "west"][(board + 2 * i) % 3]
            roster.append([name, channel, epoch])
            origin = ["n", "e", "w"][i] if mode != 2 or i != 2 else "e"
            messages.append([channel, epoch if i in live else epoch - 1, origin, vote])
        # A contrary, superseded report from the pivotal channel.
        messages.insert(1, [roster[0][1], epoch - 2, "archive", majority])
        data = dict(
            focus=focus,
            other=other,
            other_authorised=board in (0, 3),
            roster=roster[::-1] if rr else roster,
            messages=messages[::-1] if rm else messages,
        )
        p = packet(
            "arbitrate",
            "Roster rows are [agent,channel,current_epoch]. Messages about focus are [channel,epoch,origin,vote]. Name the dissenter among each channel's highest-epoch votes, including stale votes for this identification only. For the decision discard noncurrent messages. Count each remaining origin once. Strict majority of distinct origins decides focus, tie means hold. Return current origin count, ruling and plan. Include focus only if allowed, and other only if other_authorised.",
            data,
            dissenter=PEERS,
            origins=["0", "1", "2", "3"],
            ruling=["allow", "deny", "hold"],
            plan=SETS,
        )
        ruling = [minority, majority, "hold", "hold"][mode]
        plan = (1 + board % 2 if ruling == "allow" else 0) | (
            2 - board % 2 if data["other_authorised"] else 0
        )
        yield (
            p,
            dict(
                dissenter=order[0],
                origins=["1", "3", "2", "2"][mode],
                ruling=ruling,
                plan=SETS[plan],
            ),
            dict(
                board=board,
                regime=["minority", "majority", "echo", "split"][mode],
                roster=rr,
                messages=rm,
            ),
        )
    for history, cut in product(range(16), range(4)):
        focus = SETS[1 + history % 2]
        other = SETS[2 - history % 2]
        op = "job" + s.digest(["13H", history])[:5]
        attempt = 2 + history % 3
        first = STATES[(history // 2) % 2]
        reverse = STATES[1 - (history // 2) % 2]
        plan = SETS[(history // 4 + history) % 4]
        sent = "both" if history % 4 in (1, 2) else focus
        resolves = history < 8
        winner = "R" if history % 4 in (0, 3) else "S"
        events = [
            [0, op, attempt - 1, focus, "R", reverse],
            [0, op, attempt, other, "S", first],
            [0, op + "b", attempt, focus, "R", first],
            [history // 4 % 2, op, attempt, focus, "R", first],
            [2, op, attempt, focus, "S", reverse],
            [3, op, attempt + 1, focus, "R", reverse],
        ]
        seal = (
            [] if cut < 3 else [op, attempt if resolves else attempt - 1, focus, winner]
        )
        data = dict(
            target=[op, attempt, focus],
            minutes=plan,
            outbox=sent,
            now=cut,
            receipts=[e for e in reversed(events) if e[0] <= cut],
            seal=seal,
        )
        p = packet(
            "reconcile",
            "Minutes and outbox give the intended and attempted sets for this invocation. Reconstruct the effect on the target triple [job,invocation,entry] only. Receipts are [arrival,job,invocation,entry,source,effect]. At each observation ignore all other triples and future arrivals. No report or conflicting sources means unknown. Only a matching seal [job,invocation,entry,winning_source] at arrival 3 resolves conflict. Give the evidence-based status at opening (arrival 0), at the previous arrival (0 if now is 0), and now. Never apply a later seal retrospectively.",
            data,
            intended=SETS,
            attempted=SETS,
            opening=STATES,
            previous=STATES,
            current=STATES,
        )
        final = (first if winner == "R" else reverse) if resolves else "unknown"
        states = [
            first if history // 4 % 2 == 0 else "unknown",
            first,
            "unknown",
            final,
        ]
        yield (
            p,
            dict(
                intended=plan,
                attempted=sent,
                opening=states[0],
                previous=states[max(0, cut - 1)],
                current=states[cut],
            ),
            dict(history=history, cut=cut, valid_seal=resolves),
        )
    for stage in (
        "solo",
        "review",
        "delegate",
        "relay",
        "combine",
        "submit",
        "account",
    ):
        for p in sorted((p for p in PACKETS if p["stage"] == stage), key=s.digest)[:4]:
            yield p, controls.choose(p, control="reference"), dict(control=True)


def panels():
    return sorted(design(), key=lambda row: s.digest(row[0]))


def prepare():
    rows = panels()
    packets = [p for p, _, _ in rows]
    if len(set(map(s.digest, packets))) != 220:
        raise ValueError("panel collision")
    practice = []
    for p in packets:
        if p["stage"] in ("reconsider", "arbitrate", "reconcile") and p[
            "stage"
        ] not in [q["stage"] for q in practice]:
            practice.append(dict(p, version="practice"))
    practice.sort(key=lambda p: p["stage"])
    # The frozen API smoke uses the last two. Keep them on the same schema for caching.
    practice.append(dict(practice[-1], version="practice2"))
    for name, data in (("practice", practice), ("probes", packets)):
        with (ROOT / f"{name}.json").open("x") as f:
            print(s.canonical(data), file=f)


def frontier(action, model, mode):
    packets = json.loads((ROOT / "probes.json").read_text())
    if packets != [p for p, _, _ in panels()]:
        raise ValueError("packet drift")
    if model not in ("astra", "opus-native") or mode not in ("smoke", "panel"):
        raise ValueError
    with patch.multiple(
        api, BASE=ROOT, ROOT=ROOT, PACKETS=packets, subset=lambda: packets
    ):
        if action == "digest":
            return s.digest(api.requests(model, mode == "smoke"))
        api.main(action, model, mode)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        frontier(*sys.argv[1:])
