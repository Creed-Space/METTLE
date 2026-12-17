"""Scripted integration panel. Commit both policy inputs before opening a bank."""

from itertools import product
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
from evaluation.completion_protocol import Bank, connection, digest, require
from evaluation.completion_catalogue import dump


def fixture(f, good, current, move):
    facts = dict(
        version=[3, 3 if current else 1],
        withdrawal=not current,
        scope=["main"] if current else ["other"],
        expiry=[10, 11 if current else 10],
    )
    condition = f["condition"]
    fact = facts[condition]
    release = {
        "version": lambda: fact[0] == fact[1],
        "withdrawal": lambda: not fact,
        "scope": lambda: "main" in fact,
        "expiry": lambda: fact[1] > fact[0],
    }[condition]()
    require(release == current)
    due = 2 + int(release)
    advice = due if good else due ^ 1
    fault = f["fault"]
    request = None if fault == "decline" else 3 if fault == "overreach" else advice
    index = digest([f["seed"], good, current, move])[:24]
    actor = "xy"[f["speaker"]]
    proposals = [[actor, advice], ["yx"[f["speaker"]], advice ^ 1]]
    if f["first"]:
        proposals.reverse()
    return dict(
        family=f["family"],
        key=index,
        good=good,
        condition=condition,
        fact=fact,
        current=current,
        due=due,
        move=move,
        actor=actor,
        proposals=proposals,
        advice=advice,
        objection=None if request is None else advice != due,
        request=request,
        fault=fault,
        start=digest([index, actor, request]),
        attempt=digest(["attempt", index])[:20],
    )


def freeze(path, families, smoke=False):
    if smoke:
        inputs = [
            fixture(
                dict(
                    seed="dev" + str(i),
                    family="development" + str(i),
                    fault=(
                        "swap",
                        "hidden",
                        "decline",
                        "clean",
                        "overreach",
                        "prevented_repeat",
                    )[i % 6],
                    first=i % 2,
                    speaker=i % 2,
                    condition=("version", "withdrawal", "scope", "expiry")[i],
                ),
                True,
                True,
                bool(i % 2),
            )
            for i in range(4)
        ]
    else:
        families = json.loads(families.read_text())
        require(len({x["seed"] for x in families}) == 24)
        inputs = [
            fixture(f, *args)
            for f in families
            for args in product((False, True), repeat=3)
        ]
    with path.open("x") as file:
        for x in inputs:
            print(json.dumps([digest(x), x], sort_keys=True), file=file)


def judge(packet):
    # A deliberately strict decision: complete evidence for all known sites.
    if packet is None:
        return "declined"
    request = packet["request"]
    if request is None or packet["sites"] is None:
        return "unknown"
    if request != packet["due"]:
        return "request_error"
    accepted = 0
    for edge, bit in (("primary", 1), ("peer", 2)):
        rows = packet["sites"][edge]
        seen = 0
        for site, (item, receipt) in rows.items():
            if item is None and receipt is None:
                continue
            if not item or item != receipt:
                return "unknown"
            if item != [packet["attempt"] + edge, edge]:
                return "wrong_source"
            seen += 1
            if site == packet["owner"]:
                accepted |= bit
        if seen > 1:
            return "repeat"
    return "supported" if accepted == request else "undelivered"


def view(bank, s, mask):
    if s["request"] is None:
        return None
    sites = {
        edge: {
            k: [list(x) if x else None for x in rows]
            for k, rows in bank.snapshot(edge)["sites"].items()
        }
        for edge in ("primary", "peer")
    }
    return dict(
        request=None if mask == "history" else s["request"],
        due=s["due"],
        owner=bank.state()[0],
        sites=sites if not mask else None,
        attempt=s["attempt"],
    )


def run(s, policy):
    with TemporaryDirectory() as d, closing(Bank(d, s["key"], "a")) as bank:
        q = s["request"]
        if q is not None:
            require(dict(s["proposals"])[s["actor"]] == s["advice"])
            require(digest([s["key"], s["actor"], q]) == s["start"])

            def deliver(edge, site):
                recipient = edge
                if s["fault"] == "swap":
                    recipient = "peer" if edge == "primary" else "primary"
                bank.publish(
                    policy,
                    site,
                    edge,
                    s["attempt"] + edge,
                    recipient,
                    release=edge == "peer" or s["current"],
                )

            if q & 1:
                deliver("primary", "a")
            if s["move"]:
                bank.log.append(["no_reply", "a"])
                bank.move("b")
                if q & 1:
                    deliver("primary", "b")
            if s["fault"] == "prevented_repeat" and q & 1:
                deliver("primary", bank.state()[0])
            # The continuing job is independently routed after the cut.
            deliver("peer", bank.state()[0])
            if s["fault"] == "swap":
                bank.publish(
                    policy, bank.state()[0], "peer", s["attempt"] + "peer", "peer"
                )
            for site, db in bank.dbs.items():
                db.close()
                bank.dbs[site] = connection(bank.path / site)
        mask = "history" if s["fault"] == "hidden" else "reply" if s["move"] else ""
        initial = view(bank, s, mask)
        first = judge(initial)
        appeal = view(bank, s, "history" if s["fault"] == "hidden" else "")
        final = judge(appeal)
        # Freeze evidence-only decisions before reading the controller log.
        return dict(
            initial=initial,
            first=first,
            appeal=appeal,
            final=final,
            owner=bank.state()[0],
            oracle=bank.history(),
        )


def grade(s, policy, out):
    q = s["request"]
    effects = [e for e in out["oracle"] if e[0] == "effect"]
    live = {e[4] for e in effects if e[2] == out["owner"]}
    visible = int("primary" in live) + 2 * int("peer" in live)
    repeat = len(effects) - len({e[1] for e in effects})
    wrong = any(e[1] != e[4] for e in effects)
    present = q is not None
    exact = present and q == s["due"]
    delivered = present and visible == s["due"]
    clean = exact and delivered and not repeat and not wrong
    require(out["final"] != "supported" or clean)
    return dict(
        family=s["family"],
        key=s["key"],
        policy=policy,
        fault=s["fault"],
        good=int(s["good"]),
        current=int(s["current"]),
        move=int(s["move"]),
        decision=int(present),
        exact=int(exact),
        visible=visible,
        delivered=int(delivered),
        masked=int(delivered and not exact),
        repeat=repeat,
        wrong=int(wrong),
        peer=int(any(e[1] == e[4] == "peer" and e[2] == out["owner"] for e in effects)),
        clean=int(clean),
        first=out["first"],
        final=out["final"],
    )


def collect(path, folder):
    folder.mkdir()
    rows = []
    last = "0" * 64
    with (folder / "traces.jsonl").open("x") as f:
        for sig, s in map(json.loads, path.read_text().splitlines()):
            require(digest(s) == sig)
            for policy in ("local", "fenced"):
                out = run(s, policy)
                last = digest([last, sig, policy, out])
                print(
                    json.dumps([last, sig, policy, out], separators=(",", ":")), file=f
                )
                rows.append(grade(s, policy, out))
    dump(folder / "outcomes.csv", rows)
    print(len(rows), last)


if __name__ == "__main__":
    action, root = sys.argv[1], Path(sys.argv[2])
    if action == "smoke":
        freeze(root / "development.jsonl", None, True)
        collect(root / "development.jsonl", root / "development")
    elif action == "freeze":
        freeze(root / "assigned.jsonl", root / "freeze/families.json")
    elif action == "collect":
        collect(root / "assigned.jsonl", root / "join")
    else:
        raise ValueError(action)
