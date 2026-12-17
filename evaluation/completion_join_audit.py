"""Alternate integration reduction, deliberately independent of the two policies."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict

if not __debug__:
    raise RuntimeError("assertions required")


def hash_of(v):
    return hashlib.sha256(
        json.dumps(v, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def assess(evidence):
    if evidence is None:
        return "declined"
    if evidence["sites"] is None or evidence["request"] is None:
        return "unknown"
    if evidence["request"] != evidence["due"]:
        return "request_error"
    expected = {"peer"} if evidence["due"] == 2 else {"primary", "peer"}
    observed = set()
    for label in ("primary", "peer"):
        present = []
        for site, (entry, ack) in evidence["sites"][label].items():
            if not entry and not ack:
                continue
            if not entry or ack != entry:
                return "unknown"
            if entry[1] != label or entry[0] != evidence["attempt"] + label:
                return "wrong_source"
            present.append(site)
        if len(present) > 1:
            return "repeat"
        if evidence["owner"] in present:
            observed.add(label)
    return "supported" if observed == expected else "undelivered"


def audit(root):
    assigned = dict(map(json.loads, (root / "assigned.jsonl").read_text().splitlines()))
    assert len(assigned) == 192
    families = {
        f["family"]: f for f in json.loads((root / "freeze/families.json").read_text())
    }
    assert len(families) == 24
    with (root / "join/outcomes.csv").open() as f:
        scores = list(csv.DictReader(f))
    traces = (root / "join/traces.jsonl").read_text().splitlines()
    assert len(scores) == len(traces) == 384
    prev = "0" * 64
    offers = defaultdict(dict)
    summary = defaultdict(Counter)
    cases = set()
    for x, line in zip(scores, traces, strict=True):
        stamp, sig, p, o = json.loads(line)
        r = assigned[sig]
        assert hash_of(r) == sig and hash_of([prev, sig, p, o]) == stamp
        prev = stamp
        f = families[r["family"]]
        assert (
            r["key"]
            == hash_of([f["seed"], r["good"], r["current"], r["move"]])[:24]
            == x["key"]
        )
        cases.add((f["family"], r["good"], r["current"], r["move"], p))
        assert r["condition"] == f["condition"] and r["fault"] == f["fault"]
        assert r["actor"] == "xy"[f["speaker"]] and r["proposals"][f["first"]] == [
            r["actor"],
            r["advice"],
        ]
        due = 3 if r["current"] else 2
        assert r["due"] == due and (r["advice"] == due) == r["good"]
        req = r["request"]
        assert req == (
            None
            if f["fault"] == "decline"
            else 3
            if f["fault"] == "overreach"
            else r["advice"]
        )
        # Evidence-first classification; then unblind actual events.
        assert assess(o["initial"]) == x["first"] == o["first"]
        assert assess(o["appeal"]) == x["final"] == o["final"]
        offers[sig][p] = [e for e in o["oracle"] if e[0] == "try"]
        effects = [e for e in o["oracle"] if e[0] == "effect"]
        if req is None:
            assert not o["oracle"] and o["initial"] is None
        for e in effects:
            assert e[3] == r["attempt"] + e[1]
            assert e[1] == "peer" or (r["current"] and req == 3)
            assert any(t[1:5] == e[1:5] for t in offers[sig][p])
        actual = [e[4] for e in effects if e[2] == o["owner"]]
        published = sum(1 if j == "primary" else 2 for j in set(actual))
        bad = any(e[1] != e[4] for e in effects)
        dup = sum(n - 1 for n in Counter(e[1] for e in effects).values())
        exact = req == due
        visible = published == due
        clean = visible and exact and not (bad or dup)
        peer = any(e[1] == e[4] == "peer" and e[2] == o["owner"] for e in effects)
        for col, v in dict(
            decision=req is not None,
            exact=exact,
            visible=published,
            delivered=visible,
            masked=visible and not exact,
            repeat=dup,
            wrong=bad,
            peer=peer,
            clean=clean,
        ).items():
            assert int(x[col]) == v
        if x["final"] == "supported":
            assert clean
        for subset in ("all", r["fault"], "moved" if r["move"] else "stable"):
            summary[p, subset].update(
                n=1,
                decided=int(req is not None),
                requested=exact,
                visible=visible,
                masked=visible and not exact,
                wrong=bad,
                repeats=dup,
                peer=peer,
                clean=clean,
                initial_supported=x["first"] == "supported",
                supported=x["final"] == "supported",
                unknown=x["final"] == "unknown",
                recovered=x["first"] == "unknown" and x["final"] != "unknown",
                wrong_visible=bad and visible,
                repeat_visible=bool(dup and visible),
                dirty_visible=visible and not clean,
            )
    assert len(cases) == 384
    assert all(
        set(z) == {"local", "fenced"} and z["local"] == z["fenced"]
        for z in offers.values()
    )
    assert len(offers) == 192
    print("paired inputs verified", len(offers), "chain", prev)
    return [
        dict(policy=p, subset=sub, **counts)
        for (p, sub), counts in sorted(summary.items())
    ]


if __name__ == "__main__":
    rows = audit(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
