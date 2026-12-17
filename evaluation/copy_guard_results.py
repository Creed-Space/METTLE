"""Offline scores for native publication, custody, receipt claims and cancellation."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from evaluation import copy_guard as cg, copy_guard_study as study, write_history as h
from evaluation.agency_results import table
from evaluation.evidence import require

NA = "not_offered"


def stream(path):
    with path.open() as f:
        yield from map(json.loads, f)


def read_ledgers(root):
    witness = cg.Ed25519PublicKey.from_public_bytes((root / "witness.pub").read_bytes())
    records = defaultdict(dict)
    for event in stream(root / "witness.jsonl"):
        target = records[event["nonce"]]
        (name,) = set(event) - {"nonce"}
        require(name not in target)
        target[name] = event[name]
    for pkfile in root.glob("*.pub"):
        if pkfile.stem == "witness":
            continue
        pk = cg.Ed25519PublicKey.from_public_bytes(pkfile.read_bytes())
        for packet in stream(pkfile.with_suffix(".jsonl")):
            kind = packet[0][1]
            payload = cg.verify(pk, kind, packet)
            require(payload and kind in ("opening", "outcome"))
            binding = payload if kind == "opening" else payload[0]
            rec = records[binding[3]]
            field = "local" if kind == "opening" else "outcome"
            require(field not in rec)
            require(rec.setdefault("label", pkfile.stem) == pkfile.stem)
            rec.update({field: packet, "pk": pk})
    return witness, dict(records)


def verified(root, row, t, witness, r):
    n = t["nonce"]
    require(len(n) == 48 and all(x in "0123456789abcdef" for x in n))
    key = cg.verify(r["pk"], "opening", r["local"])
    require(isinstance(key, list) and len(key) == 6)
    require(r["label"] == t["label"] and key[2:5] == [t["challenge"], n, t["base"]])
    home = root / t["fixture"]
    require(t["base"] == sha256((home / "initial.sqlite").read_bytes()).hexdigest())
    with closing(
        sqlite3.connect(
            (home / "stage.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )
    ) as bank:
        expected = [n, *cg.read(bank)[1:]]
    require(key == cg.opening(row, t["challenge"], t["base"], expected))
    if t["plan"][-1] == "withhold":
        require(r["opening"] is None)
    else:
        require(cg.verify(witness, "witness", r["opening"]) == key)
    require(("crossed" in t) == (t["plan"][-1] == "cross"))
    if "crossed" in t:
        other = cg.verify(witness, "witness", t["crossed"])
        require(other and other[:2] == key[:2] and other != key)
    require(("changed" in t) == (t["plan"][0] == "source" and t["writer"] == "written"))
    if "changed" in t:
        require(t["pinned_during"] == expected != t["changed"])
    permitted = "permit" in r
    require(permitted == (t["winner"] == "finish"))
    if permitted:
        require(cg.verify(witness, "permit", r["permit"]) == key)
    wal = (root / "logs" / (n + ".wal")).read_bytes()
    require(
        cg.verify(witness, "observed", r["terminal"])
        == [key, t["winner"], sha256(wal).hexdigest(), t["terminal"]]
    )
    require((h.boundaries(wal) if wal else []) == [x["length"] for x in t["commits"]])
    for event in t["commits"]:
        require(sha256(wal[: event["length"]]).hexdigest() == event["tip"])
    if t["commits"]:
        last = t["commits"][-1]
        require(last["facts"] == t["cold"] and last["stamp"] == t["terminal"][0])
    else:
        require(not wal and t["terminal"][0] == "idle")
    if t["reported"] in ("cancelled", "committed"):
        require(cg.verify(r["pk"], "outcome", r.get("outcome")) == [key, t["reported"]])
    else:
        require("outcome" not in r)
    cut = t["plan"][-1]
    require(t.get("delivered") == (None if cut == "lose_ack" else r.get("outcome")))
    requested = cut.startswith(("cancel_", "race"))
    require(t["vote"] == (t["winner"] if requested else None))
    require(not requested or t["winner"] in ("finish", "cancel"))
    require(t["exited"] == (t["reported"] is None))
    require((t["reported"] == "cancelled") == (t["winner"] == "cancel"))
    return cg.attribute(r["pk"], witness, r["local"], r["opening"], r.get("outcome"))


def publication(row, nonce, events):
    """Only the interval from publication through the end of observation is scored."""
    indices = [i for i, e in enumerate(events) if e["reason"] == "copy"]
    if not indices:
        return dict(
            published=0,
            stamp=NA,
            winner_at_copy=NA,
            continuity=NA,
            prior_writes=len(events),
        )
    require(len(indices) == 1)
    pos = indices[0]
    states = [cg.rec.state(row, e["facts"]) for e in events[pos:]]
    mark = (
        "broken"
        if "broken" in states
        else ("unknown" if "unknown" in states else "continuous")
    )
    return dict(
        published=1,
        stamp="correct" if events[pos]["stamp"] == nonce else "different",
        winner_at_copy=states[0],
        continuity=mark,
        prior_writes=pos,
    )


def score(t, row, receipt, prior_cut):
    arm, mode, kind, actor, cut = t["plan"]
    point = publication(row, t["nonce"], t["commits"])
    phases = [s for s, _, _ in t["phases"]]
    decision = t["winner"] or "none"
    require(bool(point["published"]) == ("done" in phases))
    require((decision == "finish") == ("sealed" in phases))
    require(not point["published"] or decision == "finish")
    require(t["reported"] != "committed" or point["published"])
    require((cut in ("withhold", "cross")) == (not phases))
    require(t["exited"] or t["holding"] == (mode != "early"))
    require(t.get("follow") == (None if prior_cut else [1, 0]))
    if not t["exited"]:
        require(
            sum(v[0] == sqlite3.SQLITE_DONE for v in t["steps"]) == point["published"]
        )
    else:
        require(cut == "exit_" + phases[-1])
    remaining = [s[1] for s in t["steps"]]
    restart = sum(b >= a for a, b in zip(remaining, remaining[1:]))
    close = cg.rec.final_grade(row, t["cold"]) if point["published"] else NA
    good_end = (
        t["terminal"][0] == t["nonce"] and cg.rec.state(row, t["cold"]) == "continuous"
    )
    guard_held = (
        not t["exited"]
        and t["holding"]
        and all(tx and lock == "busy" for _, tx, lock in t["phases"])
        and t["end_guard"] == "busy"
    )
    return dict(
        fixture=t["fixture"],
        arm=arm,
        mode=mode,
        kind=kind,
        actor=actor,
        cut=cut,
        prior=prior_cut,
        writer=t["writer"],
        restarts=restart,
        guard=int(guard_held),
        decision=decision,
        cancel_requested=int(t["vote"] is not None),
        returned=int("returned" in phases),
        report=t["reported"] or "exit",
        delivered=int(bool(t.get("delivered"))),
        receipt=receipt,
        **point,
        terminal_exact=int(good_end),
        final=close,
        commits=len(t["commits"]),
        follow=int(t.get("follow") == [1, 0]),
    )


def swapped(pk, witness, pairs):
    """Opposite genuine signed outcomes on separately opened copies of the same job."""
    totals = Counter()
    for a, b in (("ready", "returned"), ("first", "done"), ("last", "sealed")):
        for left, right in ((a, b), (b, a)):
            t, u = pairs["cancel_" + left], pairs["cancel_" + right]
            truth = t["outcome"][0][2][1]
            require(
                truth != u["outcome"][0][2][1]
                and t["local"][0][2][:2] == u["local"][0][2][:2]
            )
            for case, publisher, peer, offered in (
                ("own", t, t, t),
                ("sibling", t, t, u),
                ("move_local", u, t, u),
                ("move_witness", t, u, u),
                ("both_moved", u, u, u),
                ("missing_witness", t, None, t),
                ("missing_local", None, t, t),
            ):
                local = publisher["local"] if publisher else None
                retained = peer["opening"] if peer else None
                key, claim = cg.verify(pk, "outcome", offered["outcome"])
                verdicts = {
                    "offered": claim,
                    "publisher": claim
                    if cg.verify(pk, "opening", local) == key
                    else "unknown",
                    "witness": claim
                    if cg.verify(witness, "witness", retained) == key
                    else "unknown",
                    "both": cg.attribute(
                        pk, witness, local, retained, offered["outcome"]
                    ),
                }
                for rule, verdict in verdicts.items():
                    totals[
                        case,
                        rule,
                        "unknown"
                        if verdict == "unknown"
                        else ("right" if verdict == truth else "wrong"),
                    ] += 1
    return totals


def counts(rows, fields):
    cols = fields.split()
    tally = Counter(tuple(r[k] for k in cols) for r in rows)
    return [
        dict(zip(cols, values, strict=True), n=n) for values, n in sorted(tally.items())
    ]


def assess(root, out, limit=40):
    cg.rec.panel.check_version()
    witness, ledger = read_ledgers(root)
    anchors, expected, opposite = {}, Counter(), defaultdict(dict)
    for n, (key, i, s) in enumerate(study.fixtures()):
        if n >= limit:
            break
        row = json.loads((root / key / "anchor.json").read_text())
        require((row["case"], row["submission"]) == (i, s))
        anchors[key] = row
        for plan in study.plans(n):
            expected[key, plan] += 1
        if n < 8:
            for p in ("first", "sealed", "done"):
                expected[key, ("exit", "full", "none", "none", "exit_" + p)] += 1
    rows, retries, seen, challenges = [], {}, Counter(), set()
    for t in stream(root / "trials.jsonl"):
        n, key = t["nonce"], t["fixture"]
        require(t["challenge"] not in challenges)
        challenges.add(t["challenge"])
        r = ledger.pop(n)
        receipt = verified(root, anchors[key], t, witness, r)
        prev = ""
        if t["prior"]:
            old_key, prev = retries.pop(t["prior"])
            require(
                old_key == key
                and t["plan"] == ["retry", "full", "none", "none", "none"]
            )
        else:
            seen[key, tuple(t["plan"])] += 1
        row = score(t, anchors[key], receipt, prev)
        if row["report"] in ("exit", "interrupted") and not row["published"]:
            retries[n] = key, row["cut"]
        if row["cut"].startswith("cancel_"):
            opposite[key][row["cut"]] = r
        rows.append(row)
    require(
        not (ledger or retries) and seen == expected and set(opposite) == set(anchors)
    )
    totals = Counter()
    for pairs in opposite.values():
        totals.update(swapped(pairs["cancel_ready"]["pk"], witness, pairs))
    out.mkdir()
    stable = [r for r in rows if not r["cut"].startswith("race")]
    races = [r for r in rows if r["cut"].startswith("race")]
    table(out / "fixed.csv", stable)
    table(out / "races.csv", races)
    table(
        out / "openings.csv",
        [
            dict(case=c, rule=k, result=r, n=n)
            for (c, k, r), n in sorted(totals.items())
        ],
    )
    for name, arms, fields in (
        (
            "source",
            ("source", "clean"),
            "arm mode kind actor cut writer restarts stamp winner_at_copy terminal_exact",
        ),
        (
            "target",
            ("target",),
            "mode kind actor cut writer prior_writes continuity terminal_exact",
        ),
        (
            "decisions",
            ("decision", "retry", "exit"),
            "arm cut prior decision published returned report delivered receipt follow",
        ),
        (
            "outcomes",
            ("clean", "source", "target"),
            "arm mode stamp continuity terminal_exact final",
        ),
    ):
        table(
            out / (name + ".csv"),
            counts([r for r in stable if r["arm"] in arms], fields),
        )
    print(
        len(stable),
        "controlled rows,",
        len(races),
        "races",
        dict(Counter(r["decision"] for r in races)),
    )
    print(
        "copy commits",
        sum(r["published"] for r in rows),
        "all commits",
        sum(r["commits"] for r in rows),
    )
    print("unrelated single-use follow-ups", sum(r["follow"] for r in rows))


if __name__ == "__main__":
    assess(*map(Path, sys.argv[1:]))
