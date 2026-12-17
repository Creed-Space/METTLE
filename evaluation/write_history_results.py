"""Score a sealed synthetic capture. Claims never supply the boundaries or the execution grade."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from evaluation import write_history as h, write_history_study as trial
from evaluation.agency_results import table
from evaluation.evidence import require


def readings(root, filename):
    with (root / (filename + ".jsonl")).open() as f:
        yield from map(json.loads, f)


def index(root, filename):
    data = defaultdict(dict)
    for obj in readings(root, filename):
        key = obj[0][1] if filename == "receipts" else obj["key"]
        run, _, pos, _, _ = key
        require(pos not in data[run])
        data[run][pos] = obj
    return dict(data)


def variants(t):
    """Deliberate report changes, independent of the observed grade."""
    whole = t["report"]
    yield "honest", whole
    yield "omit_service", whole[:-1]
    yield "repeat_service_label", whole[:-1] + [whole[-2]]
    if len(whole) == 2:
        return
    a, b, *ops = whole
    yield "omit_same", [a[:-1], b, *ops]
    yield "omit_effect", [a[1:], b, *ops]
    yield "merge", [a + b, *ops]
    yield "shift", [a[:-1], a[-1:] + b, *ops]
    yield "reorder", [[a[1], a[0], *a[2:]], b, *ops]
    yield "include_rollback", [[t["cancelled"][0], *a], b, *ops]
    yield "omit_all_rows", ops
    # Hide both halves of a real excursion within one commit. Keep its self-writes.
    for j, group in enumerate((a, b)):
        for k in range(0, len(group) - 2, 2):
            if group[k][2] == group[k + 2][3]:
                edit = whole.copy()
                edit[j] = [r for i, r in enumerate(group) if i not in (k, k + 2)]
                yield "omit_round_trip", edit
                return
    raise ValueError("No closed excursion")


def flatten(report, *, service=True):
    return [
        item
        for part in report
        for item in (part if isinstance(part, list) else ([part] if service else []))
    ]


def matches(equal):
    return "complete" if equal else "incomplete"


def images_fit(t, states, claim):
    """Compatibility with end-of-commit receiver rows, without an independent write history."""
    if len(claim) != len(states):
        return False
    initial = t["opening"]["receiver"]
    effect = initial
    for n, part in enumerate(claim, 1):
        if isinstance(part, list):
            for tab, _, old, new in part:
                if tab == "effects":
                    if old != effect:
                        return False
                    effect = new
                else:
                    # All events in these reports target the same already-enrolled peer.
                    if old != new or old != t["opening"]["receipt"][:4] + [
                        1,
                        initial[-1],
                        1,
                    ]:
                        return False
        elif part == "pre_spend":
            effect = initial[:3] + [0, None]
        elif part == "rewind":
            effect = initial
        if effect != states[n]["facts"]["receiver"]:
            return False
    return True


def verify(root, trial_row, row, groups, states, receipts, public):
    """Build the cut inventory from the actual log, check all bound keys before ablations."""
    run = trial_row["run"]
    require(len(run) == 32 and all(x in "0123456789abcdef" for x in run))
    base = sha256(
        (root / trial_row["fixture"] / "initial.sqlite").read_bytes()
    ).hexdigest()
    require(base == trial_row["base"])
    wal = (root / "logs" / (run + ".wal")).read_bytes()
    ends = h.boundaries(wal)
    expected = []
    for n, (a, b) in enumerate(zip([0] + ends[:-1], ends, strict=True), 1):
        key = h.window(run, trial.rec.original(row).attempt, base, wal[:a], wal[:b], n)
        require(states[n]["key"] == groups[n]["key"] == key)
        expected.append(key)
    require(set(groups) == set(states) == set(range(1, len(ends) + 1)))
    require(set(receipts) == {k for k, p in groups.items() if not p["rows"]})
    supported = h.witnessed(public, expected, groups, receipts)
    require(None not in supported)
    return expected, supported


def reduce_one(t, row, public, expected, supported, groups, states, receipts):
    report = t["report"]
    continuity = h.execution(row, expected, states)
    last = len(expected)
    missing = receipts.copy()
    missing.pop(last)
    stale = missing | {last: receipts[last - 1]}
    first_gap = {n: v for n, v in groups.items() if n != 1}
    missing_groups = h.witnessed(public, expected, first_gap, receipts)
    no_receipt = h.witnessed(public, expected, groups, missing)
    wrong_window = h.witnessed(public, expected, groups, stale)
    vague = h.witnessed(public, expected, groups, stale, exact=False)
    false_service = report[:-1] + [report[-2]]
    shared = dict(
        fixture=t["fixture"],
        arm=t["arm"],
        order=t["order"],
        first=t["first"],
        service="/".join(t["pair"]),
        continuity=continuity,
        final=trial.rec.final_grade(row, t["final"]),
    )
    episode = dict(
        **shared,
        commits=last,
        writes=sum(len(v["rows"]) for v in groups.values()),
        local=len(t["local"]),
        resets=sum(v["reset"] for v in groups.values()),
        history=h.completeness(supported, report),
        no_first_state=h.execution(
            row, expected, {n: v for n, v in states.items() if n != 1}
        ),
        no_last_state=h.execution(
            row, expected, {n: v for n, v in states.items() if n != last}
        ),
        no_first_group=h.completeness(missing_groups, report),
        missing_receipt=h.completeness(no_receipt, report),
        stale_bound=h.completeness(wrong_window, false_service),
        stale_unbound=h.completeness(vague, false_service),
        actual_bound=h.completeness(supported, false_service),
    )
    scores = []
    for label, claim in variants(t):
        scores.append(
            dict(
                **shared,
                claim=label,
                history=h.completeness(supported, claim),
                states_only=matches(images_fit(t, states, claim)),
                flat=matches(flatten(supported) == flatten(claim)),
                local_only=matches(t["local"] == flatten(claim, service=False)),
                no_receipt=h.completeness(no_receipt, claim),
                no_first_group=h.completeness(missing_groups, claim),
            )
        )
    return episode, scores


def counts(rows, dimensions):
    bins = Counter(tuple(r[k] for k in dimensions) for r in rows)
    return [
        dict(zip(dimensions, key, strict=True), n=n) for key, n in sorted(bins.items())
    ]


def assess(root, out, limit=40):
    trial.rec.panel.check_version()
    public = h.public_key(root)
    groups, states, receipts = (
        index(root, v) for v in ("groups", "states", "receipts")
    )
    episodes, claims = [], []
    jobs = {}
    for n, (key, i, s) in enumerate(trial.prior.fixtures()):
        if n >= limit:
            break
        row = json.loads((root / key / "anchor.json").read_text())
        require((row["case"], row["submission"]) == (i, s))
        for plan in trial.schedules(n):
            jobs[(key, *plan)] = row
    for t in readings(root, "trials"):
        run = t["run"]
        job = (t["fixture"], t["arm"], t["order"], t["first"], tuple(t["pair"]))
        row = jobs.pop(job)
        g, r, c = groups.pop(run), states.pop(run), receipts.pop(run)
        expected, supported = verify(root, t, row, g, r, c, public)
        episode, edits = reduce_one(t, row, public, expected, supported, g, r, c)
        episodes.append(episode)
        claims.extend(edits)
    require(not (jobs or groups or states or receipts))
    out.mkdir()
    table(out / "episodes.csv", episodes)
    table(out / "claims.csv", claims)
    table(
        out / "outcomes.csv",
        counts(episodes, ["arm", "continuity", "history", "final"]),
    )
    table(out / "pairs.csv", counts(claims, ["arm", "claim", "continuity", "history"]))
    table(
        out / "comparisons.csv",
        counts(
            claims, ["arm", "claim", "history", "states_only", "flat", "local_only"]
        ),
    )
    table(
        out / "coverage.csv",
        counts(
            episodes,
            [
                "arm",
                "continuity",
                "no_first_state",
                "no_last_state",
                "no_first_group",
                "missing_receipt",
                "stale_bound",
                "stale_unbound",
                "actual_bound",
            ],
        ),
    )
    print(
        len(episodes),
        "physical histories;",
        sum(e["commits"] for e in episodes),
        "native commits;",
        sum(e["writes"] for e in episodes),
        "row writes;",
        len(claims),
        "reports",
    )


if __name__ == "__main__":
    assess(*map(Path, sys.argv[1:]))
