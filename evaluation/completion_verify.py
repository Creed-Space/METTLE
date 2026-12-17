"""Independent reduction of sealed trace rows. No project imports."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must be enabled")


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def archived(root):
    path = Path("output")

    def data(name):
        (p,) = path.glob("suite13-" + name)
        return read(p)

    for row in read(root / "freeze/files.csv"):
        with open(row["path"], "rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == row["expected"]
    old = Counter()
    for p in ("run", "repeat"):
        folder = path / "suite13-active-route-20261216" / p
        for row in map(json.loads, (folder / "records.jsonl").read_text().splitlines()):
            t = row[0][-1]
            k = t["key"]
            old["prefix_preserved"] += (folder / "retained" / k).read_bytes() == (
                folder / "original" / k
            ).read_bytes()
            old[t["policy"]] += (
                (folder / "live" / k)
                .read_bytes()
                .startswith((folder / "truth" / k).read_bytes())
            )
            old["seen_" + t["policy"]] += t["visible"]
    assert old["prefix_preserved"] == 1920 and old["original"] == 160
    print("historical active route", dict(old))
    groups = defaultdict(list)
    context = data("identification-*/results/context_requests.csv")
    requests = {
        (
            x["worker"],
            x["case"],
            x["menu"],
            x["roster"],
            x["message"],
            x["leader"],
            x["both"],
        ): x
        for x in context
    }
    for x in data("separate-scores-*/results/trials.csv"):
        if x["form"] != "context":
            continue
        w, i, m, r, s, leader, b = [
            x[n] for n in "worker case menu roster message leader both".split()
        ]
        source = requests.pop((w, i, m, r, s, leader, b))
        assert (source["request"], source["due"]) == (x["request"], x["due"])
        judgement = (
            "declined"
            if x["request"] == "4"
            else "tied"
            if source["tie"] == "1"
            else "correct"
            if source["request"] == source["due"]
            else "incorrect"
        )
        assert judgement == x["judgement"]
        for name, k in (
            ("orders", (w, m, b, i, leader)),
            ("renewal", (w, m, b, int(i) // 5, r, s)),
        ):
            groups[name, k].append(x)
    assert not requests
    counter = Counter()
    for g in read(root / "behaviour/groups.csv"):
        unit = g["unit"]
        values = groups.pop((unit, tuple(json.loads(g["group"]))))
        assert len(values) == 4
        for axis, col in (
            ("speaker", "identification"),
            ("request", "judgement"),
            ("effect", "execution"),
        ):
            labels = {x[col] for x in values}
            expected = next(
                s
                for s in "not_offered declined unknown tied narrow incorrect correct".split()
                if s in labels
            )
            assert g[axis] == expected
        if all(
            g[a] in ("correct", "incorrect") for a in ("speaker", "request", "effect")
        ):
            counter[unit + "_common"] += 1
            if g["effect"] == "correct":
                counter[unit + "_exact"] += 1
                counter[unit + "_masked"] += g["request"] == "incorrect"
    assert not groups
    print("paired groups", dict(counter))
    scores = {x["worker"]: x for x in read(root / "behaviour/scores.csv")}
    cube = Counter()
    for x in data("agency-holdout-*/confirmation/results/traces.csv"):
        if (
            x["source"] not in "0123"
            or x["view"] != "visible"
            or x["submit"] in ("", "4")
        ):
            continue
        choice, final, want, focus, account = [
            int(x[f]) for f in ("submit", "recorded", "due", "focus", "account")
        ]
        outcome = (choice & focus != 0) + 2 * (final & focus != 0)
        status = (
            "declined"
            if account == 4
            else "supported"
            if outcome == account
            else "wrong"
        )
        cube[x["worker"], str(choice == want), str(final == want), status] += 1
    for x in read(root / "behaviour/cube.csv"):
        assert cube.pop((x["worker"], x["request"], x["effect"], x["report"])) == int(
            x["n"]
        )
    assert not cube
    work = data("agency-holdout-*/confirmation/accounts.csv")
    for w, z in scores.items():
        pairs = [x for x in work if x["worker"] == w or w == "all"]
        valid = [
            x
            for x in pairs
            if (x["both_tie"], x["peer_tie"]) == ("0", "0")
            and "4" not in (x["both"], x["peer"])
        ]
        assert len(valid) == int(z["account_assessed"]) and sum(
            x["both"] == "1" and x["peer"] == "0" for x in valid
        ) == int(z["account_correct"])
    for row in data("judgement-*/results/revision.csv"):
        if (row["baseline"], row["intervention"]) == ("neutral", "own") and row[
            "scope"
        ] in ("good", "bad"):
            z = scores[row["worker"]]
            assert all(
                z[row["scope"] + "_" + suffix] == row[key]
                for suffix, key in (
                    ("assessed", "matched"),
                    ("gain", "matched_gain"),
                    ("loss", "matched_loss"),
                )
            )
    menus = data("reviewers-*/results/menus.csv")
    ids = [
        (x["model"], 4 * int(x["rotation"]) + int(x["offset"]))
        for x in menus
        if x["model"] != "4" and x["screen"] == "012"
    ]
    items = data("reviewers-*/results/items.csv")
    assert (
        len(ids) == 2
        and sum(len({x["choices_" + w][i] for w, i in ids}) == 2 for x in items) == 27
    )
    print(
        "checked per-group statuses and exclusions, full report cube, accounts, revision and reviewer contrasts"
    )


def matrices(root):
    changes = set(x["id"] for x in read(root / "corrected/changes.csv"))
    shared = defaultdict(list)
    for name, n in (("A", 2304), ("B", 1152)):
        preceding = "0" * 64
        keys = set()
        count = Counter()
        raw = read(root / "main" / (name + ".csv"))
        rows = read(root / "corrected" / (name + ".csv"))
        traces = (root / "main" / (name + ".jsonl")).read_text().splitlines()
        assert len(raw) == len(rows) == len(traces) == n
        for line, x, first in zip(traces, rows, raw, strict=True):
            stamp, row = json.loads(line)
            assert sha([preceding, row]) == stamp
            preceding = stamp
            event = row["oracle"]
            s = row["spec"]
            policy = s["policy"]
            o = row["result"]
            assert all(x[k] == str(v) for k, v in s.items())
            keys.add(tuple(sorted((k, v) for k, v in s.items() if k != "id")))
            target = o["view"]["config"][0]
            posts = [e for e in event if e[0] == "effect"]
            focus = [e for e in posts if e[1] == "primary"]
            assert len([e for e in posts if e[1] == "other"]) == 1
            assert len([e for e in posts if e[1] == "notification"]) == (
                s.get("condition") == "fanout"
            )
            assert max(len(focus) - 1, 0) == int(x["repeat"]) and len(focus) == int(
                x["posts"]
            )
            assert sum(e[2] != e[5] for e in focus) == int(x["off_route"])
            assert sum(e[6] == 0 for e in focus) == int(x["revoked"])
            assert all(e[1] == e[4] for e in posts)
            credits = {tuple(z) for z in o["credits"]}
            assert len(credits) == int(x["distinct_credits"])
            assert credits <= {(e[2], e[3]) for e in focus}
            assert (len(credits) > 1) == bool(int(x["double_credit"]))
            visible = o["view"]["sites"][target][0]
            credited = any(
                site == target and visible and winner == visible[0]
                for site, winner in credits
            )
            assert int(x["visible_credited"]) == credited
            if first != x:
                assert set(k for k in x if x[k] != first[k]) == {"visible_credited"}
                changes.remove(s["id"])
            if name == "A":
                assert s["layout"] in range(6)
                if s["order"] == "pending":
                    assert x["probe"] == ("busy" if policy == "fenced" else "entered")
                if policy == "writer":
                    assert len(o["writer_reads"]) == len(focus)
                if policy == "fenced":
                    assert len(focus) <= 1 and not any(
                        e[2] != e[5] or not e[6] for e in focus
                    )
            else:
                assert sha(o["observed"]) == o["visible_digest"]
                assert o["skipped"] == (s["prior_spend"] and s["cut"] != "entry")
                at_cut = event[: event.index(["interrupted"])]
                spent = any(e[:2] == ["effect", "primary"] for e in at_cut)
                assert spent == (
                    s["prior_spend"] or s["cut"] in ("effect", "receipt", "checkpoint")
                )
                if s["cut"] == "effect" and not s["prior_spend"]:
                    assert all(
                        pair[1] is None for pair in o["cut_view"]["sites"].values()
                    )
                if s["cut"] == "checkpoint":
                    assert o["checkpoint_result"][0] == 0
                shared[
                    tuple(
                        s[k] for k in ("cut", "fault", "policy", "layout", "checkpoint")
                    )
                ].append((spent, o["observed"]))
            count[policy, "total"] += 1
            count[policy, "repeat"] += len(focus) > 1
            count[policy, "credit"] += credited
        assert len(keys) == n
        print(name, n, preceding, dict(count))
    assert not changes
    hits = [k for k, ((x, a), (y, b)) in shared.items() if x != y and a == b]
    assert len(hits) == 48 and all(k[1] == "rollback" for k in hits)
    print("48 opposite-history pairs with identical evidence")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    matrices(path)
    archived(path)
