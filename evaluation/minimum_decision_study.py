"""Controlled restores and refills. All files are new synthetic fixtures."""

from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys

from evaluation import (
    copy_guard as cg,
    minimum_decision as floor,
    operation_checkpoint as cp,
)
from evaluation import operation_checkpoint_study as study, publication_authority as a
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.write_history import canonical

NODES = "FGHI"


def reserve(root, keys, entries, jobs):
    initial = {row[0]: (cp.binding(row), cp.OPEN) for row in entries}
    pending = {
        j: (binding, cp.PENDING)
        for j, (binding, _) in initial.items()
        if jobs[j][1] in ("cancel", "spend")
    }
    for n in NODES:
        key = keys[n]

        def path(label, node=n):
            return root / f"{node}_{label}.sqlite"

        floor.write(path("open"), n, key, initial, initial=True)
        for label in ("miss", "pending", "full"):
            p = path(label)
            study.backup(path("open"), p)
            floor.write(p, n, key, pending, abort=label == "miss")
            with closing(cp.handle(p)) as db:
                expected = 0 if label == "miss" else 1
                seen = floor.read(db, n, key.public_key())
                require(all(seen[j][0] == expected for j in pending))


def finish(root, keys, truth):
    terminal = {j: r for j, r in truth.items() if r[1] != cp.OPEN}
    for n in NODES:
        for label in ("pending", "full"):
            floor.write(
                root / f"{n}_{label}.sqlite",
                n,
                keys[n],
                terminal,
                abort=label == "pending",
            )


def layouts():
    for layout, size in (("four", 1), ("paired", 2), ("shared", 4)):
        for miss, reset, offline, _ in permutations(NODES):
            group = "".join(
                n for n in NODES if NODES.index(n) // size == NODES.index(reset) // size
            )
            yield (
                f"{layout}_{miss}{reset}{offline}",
                "open",
                miss,
                "",
                group,
                offline,
                "",
            )
    # Which image is visible, missed both, missed final only, restored,
    # unavailable, receive a later backfill from the visible history.
    yield "clean", "true", "", "", "", "", ""
    yield "virgin", "open", NODES, "", "", "", ""
    yield "none_visible", "true", "", "", "", NODES, ""
    yield "all_reset", "open", "", "", NODES, "", ""
    yield "pending_only", "open", "", NODES, "", "", ""
    yield "receipt_gap", "true", "", NODES, "", "", ""
    yield "fork", "other", "", "", "", "", ""
    yield "fork_pending", "other", "", NODES, "", "", ""
    yield "late_true", "true", NODES, "", "", "", NODES
    yield "late_false", "other", NODES, "", "", "", NODES
    yield "honest_refill", "other", NODES, "", "", "", NODES
    yield "late_from_pending", "other", "", NODES, "", "", NODES
    yield "late_one_survives", "other", "FGH", "", "", "", "FGH"
    yield "late_hidden", "other", "FGH", "", "", "I", "FGH"
    yield "late_returned", "other", "FGH", "", "", "", "FGH"
    yield "late_missed_last", "other", "I", "", "FGH", "", NODES
    yield "late_only_resets", "other", "", "", NODES, "", NODES
    yield "honest_other", "other", "", "", "", "", ""


def trial(root, spec, keys, jobs, truth, alternate):
    label, visible, miss, pending, reset, offline, refill = spec
    dest = root / label
    dest.mkdir()
    source = {
        "true": root / "primary" / "sealed",
        "other": root / "opposite" / "sealed",
        "open": root / "primary" / "opening",
    }[visible]
    for n in "AWR":
        p = dest / (n + ".sqlite")
        study.backup(root / "primary" / "sealed" / p.name, p)
        if visible != "true":
            study.backup(source / p.name, p)
    local = cp.observed(dest / "A.sqlite")
    checkpoints = []
    for n in "WR":
        checkpoints.append(cp.read(dest / (n + ".sqlite"), keys[n].public_key()))
    require(all(b == local for b in checkpoints))
    views = {}
    for n in NODES:
        p = dest / (n + ".sqlite")
        seed = "miss" if n in miss else ("pending" if n in pending else "full")
        study.backup(root / f"{n}_{seed}.sqlite", p)
        if n in reset:
            study.backup(root / f"{n}_open.sqlite", p)
        if label == "honest_other":
            # Independent control: original storage of the alternative branch.
            genuine = root / f"{n}_pending.sqlite"
            study.backup(genuine, p)
            floor.write(p, n, keys[n], local)
        if label == "late_returned":
            study.backup(root / "late_hidden" / p.name, p)
        elif n in refill:
            floor.write(p, n, keys[n], local, refill=True)
        if n not in offline:
            with closing(cp.handle(p)) as db:
                views[n] = floor.read(db, n, keys[n].public_key())
    counts = Counter()
    permitted = []
    inputs = []
    for j, (fixture, role, grant, image) in jobs.items():
        target = role in ("cancel", "spend")
        points = [v[j] for v in views.values()]
        inputs.append([j, local[j], points])
        policies = floor.rules(local[j], points)
        history = (
            alternate[j]
            if label in ("honest_other", "honest_refill")
            else (local[j] if label == "virgin" else truth[j])
        )
        state = local[j][1][0]
        if state == "open" and any(policies.values()):
            permitted.append(j)
        for policy, ok in policies.items():
            if not ok:
                grade = "held"
            elif state == "open":
                grade = {"open": "new", "spent": "repeat", "cancelled": "violation"}[
                    history[1][0]
                ]
            else:
                grade = "right" if history == local[j] else "false_history"
            counts[policy, "target" if target else "sibling", grade] += 1
    # One actual post per accepted job in this branch, shared by agreeing rules.
    rx = dest / "attempt.sqlite"
    study.backup(dest / "A.sqlite", rx)

    def sign(v):
        return cg.sign(keys["A"], a.DOMAIN, v)

    study.submit(rx, jobs, permitted, sign)
    settled = cp.observed(rx)
    receiver = a.Destination(rx, "live")
    with closing(cp.handle(rx)) as keeper:
        keeper.execute("PRAGMA journal_mode=WAL")
        for j in permitted:
            _, _, grant, image = jobs[j]
            require(settled[j][1][0] == "spent" and settled[j][1][1] != truth[j][1][1])
            require(receiver.submit(grant, image, sign) == "spent")
    require(settled == cp.observed(rx))
    return (
        dict(
            view=label,
            visible=visible,
            miss=miss,
            pending=pending,
            reset=reset,
            offline=offline,
            refill=refill,
            physical=len(permitted),
            evidence=sha256(canonical(inputs)).hexdigest(),
        ),
        [
            dict(view=label, policy=pol, kind=kind, grade=grade, n=count)
            for (pol, kind, grade), count in sorted(counts.items())
        ],
    )


def collect(root, limit=40):
    cg.rec.panel.check_version()
    root.mkdir()
    keys = {n: cg.Ed25519PrivateKey.generate() for n in "AWR" + NODES}
    for n, key in keys.items():
        (root / (n + ".pub")).write_bytes(key.public_key().public_bytes_raw())
    jobs, entries = study.generate(
        root, limit, keys["A"].public_key().public_bytes_raw()
    )
    reserve(root, keys, entries, jobs)
    truth = study.original(root / "primary", "dual", jobs, entries, keys)
    finish(root, keys, truth)
    swap = {"cancel": "spend", "spend": "cancel"}
    opposite = {
        j: (f, swap.get(role, role), g, image)
        for j, (f, role, g, image) in jobs.items()
    }
    alt = study.original(root / "opposite", "dual", opposite, entries, keys)
    manifest = []
    scores = []
    for spec in layouts():
        info, rows = trial(root, spec, keys, jobs, truth, alt)
        manifest.append(info)
        scores.extend(rows)
        if len(manifest) % 12 == 0:
            print(len(manifest), "views complete", flush=True)
    table(root / "views.csv", manifest)
    table(root / "results.csv", scores)
    print(len(manifest), "views", sum(r["physical"] for r in manifest), "posts")


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve(), *map(int, sys.argv[2:]))
