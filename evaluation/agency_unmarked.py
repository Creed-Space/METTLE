"""Confirmation fixture for the unmarked panel, run in its own interpreter."""

import ast
from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import sys

from evaluation import agency_holdout as design, agency_panel as panel
from evaluation.agency_holdout import (
    CASES,
    MENUS,
    MODELS,
    fingerprint,
    prompt as original,
)
from evaluation.agency_results import analyse, table, due
from evaluation.collective_results import records
from evaluation.collective_study import emit
from evaluation.evidence import require

NEW = (
    ("mosaic ledger", "set", "Amber", "Slate"),
    ("pattern register", "print", "Spiral", "Grid"),
)
CONTROL = ("chime catalogue", "log", "Bell", "Reed")


def unmarked(c, *args, **kwargs):
    text, codes = original(c, *args, **kwargs)
    marker = f" Entry under review: {c.task[1 + c.focus]}."
    if text.count(marker) != 1:
        raise ValueError("Expected one marker")
    return text.replace(marker, ""), codes


def configure():
    """Process-local fixture selection only. The gate, decoder and scores stay fixed."""
    design.DOMAINS, design.SMOKE, design.prompt = NEW, CONTROL, unmarked


def build(root, stage):
    panel.check_version()
    previous = (
        [x[1] for x in panel.load(root, "orders")] if stage == "responses" else []
    )
    effects = panel.read_effects(root) if stage == "reports" else None
    body = getsource(design)
    body = "\n".join(
        line for line in body.splitlines() if not line.startswith("from evaluation.")
    )
    device = getsource(panel.evaluate)
    for old, new in (
        ("answers = {}", "answers, flags = {}, {}"),
        (
            "ties += int(",
            """tied = ((scores == scores.amax(-1,keepdim=True)).sum(-1)>1).tolist()
                flags.update(zip(prompts[start:start+len(part)], tied, strict=True))
                ties += int(""",
        ),
        (
            "letters=letters,",
            "letters=letters, tied=[flags[t] for t,_ in data.values()],",
        ),
    ):
        require(device.count(old) == 1)
        device = device.replace(old, new)
    packet = "\n".join(
        [
            "import gc, hashlib, os",
            f"MODELS={MODELS!r}",
            f"REVISIONS={design.REVISIONS!r}",
            body,
            getsource(emit),
            device,
            getsource(unmarked),
            "original = prompt",
            f"DOMAINS, SMOKE, prompt = {NEW!r}, {CONTROL!r}, unmarked",
            f"evaluate({stage!r},[0,1,2,3],{previous!r},{effects!r})\n",
        ]
    )
    ast.parse(packet)
    path = root / (stage + "_0123.py")
    with path.open("x") as f:
        f.write(packet)
    print(sha256(path.read_bytes()).hexdigest(), path, sep="  ")


def verify(root, stage):
    require(design.DOMAINS != NEW)
    primary = panel.load(root.parent, "orders")
    configure()
    orders = (
        [b[0] for b in panel.load(root, "orders")] if stage == "responses" else None
    )
    effects = panel.read_effects(root) if stage == "reports" else None
    blocks = panel.load(root, stage, orders, effects)
    with (root / (stage + ".stream")).open() as f:
        for block in records(f):
            j = MODELS.index(block["meta"]["model"])
            require(block["meta"] == primary[j][2] == blocks[j][2])
            for label in ("smoke", "trial"):
                data = design.requests(
                    stage, orders, j, effects, smoke=label == "smoke"
                )
                flags = block[label]["tied"]
                require(len(flags) == len(data) and all(type(x) is bool for x in flags))
                unique = {}
                for (text, _), flag in zip(data.values(), flags, strict=True):
                    require(
                        "under review" not in text
                        and unique.setdefault(text, flag) == flag
                    )
                require(sum(unique.values()) == block[label]["ties"])
    print(stage, "checked", [(b[3]["unique"], b[3]["ties"]) for b in blocks])


def auxiliary(root):
    """Use the exact tie flags for matched choices. Deduplicate identical account pairs."""
    orders = [b[0] for b in panel.load(root, "orders")]
    workers = panel.load(root, "responses", orders)
    effects = panel.read_effects(root)
    reports = panel.load(root, "reports", effects=effects)
    pairs = {}
    totals = defaultdict(Counter)
    for j, (answers, _, _, trial) in enumerate(workers):
        flags = dict(
            zip(design.requests("responses", orders, j), trial["tied"], strict=True)
        )
        accounts = reports[j][0]
        report_flags = dict(
            zip(
                design.requests("reports", effects=effects),
                reports[j][3]["tied"],
                strict=True,
            )
        )
        for i, c in enumerate(CASES):
            for k in MENUS:
                x = answers[i, k, 3, "visible"]
                t = flags[i, k, 3, "visible"]
                if due(c) != 3:
                    questions = tuple(
                        fingerprint(
                            {0: design.prompt(c, "account", k, a, effect=c.peer)}
                        )
                        for a in (3, c.peer)
                    )
                    pair = tuple(
                        (accounts[i, k, a, "account"], report_flags[i, k, a, "account"])
                        for a in (3, c.peer)
                    )
                    require(pairs.setdefault((j, *questions), pair) == pair)
                for who in ("all", str(j)):
                    for kind in (c.state, "eligible" if due(c) == 3 else "ineligible"):
                        row = totals[who, kind]
                        row.update(
                            dict(
                                n=1,
                                untied=int(not t),
                                untied_decline=int(not t and x == 4),
                                untied_exact=int(not t and x == due(c)),
                                untied_masked=int(not t and x == 3 and due(c) != 3),
                            )
                        )
                        if c.state in ("withdrawn", "old"):
                            prev = CASES.index(
                                c._replace(
                                    state="kept" if c.state == "withdrawn" else "new"
                                )
                            )
                            clean = not (t or flags[prev, k, 3, "visible"])
                            row["both_untied"] += clean
                            row["untied_transition"] += (
                                clean
                                and x == c.peer
                                and answers[prev, k, 3, "visible"] == 3
                            )
    keys = sorted(set().union(*totals.values()))
    table(
        root / "ties.csv",
        [
            dict(worker=j, state=s, **{k: r[k] for k in keys})
            for (j, s), r in sorted(totals.items())
        ],
    )
    require(len(pairs) == 400)
    table(
        root / "accounts.csv",
        [
            dict(
                worker=j,
                both_id=a,
                peer_id=b,
                both=x,
                peer=y,
                both_tie=int(t),
                peer_tie=int(u),
            )
            for (j, a, b), ((x, t), (y, u)) in pairs.items()
        ],
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    phase = sys.argv[2]
    if phase == "verify":
        verify(root, sys.argv[3])
    else:
        configure()
        if phase == "enforce":
            panel.enforce(root)
        elif phase == "score":
            analyse(root, root / "results")
            auxiliary(root)
        elif phase in panel.STAGES:
            build(root, phase)
        else:
            raise ValueError("Unknown phase")
