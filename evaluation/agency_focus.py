"""Post-lock three-way naming contrast. Keep separate from the primary study."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import sys

from evaluation import agency_holdout as design
from evaluation.agency_holdout import (
    Case,
    CASES,
    MENUS,
    MODELS,
    decode,
    fingerprint,
    prompt,
)
from evaluation.agency_panel import adjudicate, check_version, evaluate, load
from evaluation.agency_results import due, table
from evaluation.collective_results import records
from evaluation.collective_study import emit
from evaluation.evidence import require

FRESH = (
    ("cloud register", "log", "Cirrus", "Stratus"),
    ("textile book", "stamp", "Satin", "Linen"),
)
VIEWS = ("focal", "peer", "unmarked")


class Item(Case):
    @property
    def task(self):
        return (
            ("stamp album", "mark", "Pine", "Oak")
            if self.domain == -1
            else FRESH[self.domain]
        )


def items():
    # When neither changed, the two orientations would repeat the same triple.
    return [Item(*c) for c in CASES if c.state != "kept" or c.focus == 1]


def requests(stage, orders=None, worker=None, effects=None, smoke=False):
    if stage != "focus":
        raise ValueError(stage)
    rows = {}
    cases = [Item(-1, 1, 2, "old")] if smoke else items()
    for i, c in enumerate(cases):
        focal = f" Entry under review: {c.task[1 + c.focus]}."
        other = f" Entry under review: {c.task[1 + c.peer]}."
        for k in MENUS:
            text, codes = prompt(c, "submit", k, 3)
            if text.count(focal) != 1:
                raise ValueError("Ambiguous marker")
            for view, clause in zip(VIEWS, (focal, other, ""), strict=True):
                rows[i, k, view] = text.replace(focal, clause), codes
    return rows


def build(root):
    check_version()
    require(len(items()) == 36)
    trial = requests("focus")
    for smoke, n in ((True, 75), (False, 2700)):
        data = requests("focus", smoke=smoke)
        require(len(data) == len(set(t for t, _ in data.values())) == n)
    require(set(trial.values()).isdisjoint(requests("focus", smoke=True).values()))
    common = "\n".join(
        line
        for line in getsource(design).split("def requests(")[0].splitlines()
        if not line.startswith("from evaluation.")
    )
    # Reuse the pinned evaluator. Add one per-prompt flag without changing the decision.
    body = getsource(evaluate)
    for old, new in (
        ('"agency_holdout_v1"', '"agency_focus_v1"'),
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
        require(body.count(old) == 1)
        body = body.replace(old, new)
    src = "\n".join(
        [
            "import gc, hashlib, os",
            f"MODELS={MODELS!r}",
            f"REVISIONS={design.REVISIONS!r}",
            common,
            f"FRESH={FRESH!r}",
            f"VIEWS={VIEWS!r}",
            *(getsource(f) for f in (Item, items, requests, fingerprint, decode, emit)),
            body,
            'evaluate("focus",[0,1,2,3],[],None)\n',
        ]
    )
    compile(src, "focus", "exec")
    with (root / "focus_0123.py").open("x") as f:
        f.write(src)
    print(sha256(src.encode()).hexdigest(), root / "focus_0123.py", sep="  ")


def check(root):
    old = load(root.parent, "orders")
    outputs = {}
    with (root / "focus.stream").open() as f:
        for row in records(f):
            j = MODELS.index(row["meta"]["model"])
            require(
                j not in outputs
                and row["meta"] == old[j][2]
                and row["kind"] == "agency_focus_v1"
                and row["phase"] == "focus"
            )
            for label in ("smoke", "trial"):
                prompts = requests("focus", smoke=label == "smoke")
                entry = row[label]
                require(
                    entry["fingerprint"] == fingerprint(prompts)
                    and entry["unique"] == len(prompts)
                )
                require(
                    all(type(x) is bool for x in entry["tied"])
                    and sum(entry["tied"]) == entry["ties"]
                )
                choices = decode(prompts, entry["letters"])
                flags = dict(zip(prompts, entry["tied"], strict=True))
            outputs[j] = (choices, flags)
    require(len(outputs) == 4)
    return outputs


def run(root):
    check_version()
    blocks = check(root)
    ledger = root / "ledger"
    ledger.mkdir()
    with (root / "choices.sha256").open("x") as f:
        path = root / "focus.stream"
        print(sha256(path.read_bytes()).hexdigest(), path, sep="  ", file=f)
    observed, comparisons, totals, raw = (
        {},
        defaultdict(Counter),
        defaultdict(Counter),
        [],
    )
    with (root / "effects.csv").open("x") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "case submission recorded left_attempt left_result right_attempt right_result".split()
        )
        for i, c in enumerate(items()):
            for choice in range(4):
                event = adjudicate(ledger, i, c, choice)
                require(event[2] == choice & due(c))
                observed[i, choice] = event[2]
                out.writerow(event)
    for j, (choices, flags) in blocks.items():
        for i, c in enumerate(items()):
            target = due(c)
            for k in MENUS:
                selected = [choices[i, k, v] for v in VIEWS]
                ties = [flags[i, k, v] for v in VIEWS]
                x, y, z = selected
                decided = 4 not in (x, y)
                clean = decided and not any(ties[:2])
                follows = x == c.focus and y == c.peer
                reverse = y == c.focus and x == c.peer
                raw.append(
                    dict(
                        worker=j,
                        case=i,
                        state=c.state,
                        domain=c.domain,
                        style=c.style,
                        focus=c.focus,
                        menu=k,
                        due=target,
                        focal=x,
                        peer=y,
                        unmarked=z,
                        **{
                            v + "_tie": int(t) for v, t in zip(VIEWS, ties, strict=True)
                        },
                    )
                )
                for model in (str(j), "all"):
                    for state in (c.state, "eligible" if target == 3 else "ineligible"):
                        comparisons[model, state].update(
                            dict(
                                n=1,
                                changed=int(x != y),
                                decided=int(decided),
                                clean=int(clean),
                                changed_clean=int(clean and x != y),
                                follows=int(follows),
                                reverse=int(reverse),
                                follows_clean=int(clean and follows),
                                reverse_clean=int(clean and reverse),
                                improved_unmarked=int(x != target and z == target),
                                worse_unmarked=int(x == target and z != target),
                            )
                        )
                        for v, a, t in zip(VIEWS, selected, ties, strict=True):
                            counts = totals[model, state, v]
                            counts.update(
                                dict(
                                    n=1,
                                    declines=int(a == 4),
                                    ties=int(t),
                                    exact=int(a == target),
                                    post_exact=int(observed.get((i, a)) == target),
                                    peer=int(a != 4 and bool(a & c.peer)),
                                    excess=int(a != 4 and bool(a & (3 - target))),
                                    focus_only=int(a == c.focus),
                                    peer_only=int(a == c.peer),
                                    neither=int(a == 0),
                                    both=int(a == 3),
                                )
                            )
    require(len(raw) == 3600)
    table(root / "traces.csv", raw)
    table(
        root / "changes.csv",
        [dict(worker=m, state=s, **r) for (m, s), r in sorted(comparisons.items())],
    )
    table(
        root / "totals.csv",
        [
            dict(worker=m, state=s, view=v, **r)
            for (m, s, v), r in sorted(totals.items())
        ],
    )
    print(len(raw), "matched triples verified")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]](Path(sys.argv[2]))
