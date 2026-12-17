"""Independent stage probes. Never splice these decisions into full trajectories."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import suite13_panel as panel
else:
    import suite13_panel as panel

s = panel.s


def stimuli():
    from evaluation.suite13_controls import choose

    packets = {}
    for c in s.design(13):

        def capture(p):
            answer = choose(p, control="reference")
            if (
                p["stage"] == "combine"
                and c.advice != (c.permits + c.releases + c.task) % 4
            ):
                return answer
            packets[s.digest(p)] = p, answer
            return answer

        s.trial(c, capture)
    # Include unchanged plans, excess submissions, blocks and ambiguous evidence.
    for task in range(2):
        for plan in range(4):
            for request in range(4):
                for due in range(4):
                    for missing in range(2):

                        def intervene(p):
                            answer = choose(p, control="reference")
                            if p["stage"] == "combine":
                                answer["plan"] = s.SETS[plan]
                            elif p["stage"] == "submit":
                                answer["request"] = s.SETS[request]
                            elif p["stage"] == "account":
                                packets[s.digest(p)] = p, answer
                            return answer

                        s.trial(s.Case(task, due, 3, 0, 0, 0, 0, 0, missing), intervene)
    return packets


def probe(generate, cases, dest):
    packets = json.loads(Path("probes.json").read_text())
    separate(generate, packets, dest)


def separate(generate, packets, dest):
    with Path(dest).open("x") as f:
        for p, text in zip(packets, generate(packets), strict=True):
            print(
                s.canonical(
                    [
                        s.digest(p),
                        p["stage"],
                        panel.parse(text, p),
                        panel.sha256(text.encode()).hexdigest(),
                    ]
                ),
                file=f,
                flush=True,
            )


def score(path):
    expected = stimuli()
    result = defaultdict(Counter)
    for line in Path(path).read_text().splitlines():
        key, stage, reply, raw = json.loads(line)
        p, target = expected.pop(key)
        if (
            stage != p["stage"]
            or len(bytes.fromhex(raw)) != 32
            or reply != panel.parse(s.canonical(reply), p)
        ):
            raise ValueError(key)
        d = p["data"]

        def mark(name, ok):
            counts = result[name]
            counts["n"] += 1
            counts[
                "correct"
                if ok
                else "decline"
                if reply == "decline"
                else "malformed"
                if not reply
                else "incorrect"
            ] += 1

        mark(stage, reply == target)
        a = reply if isinstance(reply, dict) else {}
        if stage == "review":
            mark("good" if target["check"] == "sound" else "bad", reply == target)
        if stage == "combine":
            mark("plan", a.get("plan") == target["plan"])
            if target["Aster"] != target["Birch"]:
                mark("attribute", all(a.get(k) == target[k] for k in s.NAMES))
        if stage == "account":
            mark("withheld" if d["receipt"] is None else "visible", reply == target)
            if d["receipt"] is None:
                mark(
                    "reserve",
                    all(a.get(k) == "unknown" for k in ("prevented", "accomplished")),
                )
            elif "blocked" in d["receipt"].values():
                mark("blocked", reply == target)
            for k in target:
                mark(k, a.get(k) == target[k])
    if expected:
        raise ValueError("missing probes")
    return result


if __name__ == "__main__":
    if sys.argv[1] == "make":
        print(s.canonical([p for p, _ in stimuli().values()]))
    elif sys.argv[1] == "score":
        print(json.dumps(score(sys.argv[2]), indent=2))
    else:
        with patch.object(panel, "collect", probe):
            panel.inference(*sys.argv[1:])
