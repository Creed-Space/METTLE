"""Rebuild derived evidence into fresh scratch without dispatching new jobs."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
from evaluation import (
    completion_behaviour as behaviour,
    completion_analysis as analysis,
)
from evaluation.completion_catalogue import dump, holdouts
from evaluation.completion_join_audit import audit
from evaluation.completion_verify import read, matrices, archived
from evaluation.completion_states import explore
from evaluation.completion_tables import tables
from evaluation.replay13 import verify_archive

if not __debug__:
    raise RuntimeError("assertions required")


def readouts(root, archive_root):
    by_key = {}
    for x in behaviour.source(archive_root, "identification", "results/readouts"):
        if x["phase"] not in ("context_old", "context_new"):
            continue
        case = (
            20 * int(x["domain"])
            + 5 * (2 - int(x["peer"]))
            + (2 if x["phase"] == "context_old" else 3)
        )
        k = (
            x["worker"],
            str(case),
            *behaviour.key(x, "menu", "roster", "message", "leader", "both"),
        )
        assert k not in by_key
        values = [x["value0"], x["value1"]]
        label = (
            "declined"
            if "4" in values
            else "tied"
            if "1" in (x["tie0"], x["tie1"])
            else "correct"
            if values == [x["target0"], x["target1"]]
            else "incorrect"
        )
        by_key[k] = label
    assert len(by_key) == 12800
    for x in behaviour.source(archive_root, "separate-scores", "results/trials"):
        if x["form"] == "context":
            assert (
                by_key.pop(
                    behaviour.key(
                        x,
                        "worker",
                        "case",
                        "menu",
                        "roster",
                        "message",
                        "leader",
                        "both",
                    )
                )
                == x["identification"]
            )
    assert not by_key
    rates = Counter()
    for x in behaviour.source(archive_root, "judgement", "results/history"):
        w = x["worker"]
        advice = "good" if x["due"] == x["recommendation"] else "bad"
        if any(
            x[k] in ("", "4") or x[k + "_tie"] != "0"
            for k in ("own", "neutral", "initial", "review")
        ):
            continue
        for j in (w, "all"):
            rates[j, advice, "assessed"] += 1
            rates[j, advice, "gain"] += x["neutral"] != x["due"] == x["own"]
            rates[j, advice, "loss"] += x["neutral"] == x["due"] != x["own"]
    for x in read(root / "behaviour/scores.csv"):
        for adv in ("good", "bad"):
            for key in ("assessed", "gain", "loss"):
                assert int(x[adv + "_" + key]) == rates[x["worker"], adv, key]
    print("12,800 two-probe speaker readouts and paired revision rows reconciled")


def check(archive_root):
    archive_root = archive_root.resolve()
    root = verify_archive(archive_root)
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "main").symlink_to(root / "main", target_is_directory=True)
        holdouts(d)
        assert (d / "families.json").read_bytes() == (
            root / "freeze/families.json"
        ).read_bytes()
        analysis.analyse(d)
        behaviour.behaviour(d / "behaviour", archive_root)
        tables(root, d / "tables")
        for sub in ("corrected", "behaviour", "tables"):
            for f in (root / sub).iterdir():
                assert f.read_bytes() == (d / sub / f.name).read_bytes(), f.name
        assert json.loads(json.dumps(explore())) == json.loads(
            (root / "states.json").read_text()
        )
        dump(d / "integration.csv", audit(root))
        assert (d / "integration.csv").read_bytes() == (
            root / "integration.csv"
        ).read_bytes()
        print(
            "clean recomputation matched three derived directories, state graph summary and integration table"
        )
    readouts(root, archive_root)
    matrices(root)
    archived(root, archive_root)
    print("PASS")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
