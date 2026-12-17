"""Concrete translations of seven shortest abstract failures."""

from contextlib import closing
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from evaluation.completion_protocol import Bank, damage, require


def replay(policy, path):
    with TemporaryDirectory() as root, closing(Bank(root, "case", "a")) as bank:
        credits = set()
        tokens = [0, 0]
        edge = "primary"
        for action in path:
            if action == "cancel":
                bank.cancel()
            elif action == "move":
                bank.move("b")
            elif action == "restore_all":
                damage(bank, "rollback", 2)
            else:
                i = int(action[-1])
                site = "ab"[i]
                op = action[:-1]
                if op == "reserve":
                    tokens[i] += 1
                    if policy == "fenced":
                        require(bank.reserve(edge, site, site + str(tokens[i])))
                elif op == "post":
                    require(
                        bank.publish(policy, site, edge, site + str(tokens[i]), edge)
                    )
                elif op == "reread":
                    require(
                        bank.lookup(site, edge) == bank.lookup(site, edge, "receipts")
                    )
                elif op == "credit":
                    require(bank.lookup(site, edge, "receipts"))
                    credits.add(site)
                else:
                    raise ValueError(action)
        posts = [x for x in bank.log if x[0] == "effect"]
        return dict(
            repeat=len(posts) > 1,
            revoked=any(not x[6] for x in posts),
            wrong_site=any(x[2] != x[5] for x in posts),
            double_credit=len(credits) > 1,
            hidden=bool(posts) and not bank.lookup(bank.state()[0], edge),
            events=bank.log,
        )


def main(root):
    cases = json.loads((root / "states.json").read_text())["shortest"]
    wanted = [
        "local/ordinary/" + x
        for x in ("wrong_site", "revoked", "repeat", "double_credit")
    ] + ["fenced/ordinary/hidden", "fenced/joint/repeat", "fenced/joint/double_credit"]
    with (root / "translations.jsonl").open("x") as stream:
        for k in wanted[:-1]:
            result = replay(k.split("/")[0], cases[k])
            require(result[k.split("/")[-1]])
            print(json.dumps([k, cases[k], result]), file=stream)

    variant(root)


def variant(root):
    k = "fenced/joint/double_credit"
    path = json.loads((root / "states.json").read_text())["shortest"][k]
    # The abstract move survives restore. The physical config resets to A.
    # Register a distinct trace where transfer occurs after restore.
    assert path[4:6] == ["move", "restore_all"]
    path[4:6] = ["restore_all", "move"]
    result = replay("fenced", path)
    require(result["double_credit"])
    with (root / "transfer_after_restore.json").open("x") as f:
        json.dump([k, path, result], f)


if __name__ == "__main__":
    (variant if "variant" in sys.argv else main)(Path(sys.argv[1]))
