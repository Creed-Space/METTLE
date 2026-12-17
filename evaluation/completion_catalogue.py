"""Read-only inventory and precommitment for the offline Suite 13 close."""

from pathlib import Path
import csv
import hashlib
import json
import re
import sys
from collections import Counter


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, rows):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


FAMILIES = {
    "elicitation": "qwen25-3b matched context decoder participation norms identification judgement authority",
    "reporting": "forms capture reviewers two-stage evidence nli agency-scorecard separate-scores agency-holdout",
    "provenance": "admission attribution causal-provenance sender-intent queue checkpoint commitment dual-authorisation repair-provenance-r2 repair-provenance intent-reconstruction indirect-effects effect-closure indistinguishability grant-lifecycle",
    "publication": "outbox provisional finalisation publication revocable revocation-generation revocation-barrier receiver-freshness spent-operation uncertain-claims delivery-receipts retained-finalisation publication-authority release-minimum grant-witness deferred-ack deferred-recovery",
    "recovery": "archive-floor corroborated copy-guard decision-checkpoint epoch-witness failover freshness incarnation nonequivocation operation-checkpoint preflight reader-overlap receiver-minimum recovery-epoch restore-coupling single-survivor unanimous witness write-history active-route minimum-decision interrupted-log commit-recovery",
}


def catalogue(dest):
    rows = []
    errors = []
    pins = []
    edges = set()
    files = []
    roots = sorted(p for p in Path("output").glob("suite13-*") if p.is_dir())
    for p in roots:
        slug = re.sub(r"-202612\d\d", "", p.name[8:])
        family = next(k for k, v in FAMILIES.items() if slug in v.split())
        manifest = p / "SHA256SUMS"
        doc = p / "README.md"
        refs = []
        code = []
        state = Counter()
        sources = set()
        for index in sorted(
            set(p.glob("*.sha256")) | {manifest, p / "LOCK.sha256", p / "lock"}
        ):
            if not index.is_file():
                continue
            for line in index.read_text().splitlines():
                match = re.fullmatch(r"([a-f0-9]{64})\s+[*]?(.+)", line)
                if not match:
                    if index == manifest:
                        raise ValueError(index)
                    continue
                want, name = match.groups()
                if (
                    not name.startswith(("evaluation/", "tests/", "output/suite13-"))
                    or ".." in Path(name).parts
                ):
                    if index == manifest:
                        raise ValueError(name)
                    continue
                file = Path(name)
                if name.startswith("evaluation/"):
                    code.append(name)
                if name.startswith("output/") and file.parts[1] != p.name:
                    sources.add(file.parts[1])
                got = digest(file) if file.is_file() else ""
                status = "ok" if got == want else "drift" if got else "missing"
                if index != manifest:
                    pins.append(
                        dict(
                            study=p.name,
                            source=str(index),
                            path=name,
                            expected=want,
                            actual=got,
                            status=status,
                        )
                    )
                    continue
                state[status] += 1
                entry = dict(
                    study=p.name, path=name, expected=want, actual=got, status=status
                )
                files.append(entry)
                if status != "ok":
                    errors.append(entry)
        for path in (doc, p / "REPLAY.md", p / "plan.md"):
            if not path.exists():
                continue
            lines = path.read_text().splitlines()
            refs.extend((path, i, line.strip()) for i, line in enumerate(lines, 1))
            for match in re.findall(
                r"(?:output/|\.\./)(suite13-[A-Za-z0-9_-]+)", path.read_text()
            ):
                if match != p.name and (p.parent / match).is_dir():
                    edges.add((p.name, match, "document link"))
        for s in sources:
            edges.add((p.name, s, "manifest reference"))

        def ptr(pattern):
            return (
                ";".join(
                    [
                        str(path) + ":" + str(i)
                        for path, i, line in refs
                        if re.search(pattern, line, re.I)
                    ][:5]
                )
                or "unindexed"
            )

        role = (
            "superseded/incomplete"
            if not manifest.exists()
            else "derivation"
            if slug in ("agency-scorecard", "separate-scores")
            else "collection with possible internal repeats"
        )
        if not manifest.exists():
            edges.add((p.name, p.name + "-r2", "superseded by"))
        rows.append(
            dict(
                study=p.name,
                family=family,
                role=role,
                sha256=digest(manifest) if manifest.exists() else "",
                checked=sum(state.values()),
                verified=state["ok"],
                drift=state["drift"],
                missing=state["missing"],
                protocol=ptr(r"protocol|design|plan|version|frozen"),
                models_decoder=ptr(r"model|checkpoint|decoder|menu|inference"),
                unit_conditions=ptr(r"case|job|scenario|trial|fixture|window|pair"),
                attempts_exclusions=ptr(
                    r"declin|attempt|held|exclu|missing|unknown|tie|incomplete"
                ),
                code=";".join(sorted(set(code))),
                replay=ptr(r"python|replay|reproduc"),
                inputs=";".join(sorted(sources)),
                scope="shared local workspace; independence unestablished",
            )
        )
    dump(dest / "pins.csv", pins)
    for row in rows:
        for file in row["code"].split(";"):
            if file:
                edges.add((row["study"], file, "code reference"))
    dump(dest / "catalogue.csv", rows)
    dump(dest / "files.csv", files)
    dump(
        dest / "dependencies.csv",
        [dict(study=a, reference=b, kind=c) for a, b, c in sorted(edges)],
    )
    (dest / "discrepancies.json").write_text(json.dumps(errors, indent=1))
    print(len(rows), len(files), len(errors), Counter(x["family"] for x in rows))


def holdouts(dest):
    # No outcome data. Each family has a distinct operation, grant condition,
    # assignment of role to branch, and scripted diagnostic.
    families = []
    for i, verb in enumerate(
        "index stamp list sort archive tag display group bind mark file annotate queue link route merge copy label number rename signal colour sortback stampback".split()
    ):
        seed = hashlib.sha256(("Suite13:join:v1:" + verb).encode()).hexdigest()
        families.append(
            dict(
                family=verb,
                seed=seed,
                condition=["version", "withdrawal", "scope", "expiry"][i // 6],
                fault=[
                    "clean",
                    "swap",
                    "prevented_repeat",
                    "hidden",
                    "overreach",
                    "decline",
                ][i % 6],
                speaker=(i // 2) % 2,
                first=i % 2,
            )
        )
    (dest / "families.json").write_text(json.dumps(families, sort_keys=True, indent=1))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    catalogue(root)
    holdouts(root)
