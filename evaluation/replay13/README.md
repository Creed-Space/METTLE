# Suite 13 replay, completion study of 16 December 2026

The [findings](../SUITE13_FINDINGS.md) report synthetic observations. The
[claim register](claims.csv) preserves the original 20 decisions, denominators,
filters and limits. Paths in its evidence column are relative to the restricted
completion directory. The [catalogue](catalogue.csv) extracts the study,
family, manifest digest and check counts from the frozen catalogue. Blank
digests indicate absent manifests. The original incomplete repair-provenance
run remains excluded because two additional pins drifted.

## Public checks

From the checkout root with the project development environment, run

```sh
(cd evaluation/replay13 && shasum -a 256 -c SHA256SUMS)
python3 -m pytest -q tests/test_completion13.py tests/test_policy_replay.py
```

C8 is reproducible here. The test recomputes the depth-12 graph and compares
its serialised SHA-256 against the historical states.json. The graph has
8,550 states, 23,374 edges and 938 frontier states with unexplored successors.
C8a (general safety and progress) and C9 (independent agency) remain unavailable
as conclusions, even with full access. The reported OnionLens comparisons are
external observations. Later behaviour studies have separate local archives.

## Restricted replay

C1 through C7b, including their lettered variants, depend on the frozen archive.
Request access from the study custodian under the original permissions and
retention terms. Supply the authorised read-only tree with output/completion13-20261216,
output/suite13-* and the evaluation and tests files named in freeze/files.csv.
Keep the archive outside version control. There is no public download. A copy
of the current checkout alone lacks the records.

Use Python 3.13 with assertions enabled and an absolute archive root. Run

```sh
python3 -m evaluation.completion_close /absolute/path/to/archive
```

The command checks the pinned completion manifest, then its contents and
47,064 historical entries. A missing or changed input stops replay and lists
affected claim groups or inventory checks. The manifest authenticates neither
custody nor collection time. Historical source hashes refer to the original
reducers. This checkout supplies revised path handling and table checks.
No collectors, model calls or new physical trials run.

| Claims | Comparison in the completion directory |
| --- | --- |
| C1 to C3b | Rebuild behaviour/groups.csv, scores.csv, intervals.csv, controls.json and cube.csv from earlier studies. Keep ties and exclusions. |
| C4 | Compare active-route writer histories with closing-route visibility. |
| C5 to C6b | Check main/A.jsonl and B.jsonl chains, rebuild corrected/ and verify 48 opposing-history pairs. Use corrected visibility after the original list/tuple mismatch affected 1,374 cells. |
| C7 to C7b | Reconstruct integration.csv from frozen assignments, traces and outcomes. Keep visible, clean and supported counts separate. |

The reducer compares derived files byte for byte in temporary storage,
including tables/ and integration.csv, and checks the state summary.
A PASS establishes agreement with this archive within those checks.
It provides no independent replication or production guarantee.
