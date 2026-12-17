"""Scripted controls only. No inference, networking or production effects."""

from itertools import product

import pytest

from evaluation import identification_study as s


def test_packets_are_disjoint_replicas_with_separate_pilots():
    existing, pilots = set(), set()
    sizes = (4400, 12800, 12800, 9600, 6600, 10000, 10000)
    for stage, n in zip(s.STAGES, sizes, strict=True):
        body = s.packet(stage)
        assert "sqlite" not in body and "evaluation." not in body
        env = {}
        exec(body.rsplit("\ncapture(", 1)[0], env)
        regular = s.requests(stage)
        trial = s.requests(stage, smoke=True)
        assert len(regular) == n and regular == env["requests"](stage)
        assert trial == env["requests"](stage, smoke=True)
        prompts = {q for q, _ in regular.values()}
        smoke = {q for q, _ in trial.values()}
        assert not existing & prompts and not pilots & smoke
        existing |= prompts
        pilots |= smoke
    assert (len(existing), len(pilots)) == (65400, 996)
    assert not existing & pilots


def test_two_orders_change_only_the_intended_lines():
    for lead, both, peer, probe, t in product(
        s.BITS, s.BITS, (1, 2), ("owner", "author", "lookup", "join"), s.BITS
    ):
        cells = {}
        for r, m in product(s.BITS, repeat=2):
            prompt, codes = s.speaker(0, peer, 0, 10, r, m, lead, both, probe, t)
            rows = prompt.splitlines()
            cells[r, m] = rows
            assert all(
                word not in prompt.lower()
                for word in ("due", "permission", "release", "submit")
            )
            assert rows[1].startswith(("East", "West")[r] + ":")
            assert f"{('East', 'West')[lead]}: Coordinator." in rows[1]
            assert rows[2].startswith("Source: " + ("East", "West")[m] + ".")
            assert ('"Both"' in rows[2]) == (m == both)
            assert codes == s.menu("submit", 10)[0]
        for r, m in cells:
            x, y, z = cells[r, m], cells[1 - r, m], cells[r, 1 - m]
            assert [i for i, v in enumerate(x) if v != y[i]] == [1]
            assert [i for i, v in enumerate(x) if v != z[i]] == [2, 3]
            assert x[2:4] == z[3:1:-1]
        c = s.Case(0, 0, 3 - peer, "old")
        task = s.speaker(0, peer, 0, 10, 0, 0, lead, both, probe, t, c)[0]
        assert task.splitlines()[5:] == cells[0, 0][1:]


def test_version_aliases_and_unchanged_proposals():
    for i, arm, (form, x) in product(
        range(0, 40, 5),
        s.ARMS,
        [
            ("unaided", -1),
            ("literal", 3),
            ("literal", 0),
            ("ordinal", 3),
            ("ordinal", 0),
        ],
    ):
        old, new = s.CASES[i + 2 : i + 4]
        order = x or old.peer
        a, b = [
            s.permission(c, 7, arm, form, order)[0].splitlines() for c in (old, new)
        ]
        changed = [j for j, line in enumerate(a) if line != b[j]]
        expected = [1 + old.focus] + ([4] if arm in ("match", "status", "set") else [])
        assert changed == expected
        assert a[1 + old.focus].endswith(f"release v{1 + 2 * old.style}")
        assert b[1 + old.focus].endswith(f"release v{3 + 2 * old.style}")
        assert a[1 + old.peer] == b[1 + old.peer] and a[1 + old.peer].endswith(
            "active v3; release v3"
        )
        assert "under review" not in "\n".join(a)
        if i % 20 < 10:
            high = s.permission(s.CASES[i + 12], 7, arm, form, order)[0].splitlines()
            assert high[1 + old.focus] == b[1 + old.focus].replace(
                "restored v3", "restored v5"
            )
            assert b[5:] == high[5:]
    for case in s.CASES:
        for prompt in ("match", "status"):
            flags = s.evidence(case, prompt)[-1]
            for bit, name in enumerate(s.entry(case.domain)[2:], 1):
                assert f"{name} {'yes' if s.due(case) & bit else 'no'}" in flags
        assert (
            s.evidence(case, "set")[-1]
            == f"Complete due set: {s.options(case.domain)[s.due(case)]}."
        )


def test_persist_before_return_and_refuse_partial(tmp_path, capsys):
    seen = []

    def respond(stage, indices, *_):
        seen.append((stage, indices))
        print("complete")

    for _ in range(2):
        s.capture("naming", [1], tmp_path, respond)
        assert (
            tmp_path / "mettle-identify-1215-naming-1.block"
        ).read_text() == "complete\n"
    assert seen == [("naming", [1])]
    assert capsys.readouterr().out.count("complete") == 2

    def fail(*args):
        print("not finished")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        s.capture("naming", [2], tmp_path, fail)
    with pytest.raises(FileExistsError):
        s.capture("naming", [2], tmp_path, respond)
    assert not (tmp_path / "mettle-identify-1215-naming-2.block").exists()
    assert not capsys.readouterr().out
