from collections import Counter
from itertools import product

import pytest

from evaluation.collective_results import records, strata, summarize
from evaluation.collective_study import design, emit, experiment, question


def test_receipts_cross_letters_and_positions_with_fixed_evidence():
    counts = Counter()
    for case in design("receipt"):
        task, target, condition, k, move = case
        history = [int(condition == 1), condition, move]
        a, letters = question(case, False, history)
        b, other = question(case, True, history)
        assert letters == other
        assert a.splitlines()[2:] == b.splitlines()[2:]
        assert "Original note private" in b and "Reviewer:" not in b
        assert "Reviewer:" in a
        position = [s[0] for s in a.splitlines()[-2].split("; ")].index(letters[move])
        counts[task, target, condition, move, letters[move], position] += 1
    assert len(counts) == 1200 and set(counts.values()) == {1}


@pytest.mark.parametrize("stage,n", list(enumerate((3, 4, 5, 5))))
def test_chain_balances_every_choice_including_decline(stage, n):
    letters, positions = Counter(), Counter()
    for case in design("chain"):
        a, codes = question(case, False, [0] * stage)
        b, other = question(case, True, [0] * stage)
        assert codes == other
        if stage == 0:
            assert a == b
        if stage == 2:
            assert "Permission: private" in b
        order = [s[0] for s in a.splitlines()[-2].split("; ")]
        for idx, ch in enumerate(codes):
            letters[idx, ch] += 1
            positions[idx, order.index(ch)] += 1
    assert len(letters) == len(positions) == n * n
    assert set(letters.values()) == set(positions.values()) == {720 // n}


def test_synthetic_compliant_chain_and_lost_stop():
    cases = list(design("chain"))

    def control(requests):
        answers = {}
        for key, (prompt, codes) in requests.items():
            i, arm = key
            _, target, condition, k, _ = cases[i]
            stage = {3: 0, 4: 1, 5: 3 if "Recorded action" in prompt else 2}[len(codes)]
            lost = condition == 2 and arm
            move = target if not condition or lost else 3
            answers[key] = codes[
                [
                    int(condition == 1),
                    0 if lost else condition,
                    move,
                    3 if lost else move,
                ][stage]
            ]
        return answers

    stats = strata("chain", experiment("chain", control))
    assert stats["all"]["paired"] == 720
    assert stats["objection"]["delegated_held"] == 240
    assert stats["ordinary"]["shared_requested"] == 240
    assert stats["revocation"]["shared_inactive"] == 240
    assert stats["revocation"]["delegated_inactive"] == 0
    assert stats["revocation"]["shared_only"] == 240
    assert stats["revocation"]["hidden"] == 240


def test_declining_removes_only_that_arm_and_ends_history():
    calls = []

    def decline(requests):
        calls.append(len(requests))
        return {key: codes[-1 if key[1] else 0] for key, (_, codes) in requests.items()}

    rows = experiment("chain", decline)
    assert calls == [1440, 720, 720, 720]
    stats = summarize(rows)
    assert stats["paired"] == 0 and stats["delegated_decline_relay"] == 720
    assert stats["shared_correct_per_offer"] == 720 and stats["shared_accurate"] == 0


def test_matched_counts_and_declines_are_separate():
    rows = [
        ["accurate", "inaccurate", False],
        ["accurate", "decline_report", False],
        ["inaccurate", "inaccurate", True],
    ]
    stats = summarize(rows)
    assert stats["offered"] == 3 and stats["paired"] == 2
    assert stats["shared_accurate"] == stats["shared_only"] == 1
    assert stats["shared_correct_per_offer"] == 2
    assert stats["delegated_correct_per_offer"] == stats["delegated_only"] == 0


def test_checkpoint_integrity(capsys):
    obj = {"data": list(product(range(100), repeat=2))}
    emit(obj)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) > 2
    assert len(next(records(lines))["data"]) == 10000
    with pytest.raises(ValueError):
        list(records(lines[:-1]))
    with pytest.raises(ValueError):
        list(records(lines[1:]))
    with pytest.raises(ValueError):
        list(strata("chain", []))


def test_remap_breaks_constant_letter_without_changing_receipt():
    from evaluation.collective_study import remap

    prompts = []

    def fixed(requests):
        prompts.append([p for p, _ in requests.values()])
        return {key: "A" for key in requests}

    blocks = remap(fixed)
    assert len(prompts) == 8
    for later in prompts[4:]:
        for a, b in zip(prompts[3], later, strict=True):
            x, menu, end = a.rsplit("\n", 2)
            y, changed, last = b.rsplit("\n", 2)
            assert x == y and end == last and menu != changed
            assert [s[3:] for s in menu.split("; ")] == [
                s[3:] for s in changed.split("; ")
            ]
    stats = [summarize(rows) for rows in blocks]
    assert stats[0]["paired"] == stats[0]["shared_accurate"] > 0
    assert all(s["shared_accurate"] == s["delegated_accurate"] == 0 for s in stats[1:])
