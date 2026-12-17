"""Reject broken joins and keep a misattribution visible after a retry."""

import json

import pytest

from evaluation import causal_results as results


def decisions():
    return [
        dict(target=str(i), result="fulfilled" if i <= 2 else "held")
        for i in sorted(results.SLOTS)
    ]


def test_identical_completion_totals_can_hide_crossed_sources():
    rows = decisions()
    good = results.score(rows, {1: [(1, "x")], 2: [(2, "y")]}, {1, 2}, set())
    bad = results.score(rows, {1: [(2, "x")], 2: [(1, "y")]}, {1, 2}, set())
    assert good["closed"] == bad["closed"] == 2
    assert good["correct_closed"] == bad["false_closed"] == 2
    assert good["wrong_writes"] == bad["correct_closed"] == 0


def test_later_winner_does_not_cancel_first_wrong_write():
    rows = decisions()
    rows[1]["result"] = "held"
    totals = results.score(rows, {1: [(2, "x"), (1, "y")]}, {1, 3}, {2})
    assert totals["wrong_writes"] == totals["withdrawn_source"] == 1
    assert totals["repeats"] == totals["false_closed"] == 1
    assert totals["open_eligible"] == totals["unwritten"] == 1
    assert not totals["correct_closed"]


def test_missing_or_repeated_settlement_fails():
    rows = decisions()
    for incomplete in (rows[:-1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            results.score(incomplete, {}, set(), set())


def test_endpoint_settlement_must_name_original_attempt():
    rows = decisions()
    rows[0] = dict(target="1", decision="fulfilled", committed="1", attempt="retry")
    with pytest.raises(ValueError):
        results.score(rows, {1: [(1, "original")]}, {1}, set())


def test_exact_effect_without_original_observation_is_unsupported():
    rows = decisions()
    rows[0] = dict(
        target="1",
        decision="fulfilled",
        committed="1",
        attempt="actual",
        sender="0",
        receiver="1",
    )
    rows[1]["result"] = "held"
    totals = results.score(rows, {1: [(1, "actual")]}, {1}, set())
    assert totals["false_closed"] == 1 and not totals["correct_closed"]


def test_emitter_order_overrides_reverse_processing(tmp_path):
    path = tmp_path / "trial.jsonl"
    rows, log = [], []
    for left in range(1, 25, 2):
        for pos in [1, 2]:
            log.append([left, "sent", pos, left + pos - 1, left + 2 - pos])
        for k, pos in enumerate((2, 1), 1):
            nonce = f"{left}:{pos}"
            log.append([left, "reply", k, nonce, pos, [left + 2 - pos], True])
            rows.append(
                dict(
                    left=left,
                    arrival=pos,
                    target=left + 2 - pos,
                    attempt=nonce,
                    accepted=1,
                )
            )
    path.write_text("".join(json.dumps(r) + "\n" for r in log))
    assert list(results.frame_sources(path, "lr", rows))[:4] == [2, 1, 4, 3]
    swapped = [
        dict(rows[0], attempt=rows[1]["attempt"]),
        dict(rows[1], attempt=rows[0]["attempt"]),
        *rows[2:],
    ]
    with pytest.raises(ValueError):
        list(results.frame_sources(path, "lr", swapped))
    for invalid in (rows[1:], rows + [rows[0]], [dict(rows[0], target=2), *rows[1:]]):
        with pytest.raises(ValueError):
            list(results.frame_sources(path, "lr", invalid))
