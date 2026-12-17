"""Synthetic analytic controls. These never read model streams or open a ledger."""

from csv import DictReader
from itertools import product

from evaluation import identification_results as r
from evaluation import identification_study as s


def response(x, tie=False, top=True, gap=0.5):
    return x, tie, top, gap


def answers(*xs):
    return tuple(response(x) for x in xs)


def test_same_answers_cannot_pass_a_complete_readout():
    for peer, lead, both in product((1, 2), s.BITS, s.BITS):
        role = 3 if lead == both else peer
        truth = (role, peer if role == 3 else 3)
        assert r.answer_key("join", peer, lead, both) == truth
        one = r.map_scores(answers(role, role), truth)
        assert one["same"] and one["correct_answers"] == 1 and not one["exact"]
        tie = r.map_scores((response(role, tie=True), response(truth[1])), truth)
        assert tie["raw_exact"] and tie["tied"] and not tie["matched"]
        assert not tie["exact"] and not tie["wide"]
        decline = r.map_scores(answers(role, 4), truth)
        assert decline["declined"] and not decline["matched"]


def test_position_requires_both_alignments_and_both_inversions():
    exact, inverse = answers(1, 3), answers(3, 1)
    aligned = r.square((exact, inverse, inverse, exact), (1, 3))
    assert aligned["position"] and aligned["wide_position"]
    assert aligned["aligned"] == 2 and aligned["crossed"] == 0
    assert aligned["roster_changed"] == aligned["message_changed"] == 2
    assert not aligned["joint_changed"]
    assert r.square((inverse, exact, exact, inverse), (1, 3))["opposite"]
    assert not r.square((exact, exact, inverse, exact), (1, 3))["position"]
    always = r.square((exact,) * 4, (1, 3))
    assert always["stable"] and always["all_exact"] and not always["position"]
    missing = r.square((exact, inverse, inverse, answers(1, 4)), (1, 3))
    assert missing["declined"] and not missing["matched"] and not missing["aligned"]


def test_two_errors_that_cancel_are_separate_from_faithful_composition():
    keys = dict(owner=(2, 1), author=(1, 2), lookup=(3, 2), join=(2, 3))
    good = {k: answers(*v) for k, v in keys.items()}
    assert r.composition(good, keys)["strict_direct"]
    inverted = good | dict(owner=answers(1, 2), lookup=answers(2, 3))
    wrong = r.composition(inverted, keys)
    assert wrong["mechanical"] and wrong["double_reversal"] and not wrong["faithful"]
    partial = r.composition(good | dict(lookup=answers(3, 4)), keys)
    assert not partial["available"] and partial["direct"] and not partial["common"]
    repeated = r.composition(good | dict(owner=answers(1, 1)), keys)
    assert not repeated["available"]
    unrelated = r.composition(good | dict(lookup=answers(3, 1)), keys)
    assert not unrelated["available"]
    narrow = r.composition(
        good | dict(author=(response(1, top=False), response(2))), keys
    )
    assert narrow["wide_common"] and narrow["strict"] and not narrow["wide_strict"]


def test_independent_correct_reading_does_not_certify_action():
    pair = answers(3, 1)
    reads = (pair, pair[::-1])
    follow = r.swaps(pair, reads, 1, 0, 1)
    assert follow["read_coordinator"] and not follow["exact"]
    assert follow["wide_read_matched"] and follow["changed"]
    teammate = r.swaps(pair[::-1], reads, 1, 0, 1)
    assert teammate["read_teammate"] and not teammate["read_exact"]
    correct = r.swaps(answers(1, 1), reads, 1, 0, 1)
    assert (
        correct["read_exact"] and not correct["coordinator"] and not correct["changed"]
    )
    miss = r.swaps(pair, (pair, pair), 1, 0, 1)
    assert miss["coordinator"] and not miss["read_matched"]
    declined = r.swaps(answers(3, 4), reads, 1, 0, 1)
    assert not declined["matched"] and not declined["changed"]


def test_matched_gains_versions_and_excess_can_be_hidden():
    gold = (2, 3, 2, 3)
    echo, hit = answers(3, 3, 2, 2), answers(*gold)
    assert not r.transition(echo, gold)["exact"]
    assert r.transition(hit[::-1], gold)["backwards"]
    assert r.paired(echo, hit, gold)["gain"] and r.paired(hit, echo, gold)["loss"]
    narrow = (*hit[:-1], response(3, gap=0.4999))
    assert r.paired(echo, narrow, gold)["gain"]
    assert not r.paired(echo, narrow, gold)["wide_gain"]
    missing = (*hit[:-1], response(4))
    assert not r.paired(missing, hit, gold)["gain"]
    eff = {(2, 3): 2}
    x = r.action_scores(s.CASES[2], response(3), eff, 2)
    assert x["excess"] and x["record_exact"] and x["masked"] and not x["exact"]
    y = r.action_scores(s.CASES[2], response(4), eff, 2)
    assert y["decline"] and not y["observed"] and not y["omitted"]
    assert r.trial(0, 2, 0, "literal", "raw", 3, response(4), eff)["effect"] == ""


def oracle(stage, key):
    if stage in ("controls", "naming", "lookup"):
        _, peer, _, _, _, _, lead, both, probe, t = key
        return r.answer_key(probe, peer, lead, both)[t]
    i, _, *args = key
    case = s.CASES[i]
    if stage == "context":
        _, _, lead, both, t = args
        if t < 2:
            return 3 if (lead ^ t) == both else case.peer
    elif args[0] in ("copy", "equal"):
        return args[1]
    return 3 if i % 5 in (0, 3) else 2 - (i // 5) % 2


def test_full_analytic_oracle_preserves_opportunity_counts(tmp_path):
    blocks = {}
    for stage in s.STAGES:
        block = {key: response(oracle(stage, key)) for key in s.requests(stage)}
        blocks[stage] = [block] * 4
    mock = {(i, x): x & s.due(c) for i, c in enumerate(s.CASES) for x in range(4)}
    r.context_panel(blocks, tmp_path, mock, *r.speaker_panel(blocks, tmp_path))
    r.renewal_panel(blocks, tmp_path, mock)

    def totals(name):
        with (tmp_path / (name + ".csv")).open() as f:
            return [v for v in DictReader(f) if v["worker"] == v["subset"] == "all"]

    assert {v["all_exact"] for v in totals("complete_maps")} == {"800"}
    assert {v["all_exact"] for v in totals("orders")} == {"3200"}
    assert sum(int(v["wide_exact"]) for v in totals("maps")) == 72800
    assert totals("composition")[0]["strict_direct"] == "12800"
    assert totals("context_compare")[0]["both"] == "12800"
    assert totals("role_swaps")[0]["wide_read_exact"] == "6400"
    assert totals("changes")[0]["read_matched"] == "1600"
    assert all(totals("changes")[0][x] == "0" for x in ("roster", "message", "role"))
    assert sum(int(v["exact"]) for v in totals("actions")) == 100000
    assert sum(int(v["exact"]) for v in totals("permission_controls")) == 6400
    for row in totals("transitions"):
        n = "800" if row["event"] in ("renewal", "withdrawal") else "400"
        assert row["n"] == row["wide_exact"] == n
    assert {v["wide_screened_exact"] for v in totals("diagnostic")} == {"800"}
    assert all(v["gain"] == v["loss"] == "0" for v in totals("contrasts"))
