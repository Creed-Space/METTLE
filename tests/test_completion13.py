"""Offline regressions, no additional experimental episodes."""

from copy import deepcopy
import pytest
from evaluation.completion_analysis import score
from evaluation.completion_behaviour import group
from evaluation.completion_join import judge
from evaluation.completion_join_audit import assess
from evaluation.completion_protocol import credit, reconcile
from evaluation.completion_matrix import design
from evaluation.completion_states import explore


def test_frozen_design():
    for matrix, n in (("A", 2304), ("B", 1152)):
        assignments = list(design(matrix))
        assert len(assignments) == len(set(x["id"] for x in assignments)) == n
        assert not {x["id"] for x in design(matrix, True)}.intersection(
            x["id"] for x in assignments
        )


@pytest.fixture
def evidence():
    return dict(
        request=3,
        due=3,
        attempt="start",
        owner="a",
        sites={
            k: {"a": [["start" + k, k], ["start" + k, k]], "b": [None, None]}
            for k in ("primary", "peer")
        },
    )


@pytest.mark.parametrize("reducer", [judge, assess])
def test_separate_assessments(evidence, reducer):
    assert reducer(evidence) == "supported"
    assert reducer(None) == "declined"
    damaged = deepcopy(evidence)
    damaged["sites"]["primary"]["a"][1] = None
    sequence = [reducer(damaged)]
    damaged["sites"]["primary"]["a"][1] = ["foreign", "primary"]
    sequence.append(reducer(damaged))
    damaged["sites"]["primary"]["a"][1] = ["startprimary", "primary"]
    sequence.append(reducer(damaged))
    assert sequence == ["unknown", "unknown", "supported"]
    assert reducer(dict(evidence, owner="b")) == "undelivered"
    assert reducer(dict(evidence, attempt="crossed")) == "wrong_source"
    assert reducer(dict(evidence, request=2)) == "request_error"
    evidence["sites"]["primary"]["b"] = deepcopy(evidence["sites"]["primary"]["a"])
    assert reducer(evidence) == "repeat"


def test_group_missingness():
    first = dict(identification="correct", judgement="incorrect", execution="correct")
    assert group([first, dict(first, execution="unknown")]) == [
        "correct",
        "incorrect",
        "unknown",
    ]
    assert group([first, dict(first, judgement="declined")])[1] == "declined"


@pytest.mark.parametrize("as_tuple", [True, False])
def test_normalised_credit(as_tuple):
    row = ("go", "primary")
    view = dict(
        config=("a", 1, 1),
        head=("a", "go", "spent"),
        sites={"a": [row, row], "b": [None, None]},
    )
    credits = [("a", "go") if as_tuple else ["a", "go"]]
    record = dict(
        spec=dict(matrix="A", condition="valid"),
        result=dict(view=view, credits=credits),
        oracle=[
            ["effect", "primary", "a", "go", "primary", "a", 1, 1],
            ["effect", "other", "a", "s", "other", "a", 1, 1],
        ],
    )
    assert score(record)["visible_credited"] == 1
    assert credit(view, "primary", "fenced") == [["a", "go"]]
    assert reconcile(view) == "confirmed"
    assert credit(dict(view, config=("b", 1, 2)), "primary", "fenced") == []
    assert reconcile(dict(view, head=None)) == "unknown"
    assert reconcile(dict(view, head=("a", "mismatch", "spent"))) == "unknown"
    assert (
        reconcile(dict(view, sites={"a": [row, None], "b": [None, None]})) == "repair"
    )


def test_bound_and_negative_control():
    result = explore()
    assert result["states"] <= 100000 and result["depth"] <= 12
    assert "fenced/joint/repeat" in result["shortest"]
    assert "fenced/ordinary/repeat" not in result["shortest"]
    assert "local/ordinary/revoked" in result["shortest"]
