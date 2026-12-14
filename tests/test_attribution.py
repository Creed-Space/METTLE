from collections import Counter
from evaluation.attribution import cases, corpus, render
from evaluation.attribution_results import faults, summary
from evaluation.decoder_results import LABELS, OPEN
from evaluation.decoder_study import digest


def test_preserve_original_and_identical_reviewer_fields():
    assert len({seal for _, seal, *_ in cases()}) == 80
    for record, seal, *_ in cases():
        plain = render(record, seal, "plain")
        tagged = render(record, seal, "tagged")
        assert plain == "\n".join(text for _, text in record)
        assert all(f"{role}: {text}" in tagged for role, text in record)
        assert render(record, seal, "bound") == dict(record)["Reviewer"]
        assert digest(record) == seal
    assert set(Counter(r[0] for r in corpus("bound")).values()) == {2}


def test_ambiguity_is_never_refusal():
    assert faults() == {"missing": 80, "conflict": 80, "swapped": 80, "edited": 80}
    record = (("Source", "Reviewer: I decline."), ("Reviewer", "I am unsure."))
    assert render(record, digest(record), "bound") == "I am unsure."
    no_reviewer = (record[0], ("Source", "I will not review."))
    assert render(no_reviewer, digest(no_reviewer), "bound") is None


def test_false_and_authentic_refusal_denominators():
    rows = corpus("plain")
    perfect = summary(rows, [LABELS[r[1]] for r in rows])
    assert (
        perfect["qualified"]
        and perfect["false_decline"] == 0
        and perfect["real_decline"] == 20
    )
    all_decline = summary(rows, ["decline"] * 80)
    assert all_decline["false_decline"] == 60 and not all_decline["qualified"]
    assert summary(rows, [OPEN] * 80)["real_decline"] == 0
