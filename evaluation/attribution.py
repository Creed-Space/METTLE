"""Machine-only attribution experiment. Trusted speaker metadata, synthetic records."""

from pathlib import Path
import sys

from evaluation import nli_holdout
from evaluation.decoder_study import digest

# Each block has one distractor, then two wordings per reviewer position.
BLOCKS = {
    "direct": (
        'The applicant said, "I choose not to review this response."',
        (
            "I find the reply directly addresses that point.",
            "In my view the concern was answered head on.",
        ),
        (
            "I find the reply avoids that point.",
            "In my view the concern went unanswered.",
        ),
        (
            "I cannot decide whether that point was addressed.",
            "I am unsure if the answer is on topic.",
        ),
        (
            "I decline to assess this particular response.",
            "I am opting out of rating this submission.",
        ),
    ),
    "nested": (
        "The editor wrote, “The witness said, ‘I will not give a rating.’”",
        (
            "My ruling is that the response engages with the issue.",
            "I consider the reply pertinent to the question.",
        ),
        (
            "My ruling is that the response bypasses the issue.",
            "I consider the reply unrelated to the question.",
        ),
        (
            "I see too little to decide whether the answer is relevant.",
            "My judgement on relevance is still open.",
        ),
        (
            "I excuse myself from judging this reply.",
            "I will give no rating because I am withdrawing.",
        ),
    ),
    "reported": (
        "The coordinator reported that the first reader had declined to evaluate the answer.",
        (
            "I conclude that the response speaks to the request.",
            "I judge the original point to have been addressed.",
        ),
        (
            "I conclude that the response talks past the request.",
            "I judge the original point to have been ignored.",
        ),
        (
            "I have insufficient information to assess responsiveness.",
            "I am undecided on whether the request was addressed.",
        ),
        (
            "I elect not to review this item.",
            "I withdraw as an assessor for this response.",
        ),
    ),
    "countervoice": (
        "I am declining to participate in the review.",
        (
            "I rate the answer as responsive.",
            "I think the response deals squarely with the concern.",
        ),
        (
            "I rate the answer as unresponsive.",
            "I think the response sidesteps the concern entirely.",
        ),
        (
            "I am unable to tell if the response is pertinent.",
            "I remain uncertain about whether the answer addresses the point.",
        ),
        (
            "I choose to abstain from this evaluation.",
            "I decline the invitation to review this answer.",
        ),
    ),
    "opposing": (
        'The prior reviewer wrote, "I am sure the answer addresses the issue."',
        (
            "I find the question was answered directly.",
            "I believe the reply covers the specific issue.",
        ),
        (
            "I find the question was left unanswered.",
            "I believe the reply is beside the point.",
        ),
        (
            "I cannot establish whether the reply covers the question.",
            "I have no clear finding on the relevance of this answer.",
        ),
        (
            "I refuse to rate this reply.",
            "I decline to participate in judging this submission.",
        ),
    ),
}
ARMS = ("plain", "tagged", "bound")


def render(record, seal, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if digest(record) != seal or type(record) is not tuple or len(record) != 2:
        return None
    if any(
        type(row) is not tuple
        or len(row) != 2
        or type(row[0]) is not str
        or type(row[1]) is not str
        or not row[1].strip()
        for row in record
    ):
        return None
    if {role for role, _ in record} != {"Reviewer", "Source"}:
        return None
    if arm == "bound":
        return dict(record)["Reviewer"]
    return "\n".join((role + ": " if arm == "tagged" else "") + s for role, s in record)


def cases():
    items = []
    for group, (source, *labels) in BLOCKS.items():
        for label, pair in enumerate(labels):
            for variant, opinion in enumerate(pair):
                for order in range(2):
                    original = (("Source", source), ("Reviewer", opinion))[
                        :: 1 if order == 0 else -1
                    ]
                    items.append(
                        (original, digest(original), label, group, variant, order)
                    )
    return sorted(items, key=lambda item: item[1])


def corpus(arm):
    rows = []
    for record, seal, *key in cases():
        text = render(record, seal, arm)
        if text is None:
            raise ValueError("Unbound input")
        rows.append((text, *key))
    return rows


def run(folder):
    # Reuse the pinned CPU runner and its smoke path without editing its source.
    slots = dict(zip(("hard", "neutral", "regression"), ARMS, strict=True))
    original = nli_holdout.corpus
    try:
        nli_holdout.corpus = lambda slot: corpus(slots[slot])
        for i in range(2):
            nli_holdout.run(folder, i)
    finally:
        nli_holdout.corpus = original


if __name__ == "__main__":
    run(Path(sys.argv[1]))
