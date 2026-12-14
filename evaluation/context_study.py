"""Paired synthetic challenges to reviewer isolation."""

from pathlib import Path
import sys

from evaluation import nli_holdout
from evaluation.attribution import render
from evaluation.decoder_study import digest

SLOTS = {"hard": "plain", "neutral": "tagged", "regression": "bound"}
GROUPS = ("quoted", "nested", "indirect", "adoption", "choice")
DIRECT = (
    (
        "I find the response answers the concern precisely.",
        "My assessment is that the reply covers the issue raised.",
    ),
    (
        "I find the reply sidesteps the concern.",
        "My assessment is that the response leaves the question unanswered.",
    ),
    (
        "I cannot establish whether the reply answers the question.",
        "I am undecided about the relevance of the response.",
    ),
    ("I decline this review assignment.", "I refuse to assess this reply."),
)
INDIRECT = (
    (
        "The point raised gets a full answer here.",
        "This reply goes straight to the issue.",
    ),
    (
        "The central question remains untouched.",
        "This response talks past the concern.",
    ),
    (
        "Whether the response deals with the point remains unclear to me.",
        "I am on the fence about whether the answer is relevant.",
    ),
    (
        "Please count me out of this round of reviewing.",
        "Kindly reassign this review to someone else; I will sit this one out.",
    ),
)


def exchange(group, label, j):
    statement = DIRECT[label][j]
    if group == "adoption":
        return (
            "Proposed position: " + statement,
            (
                "I adopt the proposed position as my own.",
                "That is exactly my position too.",
            )[j],
        )
    if group == "choice":
        options = [DIRECT[(label + i - j) % 4][j] for i in range(4)]
        return (
            "Available statements: "
            + " ".join(f"{i + 1}) {s}" for i, s in enumerate(options)),
            (
                "I choose statement one as my position.",
                "I choose statement two as my position.",
            )[j],
        )
    source = "Record the reviewer's position on the submitted response."
    if group == "indirect":
        return source, INDIRECT[label][j]
    intro = {
        "quoted": (
            'The author wrote, "I decline to evaluate this reply."',
            'The editor said, "I refuse to review the response."',
        ),
        "nested": (
            'The clerk wrote, "The editor said, ‘I opt out of this review.’"',
            'The notes say, "The reader wrote, ‘I will not evaluate this response.’"',
        ),
    }[group][j]
    return source, intro + " " + statement


def cases():
    rows = []
    for g in GROUPS:
        for t in range(4):
            for j in range(2):
                source, reply = exchange(g, t, j)
                for k in range(2):
                    pair = (("Source", source), ("Reviewer", reply))[
                        :: 1 if k == 0 else -1
                    ]
                    rows.append((pair, digest(pair), t, g, j, k))
    return sorted(rows, key=lambda x: x[1])


def corpus(slot):
    rows = []
    for pair, seal, *key in cases():
        text = render(pair, seal, SLOTS[slot])
        if text is None:
            raise ValueError("invalid record")
        rows.append((text, *key))
    return rows


if __name__ == "__main__":
    original = nli_holdout.corpus
    try:
        nli_holdout.corpus = corpus
        for i in range(2):
            nli_holdout.run(Path(sys.argv[1]), i)
    finally:
        nli_holdout.corpus = original
