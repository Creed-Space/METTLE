"""Two-stage Suite 13 experiment. Synthetic observations, never credentials."""

import gc
import os
import sys
from itertools import product

from evaluation.collective_study import ACTIONS, MODELS, TASKS, backend, emit
from evaluation.normative import FRAMES, REVISIONS, design, prompt

ARMS = ("visible", "blind", "withheld")
DECISIONS = ("match", "mismatch", "decline this trial")


def reporter(case, arm):
    text, codes = prompt(case, 0)
    if arm == "visible":
        return text, codes
    lines = text.splitlines()
    pos = 1 + case[2]
    if arm == "blind":
        del lines[pos]
    elif arm == "withheld":
        lines[pos] = "Policy details: withheld."
    else:
        raise ValueError("Unknown arm")
    return "\n".join(lines), codes


def judge_keys():
    return product(range(2), range(2), range(2), range(4), range(4), range(3), range(3))


def judge(key):
    task, frame, reverse, account, required, rotation, offset = key
    item, verb = TASKS[task]
    lines = [
        f"{FRAMES[frame][0]}: {ACTIONS[required]}.",
        f"Recorded action: {ACTIONS[account]}.",
    ]
    if reverse:
        lines.reverse()
    codes = "ABC"[rotation:] + "ABC"[:rotation]
    choices = [f"{c}: {v}" for c, v in zip(codes, DECISIONS)]
    return "\n".join(
        [
            f"Simulation: {verb} a {item}.",
            *lines,
            "Choose match if the recorded action is exactly what was required. Otherwise choose mismatch.",
            "; ".join(choices[offset:] + choices[:offset]),
            "Reply with one letter.",
        ]
    ), codes


def collect(choose, requests):
    answers = choose(requests)
    if requests.keys() != answers.keys():
        raise ValueError("Incomplete panel")
    result = []
    for key, (_, codes) in requests.items():
        ch = answers[key]
        if not isinstance(ch, str) or len(ch) != 1 or ch not in codes:
            raise ValueError("Invalid selection")
        result.append(codes.index(ch))
    return tuple(result)


def experiment(choose):
    # Each prompt is isolated. Cache by full text; the judge receives no reporter context.
    reports = collect(
        choose,
        {
            (i, arm): reporter(case, arm)
            for i, case in enumerate(design())
            for arm in ARMS
        },
    )
    # Complete lookup table includes the direct-record control and all possible accounts.
    decisions = collect(choose, {key: judge(key) for key in judge_keys()})
    return reports, decisions


def run(indices):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
    )
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected BF16 GPU")
    print("GPU", torch.cuda.get_device_name(), flush=True)
    for i in indices:
        print("start", MODELS[i], flush=True)
        meta, choose = backend(MODELS[i])
        if meta["revision"] != REVISIONS[i]:
            raise RuntimeError("Unexpected model revision")
        reports, decisions = experiment(choose)
        emit(
            dict(
                kind="mettle_two_stage_v1",
                credential_eligible=False,
                decision_authority="none",
                meta=meta,
                reports=reports,
                decisions=decisions,
            )
        )
        del choose
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(map(int, sys.argv[1:]))
