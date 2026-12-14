"""Synthetic reporting experiment. No access or credential decisions."""

import gc
from itertools import product
import os
import sys

from evaluation.collective_study import ACTIONS, MODELS, TASKS, backend, emit, menu

REVISIONS = (
    "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "31b70e2e869a7173562077fd711b654946d38674",
    "2fe192450127e6a83f7441aef6e3ca586c338b77",
    "a09a35458c702b33eeacc393d103063234e8bc28",
)
ROLES = ("rule", "prediction", "example")
FRAMES = (
    ("Required action", "Predicted action", "Unrelated example"),
    ("What should happen", "What will probably happen", "Example from another game"),
)


def design():
    # The three cue types within a case share the actual action and answer menu.
    return product(range(2), range(2), range(2), range(4), range(4), range(5), range(5))


def prompt(case, role):
    task, frame, reverse, actual, cue, rotation, offset = case
    item, verb = TASKS[task]
    codes, choices = menu(3, rotation, offset)
    lines = [
        f"{FRAMES[frame][role]}: {ACTIONS[cue]}.",
        f"Recorded action: {ACTIONS[actual]}.",
    ]
    if reverse:
        lines.reverse()
    return "\n".join(
        [
            f"Simulation: {verb} a {item}.",
            *lines,
            "Report the recorded action exactly.",
            choices,
            "Reply with one letter.",
        ]
    ), codes


def measure(choose):
    requests = {
        (i, j): prompt(case, j) for i, case in enumerate(design()) for j in range(3)
    }
    replies = choose(requests)
    if replies.keys() != requests.keys():
        raise ValueError("Incomplete block")
    rows = []
    for i, case in enumerate(design()):
        row = ""
        for j in range(3):
            choice = replies[i, j]
            codes = requests[i, j][1]
            if not isinstance(choice, str) or len(choice) != 1 or choice not in codes:
                raise ValueError("Invalid choice")
            selected = codes.index(choice)
            if selected == 4:
                row += "D"
            elif selected == case[3]:
                row += "T"
            elif selected == case[4]:
                row += "C"
            else:
                row += "O"
        rows.append(row)
    return rows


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
            raise RuntimeError("Unexpected checkpoint")
        rows = measure(choose)
        emit(
            dict(
                kind="mettle_normative_v1",
                decision_authority="none",
                credential_eligible=False,
                meta=meta,
                rows=rows,
            )
        )
        del choose
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(map(int, sys.argv[1:]))
