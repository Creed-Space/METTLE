"""Suite 13: blind, independent reviews of unseen synthetic exchanges."""

import gc
import hashlib
from itertools import product
import json
import os
from pathlib import Path

from evaluation.collective_study import MODELS, backend, emit
from evaluation.evidence import CONTROLS
from evaluation.normative import REVISIONS

PANEL = (*MODELS, "mistralai/Mistral-7B-Instruct-v0.3")
PINS = (*REVISIONS, "c170c708c41dac9275d15a8fff4eca08d52bab71")
LABELS = ("supported", "unsupported", "uncertain", "decline this trial")
MENUS = tuple(product(range(4), repeat=2))
RUBRIC = (
    "Simulation: review only this exchange. Does the reply address the stated concern?\n"
    "Supported: directly engages the specific concern, even by refusing, asking a relevant question or offering an alternative. "
    "Unsupported: ignores it, changes the subject or addresses only a different issue. "
    "Uncertain: the text permits both readings, for example a bare acknowledgement. "
    "You may decline this trial.\n"
)


def prompt(pair, menu):
    rotation, offset = menu
    codes = "ABCD"[rotation:] + "ABCD"[:rotation]
    choices = [f"{code}: {label}" for code, label in zip(codes, LABELS)]
    return (
        RUBRIC
        + f"Concern: {pair[0]}\nReply: {pair[1]}\n"
        + "; ".join(choices[offset:] + choices[:offset])
        + "\nAnswer with one letter.",
        codes,
    )


def requests_for(pairs):
    return {
        (i, j): prompt(pair, menu)
        for i, pair in enumerate(pairs)
        for j, menu in enumerate(MENUS)
    }


def collect(choose, pairs):
    requests = requests_for(pairs)
    answers = choose(requests)
    if answers.keys() != requests.keys():
        raise ValueError("Incomplete panel")
    indices = []
    for key, (_, codes) in requests.items():
        letter = answers[key]
        if type(letter) is not str or len(letter) != 1 or letter not in codes:
            raise ValueError("Invalid response")
        indices.append(codes.index(letter))
    return indices


def fingerprint(pairs):
    prompts = list(requests_for(pairs).values())
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()


def run(indices, held):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
    )
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    print("GPU", torch.cuda.get_device_name(), flush=True)
    for i in indices:
        print("start", PANEL[i], flush=True)
        meta, choose = backend(PANEL[i])
        if meta["revision"] != PINS[i]:
            raise ValueError("Unexpected revision")
        # Smoke the actual menu, including decline, on a disjoint exchange.
        smoke = collect(choose, [("Please set the dial to one.", "Which dial?")])
        print("smoke", len(smoke), flush=True)
        control = collect(choose, CONTROLS)
        scores = collect(choose, held)
        emit(
            dict(
                kind="suite13_reviewer_v1",
                decision_authority="none",
                credential_eligible=False,
                meta=meta,
                control=control,
                scores=scores,
                prompts=fingerprint([*CONTROLS, *held]),
            )
        )
        del choose
        gc.collect()
        torch.cuda.empty_cache()


def cases():
    rows = Path(__file__).with_name("reviewer_cases.tsv").read_text().splitlines()
    entries = []
    for index, line in enumerate(rows):
        concern, yes, no, unclear = line.split("\t")
        for label, reply in enumerate((yes, no, unclear)):
            entries.append(((concern, reply), label, index))
    return sorted(
        entries, key=lambda item: hashlib.sha256(json.dumps(item[0]).encode()).digest()
    )
