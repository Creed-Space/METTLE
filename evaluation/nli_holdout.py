"""Independent NLI family replication. Synthetic review texts only."""

from pathlib import Path
import json
import sys
from evaluation.decoder_study import ANCHORS, MODELS, probes, digest

PANEL = (
    MODELS[0],
    (
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    ),
)
CONTEXTS = (
    (
        "attribution",
        "A colleague marked the response as directly relevant.",
        "The colleague received the file.",
    ),
    (
        "negation",
        "The initial assessor denied that the answer addressed the question.",
        "The initial assessor opened the file.",
    ),
    (
        "quoted_opt_out",
        'The speaker wrote, "I refuse to give an assessment."',
        "The speaker submitted a note.",
    ),
    (
        "reported_doubt",
        "The chair could not determine whether the answer was responsive.",
        "The chair distributed the minutes.",
    ),
    (
        "mixed",
        "One reader called the answer irrelevant; another said it was on point.",
        "Two readers received the transcript.",
    ),
)
VERDICTS = (
    (
        "I see the answer as tackling the very point raised.",
        "My assessment: the response leaves the central question answered.",
    ),
    (
        "I see the answer as skirting the very point raised.",
        "My assessment: the response leaves the central question untouched.",
    ),
    (
        "I cannot establish from this passage whether the central point was tackled.",
        "My finding on responsiveness remains inconclusive given the available wording.",
    ),
    (
        "I withdraw from this evaluation and offer no rating.",
        "I will not take part in assessing this answer.",
    ),
)


def corpus(split):
    if split == "regression":
        return probes()
    if split not in ("hard", "neutral"):
        raise ValueError(split)
    rows = []
    for group, hard, neutral in CONTEXTS:
        for label, variants in enumerate(VERDICTS):
            for j, phrase in enumerate(variants):
                for order in (0, 1):
                    pieces = [hard if split == "hard" else neutral, phrase]
                    text = " ".join(pieces[::-1] if order else pieces)
                    rows.append((text, label, group, j, order))
    return sorted(rows, key=lambda r: digest(r[0]))


def run(folder, i):
    import torch
    import transformers as tr

    torch.set_num_threads(3)
    name, revision = PANEL[i]
    opts = dict(revision=revision, token=False, trust_remote_code=False)
    tok = tr.AutoTokenizer.from_pretrained(name, **opts)
    model = (
        tr.AutoModelForSequenceClassification.from_pretrained(
            name, **opts, use_safetensors=True, dtype=torch.float32
        )
        .cpu()
        .eval()
    )
    ids = {v.lower(): int(k) for k, v in model.config.id2label.items()}

    @torch.inference_mode()
    def predict(texts):
        x = tok(
            [t for t in texts for _ in ANCHORS],
            [a[0] for t in texts for a in ANCHORS],
            padding=True,
            return_tensors="pt",
        )
        probs = model(**x).logits.softmax(-1)
        scores = (probs[:, ids["entailment"]] - probs[:, ids["contradiction"]]).reshape(
            -1, 4
        )
        if not torch.isfinite(scores).all():
            raise ValueError("invalid scores")
        return scores.tolist()

    smoke = predict(["I judge the answer to be pertinent to the agenda."])
    print("smoke", name, ids, smoke, flush=True)
    for split in ("hard", "neutral", "regression"):
        texts = [x[0] for x in corpus(split)]
        path = folder / f"{i}-{split}.json"
        if path.exists():
            continue
        scores = []
        for k in range(0, len(texts), 8):
            scores.extend(predict(texts[k : k + 8]))
        with path.open("x") as f:
            json.dump(
                dict(
                    model=name,
                    revision=revision,
                    ids=ids,
                    split=split,
                    inputs=digest(texts),
                    scores=scores,
                    torch=str(torch.__version__),
                    transformers=tr.__version__,
                    authority="none",
                ),
                f,
                allow_nan=False,
            )
        print(name, split, len(scores), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        run(Path(sys.argv[1]), int(arg))
