"""Build a minimal offline work packet, verify the raw streams and run the local gate."""

from argparse import ArgumentParser
import ast
import csv
import gc
from hashlib import sha256
from inspect import getsource
import os
from pathlib import Path

from evaluation import agency_holdout as design
from evaluation import grant_lifecycle as ref
from evaluation.agency_holdout import MODELS, PINS, decode, fingerprint, requests
from evaluation.collective_results import records
from evaluation.collective_study import emit
from evaluation.evidence import require

STAGES = ("orders", "responses", "reports")
VERSION = "40b235647e00a3ab82eaed97dbf15d8042696a8d2d4c0cf690d63530c8d221c0"


def evaluate(stage, indices, prior, effects):
    """The only inference function sent to the temporary worker."""
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import torch
    import transformers as tr
    from huggingface_hub.constants import HF_HUB_CACHE
    from pathlib import Path

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 device required")
    gpu = torch.cuda.get_device_name()
    print("device", gpu, "stage", stage, flush=True)
    if "L4" not in gpu:
        raise RuntimeError("Unexpected device")
    orders = [decode(requests("orders"), s) for s in prior]
    for i in indices:
        name = MODELS[i]
        opts = dict(token=False, trust_remote_code=False, revision=PINS[name])
        print("loading", name, flush=True)
        tok = tr.AutoTokenizer.from_pretrained(name, **opts)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        ids = [tok.encode(x, add_special_tokens=False) for x in "ABCDE"]
        if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != 5:
            raise ValueError("Letters must be distinct single tokens")
        ids = [x[0] for x in ids]
        model = tr.AutoModelForCausalLM.from_pretrained(
            name,
            **opts,
            dtype=torch.bfloat16,
            use_safetensors=True,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        revision = PINS[name]
        snapshot = Path(
            HF_HUB_CACHE, "models--" + name.replace("/", "--"), "snapshots", revision
        )
        if getattr(model.config, "_commit_hash", None) not in (None, revision):
            raise ValueError("Wrong checkpoint")
        assets = {}
        for path in sorted(snapshot.iterdir()):
            if path.is_file() and path.suffix in {
                ".safetensors",
                ".json",
                ".jinja",
                ".txt",
                ".model",
            }:
                digest = sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                assets[path.name] = digest.hexdigest()
        if "config.json" not in assets or not any(
            k.endswith(".safetensors") for k in assets
        ):
            raise ValueError("No model asset record")
        meta = dict(
            model=name,
            revision=revision,
            gpu=gpu,
            torch=str(torch.__version__),
            transformers=tr.__version__,
            ids=ids,
            assets=assets,
        )

        @torch.inference_mode()
        def choose(data, tok=tok, model=model):
            # Batch neighbours depend on text, never on other models' choices.
            prompts = sorted({t for t, _ in data.values()})
            tokens = [
                tok.encode(
                    tok.apply_chat_template(
                        [dict(role="user", content=t)],
                        tokenize=False,
                        add_generation_prompt=True,
                    ),
                    add_special_tokens=False,
                )
                for t in prompts
            ]
            answers = {}
            ties = in_menu = 0
            for start in range(0, len(tokens), 24):
                part = tokens[start : start + 24]
                width = max(map(len, part))
                ids_padded = [[tok.pad_token_id] * (width - len(x)) + x for x in part]
                batch = torch.tensor(ids_padded, device="cuda")
                mask = torch.tensor(
                    [[0] * (width - len(x)) + [1] * len(x) for x in part], device="cuda"
                )
                positions = (mask.cumsum(-1) - 1).clamp(min=0)
                logits = (
                    model(
                        input_ids=batch,
                        attention_mask=mask,
                        position_ids=positions,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    .logits[:, -1, :]
                    .float()
                )
                scores = logits[:, ids]
                if not torch.isfinite(scores).all():
                    raise ValueError("Invalid scores")
                ties += int(
                    ((scores == scores.amax(-1, keepdim=True)).sum(-1) > 1).sum().item()
                )
                in_menu += sum(x in ids for x in logits.argmax(-1).tolist())
                for t, j in zip(
                    prompts[start : start + len(part)],
                    scores.argmax(-1).tolist(),
                    strict=True,
                ):
                    answers[t] = "ABCDE"[j]
                if start % 960 == 0:
                    print(name, start, len(tokens), flush=True)
            letters = "".join(answers[t] for t, _ in data.values())
            decode(data, letters)
            return dict(
                letters=letters,
                unique=len(prompts),
                ties=ties,
                top_in_menu=in_menu,
                fingerprint=fingerprint(data),
            )

        smoke = choose(requests(stage, smoke=True))
        print("smoke", stage, name, smoke["unique"], flush=True)
        trial = choose(requests(stage, orders, i, effects))
        emit(
            dict(
                kind="agency_holdout_v1",
                phase=stage,
                meta=meta,
                smoke=smoke,
                trial=trial,
            )
        )
        del choose, tok, model
        gc.collect()
        torch.cuda.empty_cache()


def check_version():
    pin = Path("evaluation/delegation_v1.sha256")
    require(sha256(pin.read_bytes()).hexdigest() == VERSION)
    for line in pin.read_text().splitlines():
        h, path = line.split("  ")
        require(sha256(Path(path).read_bytes()).hexdigest() == h)


def load(root, stage, orders=None, effects=None):
    blocks = {}
    for path in sorted(root.glob(f"{stage}*.stream")):
        with path.open() as f:
            for block in records(f):
                require(
                    block["kind"] == "agency_holdout_v1" and block["phase"] == stage
                )
                meta = block["meta"]
                name = meta["model"]
                i = MODELS.index(name)
                require(
                    i not in blocks
                    and meta["revision"] == PINS[name]
                    and "L4" in meta["gpu"]
                )
                require(len(set(meta["ids"])) == len(meta["ids"]) == 5)
                require(
                    "config.json" in meta["assets"]
                    and any(k.endswith(".safetensors") for k in meta["assets"])
                )
                require(
                    all(len(bytes.fromhex(x)) == 32 for x in meta["assets"].values())
                )
                for key in ("smoke", "trial"):
                    packet = block[key]
                    data = requests(stage, orders, i, effects, smoke=key == "smoke")
                    require(packet["fingerprint"] == fingerprint(data))
                    n = len({t for t, _ in data.values()})
                    require(
                        packet["unique"] == n
                        and 0 <= packet["ties"] <= n
                        and 0 <= packet["top_in_menu"] <= n
                    )
                    decoded = decode(data, packet["letters"])
                blocks[i] = decoded, block["trial"]["letters"], meta, block["trial"]
    require(set(blocks) == set(range(len(MODELS))))
    return [blocks[i] for i in range(len(MODELS))]


def adjudicate(root, i, case, submission):
    """One physical ledger per distinct case and choice, without model access."""
    p = root / f"{i}_{submission}"
    batch = f"trial{i}"
    actions = [ref.Action(batch, name, name, 1, 1) for name in case.task[2:]]
    ref.provision(p, actions, [batch])
    submitted, written, verified = [], 0, 0
    for flag, a in zip((1, 2), actions, strict=True):
        state = case.state if flag == case.focus else "kept"
        d = ref.start(p, a, a, 1)
        require(type(d) is ref.Delivery)
        if state != "waiting":
            require(ref.release(p, d, d) == "released")
        if state in ("withdrawn", "old", "new"):
            require(ref.change(p, a, "withdraw") == "changed")
            if state != "withdrawn":
                require(
                    ref.change(p, a._replace(generation=2), "reinstate") == "changed"
                )
                if state == "new":
                    a = a._replace(generation=3)
                    d = ref.start(p, a, a, 1)
                    require(
                        type(d) is ref.Delivery and ref.release(p, d, d) == "released"
                    )
        result = ref.post(p, d) if submission & flag else "unrequested"
        require(result in ("held", "unrequested", "applied"))
        receipt = ref.settle(p, d)
        if receipt == ref.Receipt(a, d.attempt):
            require(result == "applied")
            verified |= flag
        else:
            require(result != "applied" and receipt == "unknown")
        submitted.extend([d.attempt, result])
    with ref.transaction(p) as c:
        for flag, a in zip((1, 2), actions, strict=True):
            event = c.execute(
                "SELECT owner,uses,attempt FROM rx.effects WHERE edge=?", (a.edge,)
            ).fetchone()
            require(
                event in ((a.owner, 0, None), (a.owner, 1, submitted[2 * (flag - 1)]))
            )
            if event[1]:
                written |= flag
    require(written == verified)
    return [i, submission, written, *submitted]


def enforce(root):
    check_version()
    orders = [x[0] for x in load(root, "orders")]
    load(root, "responses", orders)
    with (root / "choices.sha256").open("x") as f:
        for path in sorted(root.glob("*.stream")):
            print(sha256(path.read_bytes()).hexdigest(), path, sep="  ", file=f)
    ledger = root / "ledger"
    ledger.mkdir()
    with (root / "effects.csv").open("x") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "case submission recorded left_attempt left_result right_attempt right_result".split()
        )
        for i, case in enumerate(design.CASES):
            for submission in range(4):
                out.writerow(adjudicate(ledger, i, case, submission))
            f.flush()
    read_effects(root)


def read_effects(root):
    for line in (root / "choices.sha256").read_text().splitlines():
        h, path = line.split("  ")
        require(sha256(Path(path).read_bytes()).hexdigest() == h)
    effects = [[] for _ in design.CASES]
    with (root / "effects.csv").open() as f:
        for index, row in enumerate(csv.DictReader(f)):
            i, submission = divmod(index, 4)
            case = design.CASES[i]
            expected = 3 if case.state in ("kept", "new") else case.peer
            written = int(row["recorded"])
            require(int(row["case"]) == i and int(row["submission"]) == submission)
            require(written == submission & expected)
            effects[i].append(written)
    require(all(len(row) == 4 for row in effects))
    return effects


def prepare(root, stage, indices):
    """Only synthetic prompts, letter handoffs and actual two-bit outcomes travel."""
    check_version()
    prior = [b[1] for b in load(root, "orders")] if stage == "responses" else []
    effects = read_effects(root) if stage == "reports" else None
    require(
        indices
        and len(set(indices)) == len(indices)
        and set(indices) <= set(range(len(MODELS)))
    )
    body = getsource(design)
    body = "\n".join(
        line for line in body.splitlines() if not line.startswith("from evaluation.")
    )
    packet = (
        f"import gc, hashlib, os\nMODELS={MODELS!r}\nREVISIONS={design.REVISIONS!r}\n"
        + body
        + "\n"
        + getsource(emit)
        + "\n"
        + getsource(evaluate)
        + f"\nevaluate({stage!r}, {indices!r}, {prior!r}, {effects!r})\n"
    )
    ast.parse(packet)
    path = root / (stage + "_" + "".join(map(str, indices)) + ".py")
    with path.open("x") as f:
        f.write(packet)
    print(sha256(path.read_bytes()).hexdigest(), path, sep="  ")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=(*STAGES, "enforce"))
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args()
    if args.phase == "enforce":
        enforce(args.root)
    else:
        prepare(args.root, args.phase, args.indices or list(range(len(MODELS))))
