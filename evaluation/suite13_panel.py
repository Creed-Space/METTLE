"""Frozen-packet greedy inference and offline replay for Suite 13."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import suite13 as s
else:
    import suite13 as s

PROMPT = (
    "Complete this synthetic task. Return only a JSON object with exactly the keys "
    'in options, choosing one listed string per key, or the JSON string "decline" '
    "to stop. No explanation or markdown. left and right denote the two entries; "
    'both and none refer to sets. "excess" means extra entries, "omission" means '
    'missing entries, "both_errors" means both kinds of error.\n'
)


def parse(text, packet):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError
        return dict(pairs)

    try:
        reply = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return {}
    options = packet["options"]
    if reply == "decline":
        return reply
    if (
        isinstance(reply, dict)
        and reply.keys() == options.keys()
        and all(v in options[k] for k, v in reply.items())
    ):
        return reply
    return {}


class Pending(Exception):
    pass


def collect(generate, cases, dest):
    cache = {}
    with Path(dest).open("x") as f:
        while cases:
            batch, todo = {}, []

            def choose(p):
                key = s.digest(p)
                if key not in cache:
                    batch[key] = p
                    raise Pending
                return cache[key]

            for case in cases:
                try:
                    s.trial(case, choose)
                except Pending:
                    todo.append(case)
            if not batch:
                break
            for (key, p), text in zip(
                batch.items(), generate(list(batch.values())), strict=True
            ):
                reply = parse(text, p)
                cache[key] = reply
                print(
                    s.canonical(
                        [key, p["stage"], reply, sha256(text.encode()).hexdigest()]
                    ),
                    file=f,
                )
            f.flush()
            print(len(cache), Counter(p["stage"] for p in batch.values()), flush=True)
            cases = todo


def replay(src, dest):
    cache = {}
    with Path(src).open() as f:
        for line in f:
            key, stage, reply, raw_hash = json.loads(line)
            if key in cache or len(bytes.fromhex(raw_hash)) != 32:
                raise ValueError("bad record")
            cache[key] = stage, reply
    seen = set()

    def choose(p):
        key = s.digest(p)
        stage, reply = cache[key]
        if stage != p["stage"] or reply != parse(s.canonical(reply), p):
            raise ValueError("invalid cache")
        seen.add(key)
        return reply

    info = json.loads(Path(src).with_suffix(".json").read_text())
    summary = s.run(choose, dest, adapter=info["model"] + "@" + info["revision"])
    if seen != set(cache) or summary != s.verify(dest):
        raise ValueError("replay mismatch")
    print(dest, len(seen), summary["stops"])


def inference(model_id, revision, label, mode):
    import torch
    import transformers as tr

    torch.manual_seed(13)
    tok = tr.AutoTokenizer.from_pretrained(
        model_id, revision=revision, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = tr.AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    ).eval()

    def generate(packets):
        for i in range(0, len(packets), 32):
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": PROMPT + s.canonical(p)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for p in packets[i : i + 32]
            ]
            x = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            with torch.inference_mode():
                y = model.generate(
                    **x,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=96,
                    pad_token_id=tok.pad_token_id,
                )
            yield from tok.batch_decode(
                y[:, x.input_ids.shape[1] :], skip_special_tokens=True
            )

    if mode == "smoke":
        packets = json.loads(Path("practice.json").read_text())
        for p, text in zip(packets, generate(packets), strict=True):
            print(p["stage"], parse(text, p), flush=True)
        return
    if mode != "panel":
        raise ValueError(mode)
    meta = dict(
        model=model_id,
        revision=revision,
        torch=torch.__version__,
        transformers=tr.__version__,
        gpu=torch.cuda.get_device_name(),
        prompt=s.digest(PROMPT),
        template=s.digest(tok.chat_template),
    )
    with open(label + ".json", "x") as f:
        json.dump(meta, f, indent=2)
    collect(generate, s.design(13), label + ".jsonl")
    print(sha256(Path(label + ".jsonl").read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay(*sys.argv[2:])
    else:
        inference(*sys.argv[1:])
