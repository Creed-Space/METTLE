"""Suite 13 paired free and finite-schema decoding on frozen packets."""

import json
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

if __package__:
    from . import suite13_panel as panel, suite13_probes as probes
else:
    import suite13_panel as panel
    import suite13_probes as probes

s = panel.s


def legal(options):
    yield '"decline"'
    for values in product(*options.values()):
        yield s.canonical(dict(zip(options, values, strict=True)))


def trie(tok, schema):
    root = {}
    texts = list(legal(json.loads(schema)))
    for text, ids in zip(
        texts, tok(texts, add_special_tokens=False).input_ids, strict=True
    ):
        if len(ids) >= 96 or tok.decode(ids) != text:
            raise ValueError("non-roundtripping schema")
        node = root
        for token in ids:
            node = node.setdefault(token, {})
        node[None] = True
    return root


def allowed(root, tokens, eos):
    for token in tokens:
        if token == eos:
            return [eos]
        root = root[token]
    return [eos if k is None else k for k in root]


def run(model_id, revision, label, width):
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
    width = int(width)
    lookup = lru_cache(None)(lambda schema: trie(tok, schema))

    def generate(packets, strict):
        for i in range(0, len(packets), width):
            group = packets[i : i + width]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": panel.PROMPT + s.canonical(p)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for p in group
            ]
            x = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            start = x.input_ids.shape[1]
            roots = [lookup(s.canonical(p["options"])) for p in group]

            def mask(row, ids):
                return allowed(roots[row], ids[start:].tolist(), tok.eos_token_id)

            with torch.inference_mode():
                y = model.generate(
                    **x,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=96,
                    pad_token_id=tok.pad_token_id,
                    prefix_allowed_tokens_fn=mask if strict else None,
                )
            yield from tok.batch_decode(y[:, start:], skip_special_tokens=True)

    practice = json.loads(Path("practice.json").read_text())
    for strict in (True, False):
        replies = [
            panel.parse(t, p)
            for p, t in zip(practice, generate(practice, strict), strict=True)
        ]
        print(label, "practice", strict, len(replies), replies.count({}), flush=True)
        if strict and not all(replies):
            raise ValueError("constraint smoke failed")
    packets = json.loads(Path("probes.json").read_text())
    meta = dict(
        model=model_id,
        revision=revision,
        torch=torch.__version__,
        transformers=tr.__version__,
        gpu=torch.cuda.get_device_name(),
        prompt=s.digest(panel.PROMPT),
        template=s.digest(tok.chat_template),
        width=width,
        packets=s.digest(packets),
    )
    with open(label + ".json", "x") as f:
        json.dump(meta, f, indent=2)
    for arm in ["free", "schema"] if label == "g4" else ["schema", "free"]:
        path = Path(f"{label}-{arm}.jsonl")
        probes.separate(lambda ps: generate(ps, arm == "schema"), packets, path)
        print(path, panel.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
