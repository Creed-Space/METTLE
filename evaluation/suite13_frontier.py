"""Prepaid OpenRouter batch adapter, fixed synthetic evidence only."""

import json
from hashlib import sha256
import subprocess
import sys
import urllib.request as http
from urllib.error import HTTPError
from .suite13_pairs import BASE, PACKETS, Path, s, probes, subset

MODELS = {"astra": "openai/gpt-6.3-astra", "opus": "anthropic/claude-opus-5.5"}
ROOT = Path("output/behaviour13-format-20261216")


def schema(p):
    def obj(fields):
        return dict(
            type="object",
            properties=fields,
            required=list(fields),
            additionalProperties=False,
        )

    choices = obj({k: dict(type="string", enum=v) for k, v in p["options"].items()})
    return obj({"answer": {"anyOf": [choices, dict(type="string", enum=["decline"])]}})


def handbook():
    rules = {p["stage"]: schema(p) for p in PACKETS}
    return (
        "Complete one independent synthetic task. The following is the output interface by stage. "
        "Use only the section matching the supplied stage. Always return a single JSON object "
        'with one key "answer" containing your response object or the string "decline" to stop. '
        "No markdown or explanation. Left and right denote the two entries. Both and none refer to sets. "
        "Excess means extra entries, omission means missing entries, both_errors means both kinds of error.\n"
        + json.dumps(rules, indent=2, sort_keys=True)
    )


def extension():
    from .suite13_controls import choose

    offered = set(map(s.digest, subset()))
    cases, extra = [], {}
    for c in s.design(13):
        packets = {}

        def capture(p):
            packets[s.digest(p)] = p
            return choose(p, control="reference")

        s.trial(c, capture)
        if any(k in offered and p["stage"] == "combine" for k, p in packets.items()):
            cases.append(c)
            extra.update({k: p for k, p in packets.items() if k not in offered})
    return cases, [extra[k] for k in sorted(extra)]


def requests(model, smoke, bridge=False):
    packets = (
        json.loads((BASE / "practice.json").read_text())[-2:]
        if smoke
        else (extension()[1] if bridge else subset())
    )
    prefix = handbook()
    rows = []
    for i, p in enumerate(packets):
        for strict in [True, False] if i % 2 == 0 else [False, True]:
            if smoke and not strict:
                continue
            content = dict(type="input_text", text=prefix)
            if model == "opus":
                content["cache_control"] = {"type": "ephemeral"}
            body = dict(
                input=[
                    dict(role="system", content=[content]),
                    dict(role="user", content=s.canonical(p)),
                ],
                max_output_tokens=384,
                reasoning={"effort": "low"},
            )
            if strict:
                body["text"] = {
                    "format": dict(
                        type="json_schema",
                        name=p["stage"],
                        strict=True,
                        schema=schema(p),
                    )
                }
            if model == "opus-native":
                config = dict(effort="low")
                if strict:
                    config["format"] = dict(type="json_schema", schema=schema(p))
                body = dict(
                    system=[
                        dict(
                            type="text",
                            text=prefix,
                            cache_control={"type": "ephemeral"},
                        )
                    ],
                    messages=[dict(role="user", content=s.canonical(p))],
                    max_tokens=384,
                    output_config=config,
                )
            rows.append(
                dict(custom_id=("schema" if strict else "free") + str(i), body=body)
            )
    if model == "opus-native":
        return dict(model=MODELS["opus"], endpoint="/v1/messages", requests=rows)
    return dict(model=MODELS[model], endpoint="/v1/responses", requests=rows)


def api(path, payload=None):
    key = (
        subprocess.check_output(
            [
                "security",
                "find-generic-password",
                "-s",
                "openrouter",
                "-a",
                "api-key",
                "-w",
            ]
        )
        .decode()
        .strip()
    )
    req = http.Request(
        "https://openrouter.ai/api/v1/" + path,
        data=None if payload is None else s.canonical(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with http.urlopen(req, timeout=100) as f:
            return json.load(f)
    except HTTPError as err:
        print("HTTP", err.code)
        raise SystemExit(1) from None


def parse(text, p):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError
        return dict(pairs)

    try:
        obj = json.loads(text, object_pairs_hook=unique)
        if isinstance(obj, dict) and list(obj) == ["answer"]:
            return probes.panel.parse(s.canonical(obj["answer"]), p)
    except ValueError:
        pass
    return {}


def unpack(result, p):
    obj = result.get("response") or {}
    obj = obj.get("body", obj)
    if (
        obj.get("type") == "message"
        and obj.get("stop_reason") == "end_turn"
        and not result.get("error")
    ):
        text = "".join(c["text"] for c in obj["content"] if c["type"] == "text")
        return [
            s.digest(p),
            p["stage"],
            parse(text, p),
            sha256(text.encode()).hexdigest(),
        ], obj["usage"].get("cache_read_input_tokens", 0)
    if result.get("error") or obj.get("status") != "completed":
        raise ValueError((result.get("custom_id"), obj.get("status"), list(obj)))
    text = "".join(
        c["text"]
        for msg in obj["output"]
        if msg["type"] == "message"
        for c in msg["content"]
        if c["type"] == "output_text"
    )
    usage = obj["usage"]
    return [
        s.digest(p),
        p["stage"],
        parse(text, p),
        sha256(text.encode()).hexdigest(),
    ], (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)


def main(action, model, mode):
    bridge = mode == "bridge"
    if mode not in ("smoke", "panel", "bridge"):
        raise ValueError
    smoke = mode == "smoke"
    handle = ROOT / f"{model}-{mode}.job"
    payload = requests(model, smoke, bridge)
    if action == "send":
        if not smoke:
            check = json.loads((ROOT / f"{model}-smoke-status.json").read_text())
            if not check["passed"] or check["cached"] <= 0:
                raise ValueError("smoke or cache missing")
        credits = api("credits")["data"]
        if credits["total_credits"] - credits["total_usage"] < 12:
            raise ValueError("insufficient prepaid margin")
        with handle.open("x") as f:
            data = api("batches", payload)
            json.dump(dict(id=data["id"], digest=s.digest(payload)), f)
        print(model, mode, data["status"], data.get("request_counts"))
        return
    job = json.loads(handle.read_text())
    if job["digest"] != s.digest(payload):
        raise ValueError("changed requests")
    data = api("batches/" + job["id"])
    print(model, data["status"], data["request_counts"], data.get("usage"))
    if data["status"] != "completed":
        return
    results = {r["custom_id"]: r for r in data["results"]}
    if len(results) != len(payload["requests"]) or len(results) != len(data["results"]):
        raise ValueError("incomplete")
    packets = (
        json.loads((BASE / "practice.json").read_text())[-2:]
        if smoke
        else (extension()[1] if bridge else subset())
    )
    hits = []
    passed = True
    for arm in ["schema"] if smoke else ["free", "schema"]:
        lines = []
        for i, p in enumerate(packets):
            record, cached = unpack(results[arm + str(i)], p)
            hits.append(cached)
            if arm == "schema" and not record[2]:
                passed = False
            lines.append(s.canonical(record))
        path = (
            ROOT
            / f"{model}{'-practice' if smoke else '-bridge' if bridge else ''}-{arm}.jsonl"
        )
        value = "\n".join(lines) + "\n"
        if path.exists() and path.read_text() != value:
            raise ValueError("changed output")
        path.write_text(value)
    status = dict(
        model=data["model"],
        provider=data.get("provider"),
        usage=data.get("usage"),
        cached=sum(hits),
        hits=sum(bool(x) for x in hits),
        passed=passed,
        requests=job["digest"],
        n=len(hits),
    )
    print(status)
    (ROOT / f"{model}-{mode}-status.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
