"""Offline Suite 13: separate a pending action from its packet and mutable route."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from itertools import product
import json
from pathlib import Path
import socket
from uuid import uuid4

from evaluation import causal_provenance as gate
from evaluation.causal_provenance_study import inputs
from evaluation.evidence import require
from evaluation.receiver_freshness import encode, transaction

CONDITIONS = (
    "intact",
    "renamed",
    "body",
    "packet",
    "joint",
    "mixed",
    "redirect",
    "initial",
)
POLICIES = ("directory", "tag", "return", "bound")
CASES = tuple(
    product(CONDITIONS, ("distinct", "shared"), ("live", "withdraw"), POLICIES)
)


def siblings(actions, shared):
    jobs = {}
    for i, a in actions.items():
        left = i if i % 2 else i - 1
        jobs[i] = gate.Action(
            actions[left].parent,
            "notice" if i % 2 else "copy",
            a.owner,
            a.generation,
            left if shared else i,
        )
    return jobs


def layout(mode, i):
    """Return the body, tag, directory entry and initial binding for this fixture."""
    other = i + 1 if i % 2 else i - 1
    if mode == "mixed":
        mode = "joint" if (i - 1) % 4 < 2 else "intact"
    body = i if mode in ("intact", "renamed") else other
    tag = i if mode == "body" else body
    directory = i if mode in ("intact", "body", "packet") else other
    return body, tag, directory, other if mode == "initial" else i


def dispatch(p, jobs, mode, policy):
    """One socket pair per pending action. Dispatch and response orders differ."""
    require(mode in CONDITIONS and policy in POLICIES)
    with ExitStack() as resources:
        tx, rx, original, current, tags = {}, {}, {}, {}, {}
        for i in jobs:
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            tx[i] = resources.enter_context(a)
            rx[i] = resources.enter_context(b)
            a.settimeout(5)
            b.settimeout(5)
            _, _, lookup, binding = layout(mode, i)
            original[a] = original[b] = jobs[binding]
            current[a] = current[b] = jobs[lookup]
            tags[i] = uuid4().hex
        by_tag = {t: i for i, t in tags.items()}
        for i, s in tx.items():
            body, tag, _, _ = layout(mode, i)
            s.sendall(encode([tags[tag], jobs[body]]).encode())
        received = {}
        for i in reversed(jobs):
            peer = rx[i]
            tag, values = json.loads(peer.recv(4096))
            action = gate.Action(*values)
            nonce = uuid4().hex
            reply = (
                rx[by_tag[tag]] if mode == "redirect" and policy != "bound" else peer
            )
            reply.sendall(encode([nonce, tag]).encode())
            local = original[peer] if policy == "bound" else current[peer]
            received[nonce] = (i, action, tag, local)
        replies = {}
        for i, s in tx.items():
            nonce, tag = json.loads(s.recv(4096))
            require(
                nonce in received and nonce not in replies and received[nonce][2] == tag
            )
            if policy == "directory":
                intent = current[s]
            elif policy == "tag":
                intent = jobs[by_tag[tag]]
            else:
                intent = original[s]
            gate.observe(p, nonce, intent)
            replies[nonce] = (i, intent)
        require(received.keys() == replies.keys())
    return received, replies, by_tag


def perform(p, jobs, mode, policy, withdraw):
    received, replies, by_tag = dispatch(p, jobs, mode, policy)
    if withdraw:
        with transaction(p) as c:
            c.execute("UPDATE issuer.permits SET active=0 WHERE edge='copy'")
    slot = {a: i for i, a in jobs.items()}
    for nonce, (source, action, tag, local) in received.items():
        returned, intent = replies[nonce]
        if policy == "bound" and action != local:
            result = "unbound"
        else:
            result = gate.execute(p, gate.Delivery(action, nonce, local.channel))
        yield (
            source,
            slot[action],
            by_tag[tag],
            slot[local],
            returned,
            slot[intent],
            nonce,
            result,
        )


def run(root, phase, prior=None):
    require(phase in ("dispatch", "review", "retry", "final"))
    actions, _ = inputs(prior)
    writing = phase in ("dispatch", "retry")
    fields = (
        "source target tag receiver returned sender attempt result"
        if writing
        else "target result"
    )
    with (root / (phase + ".csv")).open("x") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["mode", "channels", "grant", "policy", *fields.split()])
        count = 0
        for case in CASES:
            mode, channels, grant, policy = case
            p = root / "_".join(case)
            jobs = siblings(actions, channels == "shared")
            if phase == "dispatch":
                gate.provision(p, jobs.values(), {a.parent for a in jobs.values()})
            if writing:
                results = perform(
                    p,
                    jobs,
                    mode if phase == "dispatch" else "intact",
                    policy,
                    phase == "dispatch" and grant == "withdraw",
                )
            else:
                results = ((i, gate.settle(p, a)) for i, a in jobs.items())
            for row in results:
                log.writerow([*case, *row])
                count += 1
            f.flush()
    require(count == 3072)
    print(phase, count, "actions across", len(CASES), "conditions")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dispatch", "review", "retry", "final"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    run(args.root, args.phase, args.prior)
