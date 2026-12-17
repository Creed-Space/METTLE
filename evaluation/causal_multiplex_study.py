"""Offline Suite 13. Two child actions may use one ordered local connection."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import socket
import subprocess
import sys
from uuid import uuid4

from evaluation import causal_provenance as gate
from evaluation.causal_dispatch_study import siblings
from evaluation.causal_provenance_study import inputs
from evaluation.evidence import require
from evaluation.receiver_freshness import encode

MODES = ("clean", "cross", "joint", "lost", "common")
SEQUENCES = ("none", "left", "right", "lr", "rl")
ORDERS = ("forward", "reverse")
POLICIES = ("active", "service", "position", "anchor")
JOBS = siblings(inputs()[0], True)
LEFTS = tuple(range(1, 25, 2))


def send(s, value):
    s.sendall(encode(value).encode() + b"\n")


def receive(stream):
    raw = stream.readline(4096)
    require(raw.endswith(b"\n"))
    return json.loads(raw)


def emit(path, mode, sequence, policy, fds):
    """Separate process. Only the auditor reads its log of actual emissions."""
    order = {"none": [], "left": [0], "right": [1], "lr": [0, 1], "rl": [1, 0]}
    with ExitStack() as stack, path.open("x") as log:
        for left, fd in zip(LEFTS, fds, strict=True):
            peer = stack.enter_context(socket.socket(fileno=fd))
            peer.settimeout(15)
            stream = stack.enter_context(peer.makefile("rb"))
            released = []
            for i in order[sequence]:
                src = left + i
                target = left + 1 - i if mode in ("cross", "joint", "common") else src
                send(peer, JOBS[target])
                released.append(src)
                print(encode([left, "sent", len(released), src, target]), file=log)
            send(peer, None)
            log.flush()
            # An erroneous emitter index in the common fault preserves membership.
            retained = released[::-1] if mode == "common" else released
            for k in range(1, len(released) + 1):
                nonce, ordinal, body = receive(stream)
                if policy == "active":
                    allowed = retained
                else:
                    pos = k if policy == "service" else ordinal
                    allowed = (
                        [retained[pos - 1]]
                        if pos in range(1, len(retained) + 1)
                        else []
                    )
                ok = gate.Action(*body) in [JOBS[i] for i in allowed]
                print(encode([left, "reply", k, nonce, ordinal, allowed, ok]), file=log)
                send(peer, [nonce, ok])


def exchange(peer, mode, order, policy):
    """Capture the transport position before handing a frame to the work queue."""
    binding, queue = {}, []
    with peer.makefile("rb") as stream:
        while (body := receive(stream)) is not None:
            nonce = uuid4().hex
            position = len(queue) + 1
            if mode != "lost":
                binding[nonce] = position
            queued = 3 - position if mode == "joint" else binding.get(nonce)
            queue.append((nonce, position, queued, gate.Action(*body)))
        if order == "reverse":
            queue.reverse()
        for nonce, position, queued, action in queue:
            used = binding.get(nonce) if policy == "anchor" else queued
            send(peer, [nonce, used, action])
            returned, ok = receive(stream)
            require(returned == nonce and type(ok) is bool)
            if policy == "anchor" and ok:
                require(binding.pop(returned) == used)
            yield nonce, position, queued, used, action, ok


def deliver(p, mode, sequence, order, policy, phase):
    require(mode in MODES and sequence in SEQUENCES and order in ORDERS)
    require(policy in POLICIES and phase in ("start", "retry"))
    with ExitStack() as stack:
        peers, clients = {}, []
        for left in LEFTS:
            tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            clients.append(stack.enter_context(tx))
            peers[left] = stack.enter_context(rx)
            rx.settimeout(15)
        fds = [x.fileno() for x in clients]
        args = [
            sys.executable,
            "-m",
            "evaluation.causal_multiplex_study",
            "emit",
            p / (phase + ".jsonl"),
            mode,
            sequence,
            policy,
            *map(str, fds),
        ]
        observations = []
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, pass_fds=fds) as child:
            for client in clients:
                client.close()
            for left, peer in peers.items():
                for record in exchange(peer, mode, order, policy):
                    observations.append((left, *record))
        require(child.returncode == 0)
    slots = {a: i for i, a in JOBS.items()}
    for left, nonce, position, queued, used, action, ok in observations:
        if ok:
            gate.observe(p, nonce, action)
        result = gate.execute(p, gate.Delivery(action, nonce, left))
        yield (
            left,
            position,
            queued,
            used,
            slots[action],
            sha256(encode(action).encode()).hexdigest(),
            nonce,
            int(ok),
            result,
        )


def run(root, phase):
    require(phase in ("start", "review", "retry", "final"))
    writing = phase in ("start", "retry")
    fields = (
        "left arrival queued used target payload attempt accepted result"
        if writing
        else "target result"
    )
    with (root / (phase + ".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "sequence", "order", "policy", *fields.split()])
        count = 0
        for case in product(MODES, SEQUENCES, ORDERS, POLICIES):
            mode, sequence, order, policy = case
            p = root / "_".join(case)
            if phase == "start":
                gate.provision(p, JOBS.values(), {a.parent for a in JOBS.values()})
            if writing:
                if phase == "retry":
                    mode, order = "clean", "forward"
                data = deliver(p, mode, sequence, order, policy, phase)
            else:
                data = ((i, gate.settle(p, a)) for i, a in JOBS.items())
            for row in data:
                w.writerow([*case, *row])
                count += 1
            f.flush()
    require(count == (2880 if writing else 4800))
    print(phase, count, "records over 200 settings, 12 pairs per setting")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "review", "retry", "final", "emit"))
    parser.add_argument("path", type=Path)
    parser.add_argument("params", nargs="*")
    args = parser.parse_args()
    if args.phase == "emit":
        mode, sequence, policy, *numbers = args.params
        emit(args.path, mode, sequence, policy, list(map(int, numbers)))
    else:
        require(not args.params)
        run(args.path, args.phase)
