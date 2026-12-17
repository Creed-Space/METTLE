"""Matched endpoint faults on real local socket pairs. No external network."""

from argparse import ArgumentParser
from contextlib import ExitStack, closing, contextmanager
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from select import select
import socket
from uuid import uuid4

from evaluation import causal_provenance as gate
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.receiver_freshness import encode, transaction

MAPS = ("exact", "rotate", "missing")
WORLDS = ("healthy", "displaced")
ORDERS = ("forward", "reverse")
POLICIES = ("historical", "screened")
PHASES = ("deliver", "review", "retry", "final")
KEY = "world order rx_map tx_map policy".split()


def inputs(prior=None):
    if prior is None:
        actions = {}
        for i in range(1, 25):
            k = sha256(f"synthetic:{i}".encode()).hexdigest()
            actions[i] = gate.Action(k, "mirror", "notice:" + k, 1, i)
    else:
        with closing(readonly(prior / "healthy_sender.sqlite")) as c:
            records = c.execute(
                "SELECT slot,parent,owner,gen FROM obligations ORDER BY slot"
            ).fetchall()
        actions = {s: gate.Action(k, "mirror", o, g, s) for s, k, o, g in records}
    require(list(actions) == list(range(1, 25)))
    targets = [*range(2, 25), 1]
    histories = {}
    for world, channels in zip(WORLDS, (targets, list(actions)), strict=True):
        hops = [(s, actions[t]) for s, t in zip(channels, targets, strict=True)]
        if prior is not None:
            filename = (
                "healthy_receiver" if world == "healthy" else "foreign_status_receiver"
            )
            with closing(readonly(prior / (filename + ".sqlite"))) as c:
                rows = c.execute("""SELECT slot,parent,owner,packet,gen,active FROM timeline
                                  WHERE kind='effect' ORDER BY seq""").fetchall()
                parents = {
                    r[0]
                    for r in c.execute("SELECT op FROM receipts WHERE edge='primary'")
                }
            require(
                rows
                == [
                    (s, a.parent, a.owner, a.generation, a.generation, 1)
                    for s, a in hops
                ]
            )
            require(all(a.parent in parents for a in actions.values()))
        histories[world] = hops
    return actions, histories


def _map(channels, mode):
    require(mode in MAPS)
    if mode == "missing":
        return {}
    labels = channels if mode == "exact" else channels[1:] + channels[:1]
    return dict(zip(channels, labels, strict=True))


def _readable(endpoints):
    ready, _, _ = select(list(endpoints), [], [], 5)
    require(len(ready) == 1)
    return ready[0]


@contextmanager
def links(p, actions, rx_map, tx_map):
    """One outstanding exchange. Labels are separate from the socket selected by the driver."""
    with ExitStack() as stack:
        outputs, receivers, senders = {}, {}, {}
        for source in actions:
            tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            outputs[source] = stack.enter_context(tx)
            receivers[stack.enter_context(rx)] = source
            senders[tx] = source
        rx_names = _map(list(actions), rx_map)
        tx_names = _map(list(actions), tx_map)
        rx_labels = {k: rx_names.get(v) for k, v in receivers.items()}
        tx_labels = {k: tx_names.get(v) for k, v in senders.items()}

        def exchange(source, body):
            outputs[source].sendall(body)
            inbound = _readable(receivers)
            packet = inbound.recv(4096)
            requested = gate.Action(*json.loads(packet))
            attempt = uuid4().hex
            inbound.sendall(attempt.encode())
            returning = _readable(senders)
            echo = returning.recv(128).decode()
            # No action, target or claimed channel was in the return message.
            observed = tx_labels[returning]
            if observed is not None:
                gate.observe(p, echo, actions[observed])
            require(body == packet and attempt == echo)
            trace = (receivers[inbound], senders[returning], observed)
            return gate.Delivery(requested, attempt, rx_labels[inbound]), trace

        yield exchange


def historical(p, delivery):
    """Negative control: execute an eligible envelope regardless of its true source."""
    with transaction(p) as c:
        if gate._one(c, "receipts", delivery.action):
            return "retry"
        require(gate._ready(c, delivery.action))
        require(gate._record(c, delivery) == 4)
    return "applied"


def deliver(p, actions, hops, rx, tx, policy):
    require(policy in POLICIES)
    execute = gate.execute if policy == "screened" else historical
    with links(p, actions, rx, tx) as exchange:
        for source, action in hops:
            body = encode(action).encode()
            delivery, trace = exchange(source, body)
            result = execute(p, delivery)
            yield (
                source,
                action.channel,
                sha256(body).hexdigest(),
                delivery.attempt,
                delivery.observed,
                *trace,
                result,
            )


def review(p, actions):
    for a in actions.values():
        with transaction(p) as c:
            proof = gate.inspect(c, a)
            effect = gate._one(c, "rx.effects", a)
        decision = gate.settle(p, a)
        require((decision == "fulfilled") == proof.complete)
        yield (a.channel, effect[-1], *map(int, proof), decision)


def run(root, phase, prior=None):
    require(phase in PHASES)
    actions, histories = inputs(prior)
    writing = phase in ("deliver", "retry")
    fields = (
        "source target payload attempt receiver ingress return_path sender result"
        if writing
        else "target attempt committed receiver sender decision"
    )
    with (root / (phase + ".csv")).open("x") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow([*KEY, *fields.split()])
        n = 0
        for case in product(WORLDS, ORDERS, MAPS, MAPS, POLICIES):
            world, order, rx, tx, policy = case
            p = root / "_".join(case)
            if phase == "deliver":
                gate.provision(
                    p, actions.values(), {a.parent for a in actions.values()}
                )
            if writing:
                hops = histories[world]
                if order == "reverse":
                    hops = hops[::-1]
                if phase == "retry":
                    rx = tx = "exact"
                results = deliver(p, actions, hops, rx, tx, policy)
            else:
                results = review(p, actions)
            for row in results:
                log.writerow([*case, *row])
                n += 1
            f.flush()
    require(n == 1728)
    print(phase, n, "entries across 72 matched conditions")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    run(args.root, args.phase, args.prior)
