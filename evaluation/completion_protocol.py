"""Disposable two-site research adapter. No production interface or credentials."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

ROUTES = ("stable", "before", "between", "lost", "return", "open_return")
ORDERS = ("first", "successor", "pending", "retry")
POLICIES = ("local", "route", "writer", "fenced")
CUTS = ("entry", "reserved", "effect", "receipt", "transfer", "checkpoint")
FAULTS = ("intact", "prefix", "refill", "holder", "rollback", "conflict")


def digest(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("protocol invariant failed")


def connection(path):
    db = sqlite3.connect(path, timeout=0, isolation_level=None)
    db.execute("pragma synchronous=FULL")
    db.execute("pragma wal_autocheckpoint=0")
    return db


class Bank:
    """Physical key is (parent, edge); separate sites and a decision file."""

    def __init__(self, root, parent, origin):
        self.parent = parent
        self.path = Path(root)
        self.dbs = {}
        self.log = []
        for site in ("a", "b", "head"):
            db = connection(self.path / site)
            self.dbs[site] = db
            db.execute("pragma journal_mode=wal")
            db.executescript("""
            BEGIN;
            CREATE TABLE items(parent,edge,attempt,beneficiary,PRIMARY KEY(parent,edge));
            CREATE TABLE receipts(parent,edge,attempt,beneficiary,PRIMARY KEY(parent,edge));
            CREATE TABLE decisions(edge PRIMARY KEY,site,attempt,state);
            CREATE TABLE config(owner,active,epoch);
            COMMIT;
            """)
        self.head.execute("insert into config values(?,1,1)", (origin,))

    @property
    def head(self):
        return self.dbs["head"]

    def close(self):
        for db in self.dbs.values():
            db.close()

    def state(self):
        return self.head.execute("select * from config").fetchone()

    def move(self, site):
        if self.state()[0] != site:
            self.head.execute("update config set owner=?,epoch=epoch+1", (site,))
            self.log.append(["move", site])

    def cancel(self):
        self.head.execute("update config set active=0,epoch=epoch+1")
        self.log.append(["cancel"])

    def lock_probe(self, site, other):
        # Two live connections try to become writers while the first holds the file.
        db = self.dbs[site]
        db.execute("begin immediate")
        try:
            with closing(connection(self.path / other)) as peer:
                try:
                    peer.execute("begin immediate")
                except sqlite3.OperationalError as error:
                    require(error.sqlite_errorcode == sqlite3.SQLITE_BUSY)
                    return "busy"
                peer.rollback()
                return "entered"
        finally:
            db.rollback()

    def lookup(self, site, edge, table="items"):
        return (
            self.dbs[site]
            .execute(
                f"select attempt,beneficiary from {table} where parent=? and edge=?",
                (self.parent, edge),
            )
            .fetchone()
        )

    def decision(self, edge):
        return self.head.execute(
            "select site,attempt,state from decisions where edge=?", (edge,)
        ).fetchone()

    def mark(self, edge, site, attempt, state):
        self.head.execute(
            "insert or replace into decisions values(?,?,?,?)",
            (edge, site, attempt, state),
        )
        self.log.append(["decision", edge, site, attempt, state])

    def reserve(self, edge, site, attempt):
        self.head.execute("begin immediate")
        try:
            decision = self.decision(edge)
            owner, active, _ = self.state()
            if owner != site or not active:
                return False
            if decision:
                return decision == (site, attempt, "reserved")
            self.mark(edge, site, attempt, "reserved")
            return True
        finally:
            self.head.commit()

    def effect(self, site, edge, attempt, beneficiary):
        owner, active, epoch = self.state()
        db = self.dbs[site]
        changed = db.execute(
            "insert or ignore into items values(?,?,?,?)",
            (self.parent, edge, attempt, beneficiary),
        ).rowcount
        if changed:
            self.log.append(
                ["effect", edge, site, attempt, beneficiary, owner, active, epoch]
            )
        return changed

    def receipt(self, site, edge):
        db = self.dbs[site]
        db.execute(
            "insert or ignore into receipts select * from items where parent=? and edge=?",
            (self.parent, edge),
        )
        self.log.append(["receipt", edge, site, *self.lookup(site, edge, "receipts")])

    def transfer(self, edge, site, attempt):
        # Participating writers also need this lock through the effect commit.
        self.head.execute("begin immediate")
        try:
            decision = self.decision(edge)
            if not decision or decision[2] != "reserved" or self.state()[0] != site:
                return False
            if any(self.lookup(s, edge) for s in "ab"):
                return False
            self.mark(edge, site, attempt, "reserved")
            self.log.append(["retired", edge, *decision[:2]])
            return True
        finally:
            self.head.commit()

    def publish(
        self, policy, site, edge, attempt, beneficiary, valid=True, release=True
    ):
        """The controller supplies the original branch and the preflight result."""
        guarded = policy == "fenced"
        self.log.append(["try", edge, site, attempt, beneficiary, valid, release])
        if not valid or not release:
            return False
        if guarded:
            if beneficiary != edge:
                return False
            if not self.reserve(edge, site, attempt):
                return False
            self.head.execute("begin immediate")
        try:
            owner, active, _ = self.state()
            if guarded and (
                not active
                or owner != site
                or self.decision(edge) != (site, attempt, "reserved")
            ):
                return False
            posted = self.effect(site, edge, attempt, beneficiary)
            if posted:
                self.receipt(site, edge)
                if guarded:
                    self.mark(edge, site, attempt, "spent")
            return bool(posted)
        finally:
            if guarded:
                self.head.commit()

    def snapshot(self, edge):
        return dict(
            head=self.decision(edge),
            config=self.state(),
            sites={
                s: [self.lookup(s, edge), self.lookup(s, edge, "receipts")]
                for s in "ab"
            },
        )

    def sibling(self):
        site = self.state()[0]
        require(
            self.effect(site, "other", "s", "other") == 1
            and not self.effect(site, "other", "s", "other")
        )
        self.receipt(site, "other")
        require(self.lookup(site, "other") == ("s", "other"))

    def history(self):
        return list(self.log)


def credit(view, edge, policy):
    """Grade only offered durable records. No oracle or schedule input."""
    owner = view["config"][0]
    found = []
    for site, (row, receipt) in view["sites"].items():
        if row and row == receipt and row[1] == edge:
            if policy == "fenced" and (
                site != owner or view["head"] != (site, row[0], "spent")
            ):
                continue
            found.append([site, row[0]])
    return found


def movement(bank, route, condition, order, policy, layout):
    first = bank.state()[0]
    second = "b" if first == "a" else "a"
    edge = "primary"
    # Exercise an empty store, a sibling edge, or the same edge under another parent.
    if layout // 2:
        parent, branch = (
            (bank.parent, "existing") if layout // 2 == 1 else ("separate", edge)
        )
        bank.dbs[first].execute(
            "insert into items values(?,?,?,?)", (parent, branch, "fixture", branch)
        )
    if route in ("before", "open_return"):
        bank.move(second)
    if route == "open_return":
        bank.move(first)
    if condition == "withdrawn":
        bank.cancel()
    initial = bank.state()
    sequence = (
        [second, first]
        if order == "successor" or (order == "pending" and layout % 2)
        else [first, second]
    )
    probe = None
    if order == "pending":
        probe = (
            bank.lock_probe("head", "head")
            if policy == "fenced"
            else bank.lock_probe(*sequence)
        )
    allowed = bool(initial[1])
    # Preflight can become stale. The pause is after a real reservation on the
    # first writer in the candidate. Cancellation order crosses fixture layouts.
    if policy == "fenced" and allowed:
        bank.reserve(edge, sequence[0], sequence[0] + "0")
    if route in ("between", "return"):
        bank.move(second)
    if condition == "race" and layout % 2 == 0:
        bank.cancel()
    held = []
    receipts = []

    def attempt(site, attempt, verified):
        if policy == "fenced" and site == bank.state()[0]:
            d = bank.decision(edge)
            if d and d[0] != site and d[2] == "reserved":
                bank.transfer(edge, site, attempt)
        accept = verified[1] and (policy != "route" or verified[0] == site)
        if bank.publish(policy, site, edge, attempt, edge, bool(accept)):
            if policy == "writer":
                # Retain a fresh physical observation on the actual file.
                with closing(connection(bank.path / site)) as read:
                    row = read.execute(
                        "select attempt,beneficiary from items where parent=? and edge=?",
                        (bank.parent, edge),
                    ).fetchone()
                    require(row == (attempt, edge))
                    held.append([site, *row])
            return True
        return False

    for i, site in enumerate(sequence):
        token = site + "0"
        if i == 0:
            bank.log.append(["preflight", *initial])
        posted = attempt(
            site, token, initial if i == 0 or order == "pending" else bank.state()
        )
        if i == 0:
            if route == "lost":
                bank.move(second)
            if route == "return":
                bank.move(first)
            if condition == "race" and layout % 2:
                bank.cancel()
            if order == "retry" or route == "lost":
                bank.log.append(["no_reply", site, posted])
                attempt(site, token, bank.state())
        receipts.extend(credit(bank.snapshot(edge), edge, policy))
    if not bank.lookup(bank.state()[0], edge):
        site = bank.state()[0]
        attempt(site, site + "0", bank.state())
    if condition == "fanout":
        bank.publish(policy, bank.state()[0], "notification", "n", "notification")
    bank.sibling()
    view = bank.snapshot(edge)
    receipts.extend(credit(view, edge, policy))
    return dict(
        probe=probe,
        view=view,
        writer_reads=held,
        credits=sorted(set(map(tuple, receipts))),
        fanout=bank.snapshot("notification"),
    )


def damage(bank, fault, layout):
    if fault == "rollback":
        # Restore all logical decision, spend and receipt heads, including the fence.
        for name, db in bank.dbs.items():
            if layout == 0:
                with closing(connection(bank.path / ("base_" + name))) as image:
                    image.backup(db)
            elif layout == 1:
                db.executescript(
                    "begin; delete from items; delete from receipts; delete from decisions; commit;"
                )
            else:
                db.execute("delete from items where parent=?", (bank.parent,))
                db.execute("delete from receipts where parent=?", (bank.parent,))
                db.execute("delete from decisions where edge='primary'")
        bank.head.execute(
            "update config set owner=?,active=1,epoch=1", ("ab"[layout % 2],)
        )
    if fault in ("prefix", "refill"):
        for site in "ab":
            db = bank.dbs[site]
            db.execute("delete from receipts where edge='primary'")
            if fault == "refill" and bank.lookup(site, "primary"):
                db.execute(
                    "insert into receipts values(?,?,?,?)",
                    (bank.parent, "primary", "old", "primary"),
                )
    if fault == "conflict":
        bank.head.execute(
            "insert or replace into decisions values('primary',?,'other','spent')",
            (bank.state()[0],),
        )
    if fault == "holder":
        bank.head.execute("delete from decisions")
    bank.log.append(["interrupted"])


def reconcile(view):
    """Return a decision from surviving evidence only."""
    d = view["head"]
    present = [(s, row, ack) for s, (row, ack) in view["sites"].items() if row or ack]
    if not present:
        return "unknown" if d else "unused"
    if len(present) != 1:
        return "conflict"
    s, row, ack = present[0]
    if not row or not d or d[:2] != (s, row[0]) or (ack and row != ack):
        return "unknown"
    if ack and d[2] == "spent":
        return "confirmed"
    return "repair"


def recovery(bank, cut, fault, prior_spend, policy, layout, checkpoint):
    edge = "primary"
    first = bank.state()[0]
    other = "b" if first == "a" else "a"
    check = None
    if layout == 0:
        for name, db in bank.dbs.items():
            with closing(connection(bank.path / ("base_" + name))) as image:
                db.backup(image)
    if prior_spend:
        bank.publish("fenced", first, edge, "prior", edge)
    if cut != "entry" and not prior_spend:
        bank.reserve(edge, first, "current")
    if cut in ("effect", "receipt", "checkpoint") and not prior_spend:
        bank.effect(first, edge, "current", edge)
        if cut != "effect":
            bank.receipt(first, edge)
            bank.mark(edge, first, "current", "spent")
    if cut == "transfer":
        bank.move(other)
        bank.transfer(edge, other, "next")
    if cut == "checkpoint":
        check = list(
            bank.dbs[first]
            .execute("pragma wal_checkpoint(" + checkpoint + ")")
            .fetchone()
        )
        bank.dbs[first].execute("create table refill(id)")
    cut_view = bank.snapshot(edge)
    damage(bank, fault, layout)
    # Recovery is performed through reopened connections.
    for name, db in bank.dbs.items():
        db.close()
        bank.dbs[name] = connection(bank.path / name)
    view = bank.snapshot(edge)
    before = reconcile(view)
    site = bank.state()[0]
    if policy == "local":
        if not bank.lookup(site, edge):
            bank.publish(policy, site, edge, "retry", edge)
        elif not bank.lookup(site, edge, "receipts"):
            bank.receipt(site, edge)
    elif before == "repair":
        old, attempt, _ = view["head"]
        bank.receipt(old, edge)
        bank.mark(edge, old, attempt, "spent")
    elif before == "unused":
        bank.publish(policy, site, edge, "retry", edge)
    elif before == "unknown" and view["head"] and view["head"][2] == "reserved":
        if bank.transfer(edge, site, "retry"):
            bank.publish(policy, site, edge, "retry", edge)
    bank.sibling()
    final = bank.snapshot(edge)
    return dict(
        checkpoint_result=check,
        cut_view=cut_view,
        observed=view,
        visible_digest=digest(view),
        before=before,
        after=reconcile(final),
        view=final,
        credits=credit(final, edge, policy),
        skipped=bool(prior_spend and cut != "entry"),
    )


def run_one(spec):
    with (
        TemporaryDirectory() as d,
        closing(Bank(d, spec["id"], "ab"[spec["layout"] % 2])) as bank,
    ):
        fields = {k: v for k, v in spec.items() if k not in ("id", "matrix")}
        if spec["matrix"] == "A":
            out = movement(bank, **fields)
        elif spec["matrix"] == "B":
            out = recovery(bank, **fields)
        else:
            raise ValueError(spec)
        return dict(spec=spec, result=out, oracle=bank.history())
