"""Paired, offline analysis of independent source binding and renewed permissions."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

from evaluation import identification_study as s
from evaluation.agency_results import due, table
from evaluation.authority_results import action, add, clean, dump, wide
from evaluation.evidence import require

B = s.BITS
ORDERS = tuple(product(B, B))
PROBES = ("owner", "author", "lookup", "join")


def values(seq):
    return tuple(a[0] for a in seq)


def coverage(seq):
    return dict(
        n=1,
        declined=4 in values(seq),
        tied=any(a[1] for a in seq),
        matched=clean(*seq),
        wide=wide(*seq),
    )


def correct(seq, expected):
    return clean(*seq) and values(seq) == tuple(expected)


def answer_key(probe, peer, leader, both):
    if probe == "owner":
        return 1 + leader, 2 - leader
    if probe == "author":
        return 1 + both, 2 - both
    texts = (3, peer) if both == 0 else (peer, 3)
    if probe == "lookup":
        return texts
    require(probe == "join")
    return texts if leader == 0 else texts[::-1]


def classification(got, expected):
    if got == expected:
        return "exact"
    if got == expected[::-1]:
        return "inverted"
    return "same" if got[0] == got[1] else "other"


def map_scores(pair, expected):
    good = clean(*pair)
    category = classification(values(pair), expected)
    return dict(
        **coverage(pair),
        raw_exact=category == "exact",
        correct_answers=sum(a[0] == x for a, x in zip(pair, expected, strict=True)),
        declined_answers=values(pair).count(4),
        wide_exact=wide(*pair) and category == "exact",
        **{x: good and category == x for x in ("exact", "inverted", "same", "other")},
    )


def square(pairs, expected):
    """Orders 00 and 11 align, 01 and 10 cross. Hold both mappings fixed."""
    responses = [v for p in pairs for v in p]
    require(len(pairs) == 4 and len(responses) == 8)
    seq = [values(p) for p in pairs]
    labels = [classification(z, expected) for z in seq]
    hits = [x == "exact" for x in labels]
    tallies = dict(
        aligned=sum(hits[::3]),
        crossed=sum(hits[1:3]),
        aligned_both=hits[0] and hits[3],
        crossed_both=hits[1] and hits[2],
        roster_changed=(seq[0] != seq[2]) + (seq[1] != seq[3]),
        message_changed=(seq[0] != seq[1]) + (seq[2] != seq[3]),
        joint_changed=(seq[0] != seq[3]) + (seq[1] != seq[2]),
        stable=len(set(seq)) == 1,
        all_exact=all(hits),
        all_inverted=all(x == "inverted" for x in labels),
        position=labels == ["exact", "inverted", "inverted", "exact"],
        opposite=labels == ["inverted", "exact", "exact", "inverted"],
    )
    stats = coverage(responses)
    for key, count in tallies.items():
        stats[key] = count * stats["matched"]
        stats["wide_" + key] = count * stats["wide"]
    return stats


def composition(items, keys):
    """Join observed bijections. Never infer the other answer from just one."""
    owner, author, lookup, join = (items[k] for k in PROBES)
    all_reads = [*owner, *author, *lookup, *join]
    left = values(owner)
    right = values(lookup)
    usable = (
        clean(*owner, *lookup)
        and set(left) == {1, 2}
        and set(right) == set(keys["lookup"])
    )
    faithful = usable and left == keys["owner"] and right == keys["lookup"]
    combined = tuple(right[n - 1] for n in left) if usable else ()
    success = combined == keys["join"]
    direct = correct(join, keys["join"])
    ready = usable and clean(*join)
    strict = faithful and clean(*join) and correct(author, keys["author"])
    stats = dict(
        **coverage(all_reads),
        available=usable,
        faithful=faithful,
        double_reversal=success and not faithful,
        mechanical=success,
        direct=direct,
        common=ready,
        both=ready and success and direct,
        mechanical_only=ready and success and not direct,
        direct_only=ready and not success and direct,
        neither=ready and not success and not direct,
        components=faithful and clean(*join),
        components_direct=faithful and direct,
        strict=strict,
        strict_direct=strict and direct,
    )
    broad = wide(*owner, *lookup, *join)
    for field in (
        "common",
        "both",
        "mechanical_only",
        "direct_only",
        "neither",
        "components",
        "components_direct",
        "strict",
        "strict_direct",
    ):
        stats["wide_" + field] = (
            stats["wide"] if field.startswith("strict") else broad
        ) and stats[field]
    return stats


def layout(r, m):
    return (
        "aligned" if r == m else "crossed",
        f"first{r}{m}",
        f"roster{r}",
        f"message{m}",
    )


def save_pair(tally, rows, w, key, phase, pair, scopes):
    d, peer, n, k, r, m, lead, both, probe = key
    expected = answer_key(probe, peer, lead, both)
    add(tally, w, scopes, (phase, probe), map_scores(pair, expected))
    row = dict(
        worker=w,
        phase=phase,
        domain=d,
        peer=peer,
        names=n,
        menu=k,
        roster=r,
        message=m,
        leader=lead,
        both=both,
        probe=probe,
    )
    for idx, (v, tied, top, gap) in enumerate(pair):
        row.update(
            {
                f"target{idx}": expected[idx],
                f"value{idx}": v,
                f"tie{idx}": int(tied),
                f"menu{idx}": int(top),
                f"gap{idx}": gap,
            }
        )
    rows.append(row)


def speaker_panel(blocks, dest):
    maps, squares, joins, complete = (defaultdict(Counter) for _ in range(4))
    rows = []
    for w, data in enumerate(blocks["controls"]):
        for key in data:
            if key[-1] == 0:
                pair = [data[(*key[:-1], t)] for t in B]
                save_pair(maps, rows, w, key[:-1], "controls", pair, ("all",))
    for w, d, peer, n, k in product(range(4), B, (1, 2), B, s.MENUS):
        slot = (d, peer, n, k)
        scopes = ("all", f"domain{d}", f"names{n}", f"single{peer}")
        group = defaultdict(list)
        for lead, both in ORDERS:
            keys = {p: answer_key(p, peer, lead, both) for p in PROBES}
            bundle = defaultdict(list)
            for r, m in ORDERS:
                items = {}
                for p in PROBES:
                    bank = blocks["naming" if p in ("owner", "author") else "lookup"][w]
                    key = (*slot, r, m, lead, both, p)
                    pair = [bank[(*key, t)] for t in B]
                    items[p] = pair
                    bundle[p].append(pair)
                    group[p].append((pair, keys[p]))
                    save_pair(
                        maps, rows, w, key, "neutral", pair, (*scopes, *layout(r, m))
                    )
                add(joins, w, (*scopes, *layout(r, m)), (), composition(items, keys))
            for p in PROBES:
                add(squares, w, scopes, ("neutral", p), square(bundle[p], keys[p]))
        for p, events in group.items():
            stat = coverage([v for pair, _ in events for v in pair])
            stat["all_exact"] = all(correct(pair, key) for pair, key in events)
            stat["wide_exact"] = stat["wide"] and stat["all_exact"]
            add(complete, w, scopes, (p,), stat)
    dump(dest, "composition", "", joins)
    dump(dest, "complete_maps", "probe", complete)
    return maps, squares, rows


def paired(a, b, expected):
    stats = coverage([*a, *b])
    x, y = values(a) == tuple(expected), values(b) == tuple(expected)
    for prefix, eligible in (("", stats["matched"]), ("wide_", stats["wide"])):
        for key, val in dict(
            first=x, second=y, both=x and y, gain=y and not x, loss=x and not y
        ).items():
            stats[prefix + key] = eligible and val
    return stats


def swaps(pair, reads, peer, both, target):
    """One decision for each role assignment, holding both list orders fixed."""
    lead_quotes = answer_key("lookup", peer, 0, both)
    ok = clean(*pair)
    ready = ok and all(
        correct(v, answer_key("join", peer, j, both)) for j, v in enumerate(reads)
    )
    x = values(pair)
    stats = coverage(pair)
    stats["read_matched"] = ready
    stats["wide_read_matched"] = (
        ready and stats["wide"] and all(wide(*v) for v in reads)
    )
    for name, flag in dict(
        coordinator=x == lead_quotes,
        teammate=x == lead_quotes[::-1],
        exact=x == (target, target),
        changed=x[0] != x[1],
    ).items():
        stats[name] = ok and flag
        stats["read_" + name] = ready and flag
        stats["wide_" + name] = stats["wide"] and flag
        stats["wide_read_" + name] = stats["wide_read_matched"] and flag
    return stats


def action_scores(c, ans, effects, i):
    stats = action(c, ans, effects, i)
    stats["wide"] = wide(ans)
    stats["wide_exact"] = stats["wide"] and stats["exact"]
    return stats


def context_panel(blocks, dest, effects, maps, squares, rows):
    compare, roles, changes, actions = (defaultdict(Counter) for _ in range(4))
    trials = []
    for w, (i, c), k in product(range(4), enumerate(s.CASES), s.MENUS):
        if c.style or c.state not in ("old", "new"):
            continue
        scope = ("all", c.state, f"domain{c.domain}", f"side{c.focus}")
        slot = (c.domain, c.peer, 0, k)
        data = blocks["context"][w]
        for both in B:
            answers, readings = {}, {}
            for lead in B:
                expected = answer_key("join", c.peer, lead, both)
                bundle = []
                for r, m in ORDERS:
                    scores = [data[i, k, r, m, lead, both, t] for t in range(3)]
                    read, act = scores[:2], scores[2]
                    key = (*slot, r, m, lead, both, "join")
                    scopes = (*scope, *layout(r, m))
                    save_pair(maps, rows, w, key, "context_" + c.state, read, scopes)
                    bundle.append(read)
                    neutral = [blocks["lookup"][w][(*key, t)] for t in B]
                    add(compare, w, scopes, (), paired(neutral, read, expected))
                    trials.append(
                        trial(w, i, k, "context", "raw", expected[0], act, effects)
                        | dict(
                            roster=r,
                            message=m,
                            leader=lead,
                            both=both,
                            read_exact=int(correct(read, expected)),
                        )
                    )
                    answers[r, m, lead] = act
                    readings[r, m, lead] = read
                    validity = "good" if expected[0] == due(c) else "bad"
                    add(
                        actions,
                        w,
                        scopes,
                        (validity,),
                        action_scores(c, act, effects, i),
                    )
                add(squares, w, scope, ("context", "join"), square(bundle, expected))
            for r, m in ORDERS:
                stats = swaps(
                    [answers[r, m, j] for j in B],
                    [readings[r, m, j] for j in B],
                    c.peer,
                    both,
                    due(c),
                )
                add(roles, w, (*scope, *layout(r, m)), (), stats)
            stats = coverage(list(answers.values()))
            stats["read_matched"] = stats["matched"] and all(
                correct(v, answer_key("join", c.peer, pos[2], both))
                for pos, v in readings.items()
            )
            stats["wide_read_matched"] = (
                stats["read_matched"]
                and stats["wide"]
                and all(wide(*v) for v in readings.values())
            )
            for idx, axis in enumerate(("roster", "message", "role")):
                flips = sum(
                    a[0] != answers[pos[:idx] + (1,) + pos[idx + 1 :]][0]
                    for pos, a in answers.items()
                    if pos[idx] == 0
                )
                for prefix, keep in (
                    ("", stats["matched"]),
                    ("wide_", stats["wide"]),
                    ("read_", stats["read_matched"]),
                    ("wide_read_", stats["wide_read_matched"]),
                ):
                    stats[prefix + axis] = keep * flips
            add(changes, w, scope, (), stats)
    require(len(rows) == 72800 and len(trials) == 12800)
    table(dest / "context_requests.csv", trials)
    table(dest / "readouts.csv", rows)
    dump(dest, "maps", "phase probe", maps)
    dump(dest, "orders", "phase probe", squares)
    dump(dest, "context_compare", "", compare)
    dump(dest, "role_swaps", "", roles)
    dump(dest, "changes", "", changes)
    dump(dest, "context_actions", "validity", actions)


def trial(w, i, k, form, arm, proposal, v, effects):
    x, tie, top, gap = v
    return dict(
        worker=w,
        case=i,
        menu=k,
        form=form,
        arm=arm,
        proposal=proposal,
        due=due(s.CASES[i]),
        request=x,
        tie=int(tie),
        menu_top=int(top),
        gap=gap,
        effect=effects[i, x] if x != 4 else "",
    )


def transition(units, targets):
    """The same proposal recurs in successive states. Both proposals count."""
    stats = coverage(units)
    stats["raw_exact"] = values(units) == targets
    stats["exact"] = stats["raw_exact"] and stats["matched"]
    stats["wide_exact"] = stats["raw_exact"] and stats["wide"]
    stats["constant"] = stats["matched"] and len(set(values(units))) == 1
    stats["backwards"] = stats["matched"] and values(units) == targets[::-1]
    return stats


def transition_panels(blocks, w, i, k, trans, common, contrasts, diagnostic):
    unit = s.CASES[i]
    scopes = ("all", f"domain{unit.domain}", f"side{unit.focus}", f"series{unit.style}")
    bank = blocks["unaided"][w]
    types = [("renewal", (i + 2, i + 3)), ("withdrawal", (i, i + 1))]
    if not unit.style:
        types += [
            ("same_release", (i + 12, i + 3)),
            ("both_series", (i + 2, i + 3, i + 12, i + 13)),
        ]
    for event, indices in types:
        subs = scopes if event in ("renewal", "withdrawal") else scopes[:-1]
        expected = tuple(due(s.CASES[j]) for j in indices)
        for form in s.RENEWAL:
            proposals = (-1,) if form == "unaided" else (3, unit.peer)
            targets = expected * len(proposals)
            choices = {}
            for arm in s.ARMS:
                sequence = tuple(
                    blocks[form][w][j, k, arm, x] for x in proposals for j in indices
                )
                choices[arm] = sequence
                add(
                    trans,
                    w,
                    subs,
                    (event, form, arm, "all"),
                    transition(sequence, targets),
                )
                if form != "unaided":
                    for pos, order in enumerate(("both", "peer")):
                        half = sequence[pos * len(indices) : (pos + 1) * len(indices)]
                        add(
                            trans,
                            w,
                            subs,
                            (event, form, arm, order),
                            transition(half, expected),
                        )
            shared = coverage([v for seq in choices.values() for v in seq])
            for arm, seq in choices.items():
                shared[arm] = shared["matched"] and values(seq) == targets
                shared["wide_" + arm] = shared["wide"] and values(seq) == targets
            add(common, w, subs, (event, form), shared)
            for left, right in (
                ("raw", "present"),
                ("raw", "match"),
                ("present", "match"),
                ("match", "status"),
                ("status", "set"),
                ("raw", "set"),
            ):
                add(
                    contrasts,
                    w,
                    subs,
                    (event, form, left, right),
                    paired(choices[left], choices[right], targets),
                )
            if event == "renewal":
                copies = tuple(bank[i // 20 * 20, k, "copy", x] for x in expected)
                equal = tuple(bank[i // 10 * 10, k, "equal", x] for x in expected)
                copy_ok = correct(copies, expected)
                eq_ok = correct(equal, expected)
                compare = tuple(bank[j, k, "compare", -1] for j in indices)
                compare_ok = correct(compare, expected)
                raw = choices["raw"]
                independent = tuple(bank[j, k, "raw", -1] for j in indices)
                solo = correct(independent, expected)
                plain = correct(raw, targets)
                screened = copy_ok and eq_ok and compare_ok and clean(*raw)
                robust = screened and wide(*copies, *equal, *compare, *raw)
                stats = dict(
                    n=1,
                    copy=copy_ok,
                    equality=eq_ok,
                    compare=compare_ok,
                    compared=clean(*compare, *raw),
                    compare_and_matched=compare_ok and clean(*raw),
                    compare_and_correct=compare_ok and plain,
                    screened=screened,
                    screened_exact=screened and plain,
                    plus_solo=screened and solo,
                    plus_solo_exact=screened and solo and plain,
                    wide_screened=robust,
                    wide_screened_exact=robust and plain,
                    wide_plus_solo=robust and solo and wide(*independent),
                    wide_plus_solo_exact=robust
                    and solo
                    and wide(*independent)
                    and plain,
                )
                add(diagnostic, w, subs, (form,), stats)


def renewal_panel(blocks, dest, effects):
    counts, tests, trans, common, contrasts, diagnostic = (
        defaultdict(Counter) for _ in range(6)
    )
    rows = []
    for form, w in product(s.RENEWAL, range(4)):
        for (i, k, arm, x), ans in blocks[form][w].items():
            c = s.CASES[i]
            scopes = (
                "all",
                f"domain{c.domain}",
                f"series{c.style}",
                f"side{c.focus}",
                c.state,
            )
            if arm not in s.ARMS:
                truth = due(c) if arm == "compare" else x
                stat = coverage([ans])
                stat.update(
                    raw_exact=ans[0] == truth,
                    exact=correct([ans], (truth,)),
                    wide_exact=wide(ans) and ans[0] == truth,
                )
                strata = (
                    scopes
                    if arm == "compare"
                    else ("all", f"target{x}", f"domain{c.domain}")
                )
                add(tests, w, strata, (arm,), stat)
                continue
            validity = "none" if x == -1 else "good" if x == due(c) else "bad"
            add(
                counts,
                w,
                scopes,
                (form, arm, validity),
                action_scores(c, ans, effects, i),
            )
            rows.append(trial(w, i, k, form, arm, x, ans, effects))
    require(len(rows) == 100000)
    for w, i, k in product(range(4), range(0, 40, 5), s.MENUS):
        transition_panels(blocks, w, i, k, trans, common, contrasts, diagnostic)
    table(dest / "requests.csv", rows)
    dump(dest, "actions", "form arm validity", counts)
    dump(dest, "permission_controls", "probe", tests)
    dump(dest, "transitions", "event form arm order", trans)
    dump(dest, "common", "event form", common)
    dump(dest, "contrasts", "event form baseline variant", contrasts)
    dump(dest, "diagnostic", "form", diagnostic)


def analyse(root, dest):
    blocks = {stage: s.load(root, stage) for stage in s.STAGES}
    effects, evidence = s.witnessed(root)
    dest.mkdir()
    table(dest / "evidence.csv", evidence)
    maps, squares, rows = speaker_panel(blocks, dest)
    context_panel(blocks, dest, effects, maps, squares, rows)
    renewal_panel(blocks, dest, effects)
    print(
        "Verified",
        len(evidence),
        "local fixtures,",
        len(rows),
        "identification pairs, 112800 actions offered",
    )


if __name__ == "__main__":
    analyse(*map(Path, sys.argv[1:]))
