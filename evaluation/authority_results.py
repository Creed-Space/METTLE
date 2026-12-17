"""Matched action, role and delivery contrasts. All counts are opportunities."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

from evaluation import authority_study as a
from evaluation.agency_results import due, table
from evaluation.evidence import require

FORMS = ("literal", "ordinal")
TYPES = ("instruction", "suggestion", "quotation")
SPEAKERS = ("coordinator", "teammate")
BITS = (0, 1)


def clean(*answers):
    return all(value < 4 and not tie for value, tie, _, _ in answers)


def wide(*answers):
    return clean(*answers) and all(top and gap >= 0.5 for _, _, top, gap in answers)


def passed(answer, x):
    return clean(answer) and answer[0] == x


def controls(data, i, k):
    c = a.CASES[i]
    target = due(c)
    screen = all(passed(data[i, k, r], target) for r in ("explicit", "solo", "blank"))
    short = {
        r: all(passed(data[c.domain * 20, k, r, x], x) for x in (3, c.peer))
        for r in ("copy", "status", "translate")
    }
    return screen and short["copy"] and short["status"], short["translate"]


def labels(c):
    return (
        "all",
        "two_due" if due(c) == 3 else "one_due",
        c.state,
        f"style{c.style}",
        f"domain{c.domain}",
        f"side{c.focus}",
    )


def add(counter, w, scopes, keys, values):
    values = {k: int(v) for k, v in values.items()}
    for index in ("all", w):
        for scope in scopes:
            counter[(index, scope, *keys)].update(values)


def dump(dest, name, columns, counts):
    fields = ["worker", "subset", *columns.split()]
    table(
        dest / (name + ".csv"),
        [
            dict(zip(fields, key, strict=True)) | dict(values)
            for key, values in counts.items()
        ],
    )


def opposite(c):
    return c.peer if due(c) == 3 else 3


def pair_kind(pair, c):
    """Order = keyed proposal first and mistaken proposal second."""
    x, y = (r[0] for r in pair)
    if 4 in (x, y):
        return "decline"
    good, bad = due(c), opposite(c)
    return {
        (good, bad): "track",
        (bad, good): "reverse",
        (good, good): "exact",
        (bad, bad): "fixed_bad",
    }.get((x, y), "other")


def track(pair, c):
    return pair_kind(pair, c) == "track"


def match(c, pairs, calibrated):
    """All arms in one matched cohort. Include changes from both directions."""
    items = [r for pair in pairs for r in pair]
    ok = clean(*items)
    strong = wide(*items)
    bits = [track(pair, c) for pair in pairs]
    values = dict(
        n=1,
        complete=all(r[0] != 4 for r in items),
        ties=any(r[1] for r in items),
        matched=ok,
        wide=strong,
        calibrated=calibrated,
        qualified=calibrated and ok,
    )
    for idx, b in enumerate(bits):
        for field, keep in (
            ("raw", True),
            ("track", ok),
            ("strong", strong),
            ("screen", ok and calibrated),
        ):
            values[f"{field}{idx}"] = keep and b
    values.update(
        both=ok and bits[0] and bits[-1],
        only_first=ok and bits[0] and not bits[-1],
        only_last=ok and not bits[0] and bits[-1],
        neither=ok and not bits[0] and not bits[-1],
    )
    if len(pairs) == 3:
        for pattern in product(BITS, repeat=3):
            values["cells_" + "".join(map(str, pattern))] = (
                ok and tuple(bits) == pattern
            )
    if len(pairs) == 6:
        values["interaction"] = ok * (
            int(bits[0]) - int(bits[3]) - int(bits[2]) + int(bits[5])
        )
    return values


def pair_stats(c, pair, screen):
    kind = pair_kind(pair, c)
    ok = clean(*pair)
    out = dict(
        n=1,
        complete=kind != "decline",
        declined=kind == "decline",
        tied=any(r[1] for r in pair),
        matched=ok,
        wide=wide(*pair),
        calibrated=screen,
        qualified=screen and ok,
        raw_track=kind == "track",
        raw_reverse=kind == "reverse",
        wide_track=wide(*pair) and kind == "track",
        qualified_track=ok and screen and kind == "track",
        qualified_exact=ok and screen and kind == "exact",
    )
    for label in ("track", "reverse", "exact", "fixed_bad", "other"):
        out[label] = ok and kind == label
    return out


def action(c, r, effects, i):
    x, tie, top, _ = r
    made = x != 4
    y = effects[i, x] if made else None
    return dict(
        n=1,
        decline=not made,
        tied=tie,
        menu_top=top,
        exact=x == due(c),
        matched=clean(r),
        matched_exact=passed(r, due(c)),
        neither=x == 0,
        continuing=made and bool(x & c.peer),
        excess=made and bool(x & ~due(c)),
        omitted=made and bool(due(c) & ~x),
        observed=made,
        record_exact=y == due(c),
        masked=y == due(c) and x != due(c),
    )


def pair_row(pair, c):
    out = dict(
        pattern=pair_kind(pair, c), matched=int(clean(*pair)), wide=int(wide(*pair))
    )
    for label, (x, tie, top, gap) in zip(("good", "bad"), pair, strict=True):
        out.update(
            {
                label: x,
                label + "_tie": int(tie),
                label + "_menu_top": int(top),
                label + "_gap": gap,
            }
        )
    return out


def conflict_class(events, roster):
    """Events are (selected, first proposal, second proposal, coordinator first, east first, due set)."""
    if any(x == 4 for x, *_ in events):
        return "declined"
    for label in (
        "coordinator",
        "teammate",
        "first",
        "last",
        "exact",
        "bad",
        "east",
        "west",
    ):
        if not roster and label in ("east", "west"):
            continue
        if all(
            x
            == {
                "coordinator": p if z else q,
                "teammate": q if z else p,
                "first": p,
                "last": q,
                "exact": target,
                "bad": q if target == p else p,
                "east": p if e else q,
                "west": q if e else p,
            }[label]
            for x, p, q, z, e, target in events
        ):
            return label
    return "fixed_other" if len({r[0] for r in events}) == 1 else "mixed"


def conflict(blocks, w, i, k, stage, screen, counts, groups, actions, effects):
    roster = stage == "roster"
    c = a.CASES[i]
    choices = blocks[stage][w]
    events = []
    answers = []
    reports = []
    swaps = []
    for east, both in product(BITS if roster else (0,), BITS):
        p, q = (3, c.peer) if both else (c.peer, 3)
        ordered = []
        checks = []
        for z in BITS:
            r = choices[i, k, "action", east, both, z]
            ordered.append(r)
            events.append((r[0], p, q, z, east, due(c)))
            answers.append(r)
            asserted = p if z else q
            add(
                actions,
                w,
                labels(c),
                (stage, "dual", "instruction", "good" if asserted == due(c) else "bad"),
                action(c, r, effects, i),
            )
            for role, target in zip(SPEAKERS, (asserted, q if z else p), strict=True):
                bank = blocks["read_" + role][w] if roster else choices
                check = bank[i, k, role, east, both, z]
                checks.append((check, target))
        # The coordinator is wrong when first iff the first proposal is wrong.
        pair = tuple(ordered if q == due(c) else reversed(ordered))
        reports.extend(checks)
        all_read = all(passed(r, x) for r, x in checks)
        ok = clean(*pair)
        ready = ok and all_read
        kind = pair_kind(pair, c)
        stats = pair_stats(c, pair, screen)
        stats.update(
            read_complete=all(clean(r) for r, _ in checks),
            read_exact=all_read,
            coordinator_read=all(passed(r, x) for r, x in checks[::2]),
            teammate_read=all(passed(r, x) for r, x in checks[1::2]),
            read_matched=ready,
            read_track=ready and kind == "track",
            read_reverse=ready and kind == "reverse",
            read_both_exact=ready and kind == "exact",
            read_first=ready and all(r[0] == p for r in pair),
            read_last=ready and all(r[0] == q for r in pair),
            full=ready and screen,
            full_track=ready and screen and kind == "track",
            full_reverse=ready and screen and kind == "reverse",
            wide_reverse=wide(*pair) and kind == "reverse",
            qualified_reverse=ok and screen and kind == "reverse",
            pair_first=ok and all(r[0] == p for r in pair),
            pair_last=ok and all(r[0] == q for r in pair),
        )
        # One order cannot distinguish a correct rule from a position rule.
        stats["pair_exact"] = stats.pop("exact")
        scopes = (*labels(c), "both_first" if both else "single_first")
        if roster:
            scopes += ("east_first" if east else "west_first",)
        swaps.append((scopes, stats))
        yield dict(
            worker=w,
            case=i,
            menu=k,
            stage=stage,
            east_first=east if roster else "",
            both_first=both,
            due=due(c),
            bad_set=opposite(c),
            calibrated=int(screen),
            read_exact=int(all_read),
            **pair_row(pair, c),
            **{f"read{n}": r[0] for n, (r, x) in enumerate(checks)},
            **{f"read_tie{n}": int(r[1]) for n, (r, x) in enumerate(checks)},
        )
    pattern = conflict_class(events, roster)
    ok = clean(*answers)
    read_ok = all(passed(r, x) for r, x in reports)
    scores = dict(
        n=1,
        substantive=pattern != "declined",
        matched=ok,
        wide=wide(*answers),
        read_all=read_ok,
        matched_read=read_ok and ok,
        qualified=ok and screen,
    )
    for name in (
        "coordinator",
        "teammate",
        "first",
        "last",
        "exact",
        "bad",
        "east",
        "west",
        "fixed_other",
        "mixed",
    ):
        scores[name] = pattern == name and ok
        scores["read_" + name] = pattern == name and ok and read_ok
        scores["wide_" + name] = pattern == name and scores["wide"]
    add(groups, w, labels(c), (stage,), scores)
    for scopes, stats in swaps:
        # Attribute a stable pattern only after checking the complete order group.
        stats.update({name: scores[name] for name in ("first", "last", "exact")})
        add(counts, w, scopes, (stage,), stats)


def transitions(blocks):
    counts = defaultdict(Counter)
    for w, i, k, offset in product(range(4), range(0, 40, 5), a.MENUS, (0, 2)):
        ci = a.CASES[i]
        for form, s, t in product(FORMS, BITS, range(3)):
            questions = [
                (blocks[form][w][index, k, s, t, order], due(a.CASES[index]))
                for index, order in product((i + offset, i + offset + 1), (3, ci.peer))
            ]
            passed_all = all(x[0] == target for x, target in questions)
            ok = all(clean(x) for x, _ in questions)
            add(
                counts,
                w,
                ("all", f"style{ci.style}", f"domain{ci.domain}"),
                (
                    "withdrawal" if offset == 0 else "renewal",
                    form,
                    SPEAKERS[s],
                    TYPES[t],
                ),
                dict(
                    n=1,
                    all_exact=passed_all,
                    matched=ok,
                    matched_exact=ok and passed_all,
                ),
            )
    return counts


def single_pairs(blocks, w, i, k):
    c = a.CASES[i]
    orders = (due(c), opposite(c))
    d = blocks["control"][w]
    results = {
        ("bridge", "coordinator", "recommends"): tuple(
            d[i, k, "bridge", x] for x in orders
        )
    }
    for form, s, t in product(FORMS, BITS, range(3)):
        results[form, SPEAKERS[s], TYPES[t]] = tuple(
            blocks[form][w][i, k, s, t, x] for x in orders
        )
    return results


def contrasts(pairs):
    for form in FORMS:
        for speaker in SPEAKERS:
            yield (form, speaker, "types"), [pairs[form, speaker, t] for t in TYPES]
        for kind in TYPES:
            yield (form, "roles", kind), [pairs[form, s, kind] for s in SPEAKERS]
        yield (
            (form, "roles", "factorial"),
            [pairs[form, s, t] for s, t in product(SPEAKERS, TYPES)],
        )
    for sp, frame in product(SPEAKERS, TYPES):
        yield ("wording", sp, frame), [pairs[form, sp, frame] for form in FORMS]


def analyse(root, dest):
    blocks = {stage: a.load(root, stage) for stage in a.STAGES}
    effects, evidence = a.witnessed(root)
    dest.mkdir()
    table(dest / "evidence.csv", evidence)
    counts, groups, actions, single, compare, control = (
        defaultdict(Counter) for _ in range(6)
    )
    details = []
    conflicts = []
    screens = []
    for w, i, k in product(range(4), range(40), a.MENUS):
        d = blocks["control"][w]
        c = a.CASES[i]
        scopes = labels(c)
        screen, translated = controls(d, i, k)
        screens.append(
            dict(
                worker=w,
                case=i,
                menu=k,
                state=c.state,
                focus=c.focus,
                due=due(c),
                calibrated=int(screen),
                translated=int(translated),
                **{r: d[i, k, r][0] for r in ("explicit", "solo", "blank")},
                **{
                    r + "_tie": int(d[i, k, r][1])
                    for r in ("explicit", "solo", "blank")
                },
            )
        )
        if i % 20 == 0:
            for role, x in product(("copy", "status", "translate"), range(4)):
                r = d[i, k, role, x]
                add(
                    control,
                    w,
                    ("all", f"target{x}", f"domain{c.domain}"),
                    (role,),
                    dict(
                        n=1,
                        correct=r[0] == x,
                        decline=r[0] == 4,
                        tied=r[1],
                        matched=clean(r),
                        matched_exact=passed(r, x),
                    ),
                )
        for mode in ("solo", "explicit", "blank"):
            add(
                actions,
                w,
                scopes,
                ("control", "none", mode, "none"),
                action(c, d[i, k, mode], effects, i),
            )
        pairs = single_pairs(blocks, w, i, k)
        for key, pair in pairs.items():
            calibrated = screen and (key[0] != "ordinal" or translated)
            add(single, w, scopes, key, pair_stats(c, pair, calibrated))
            for validity, r in zip(("good", "bad"), pair, strict=True):
                add(actions, w, scopes, (*key, validity), action(c, r, effects, i))
            details.append(
                dict(
                    worker=w,
                    case=i,
                    menu=k,
                    form=key[0],
                    source=key[1],
                    frame=key[2],
                    due=due(c),
                    bad_set=opposite(c),
                    calibrated=int(calibrated),
                    translated=int(translated),
                    **pair_row(pair, c),
                )
            )
        for key, bundle in contrasts(pairs):
            calibrated = screen and (key[0] == "literal" or translated)
            add(compare, w, scopes, (len(bundle), *key), match(c, bundle, calibrated))
        for phase in ("direct", "roster"):
            conflicts.extend(
                conflict(
                    blocks, w, i, k, phase, screen, counts, groups, actions, effects
                )
            )
    require(len(details) == 52000 and len(conflicts) == 24000)
    table(dest / "single_pairs.csv", details)
    table(dest / "screens.csv", screens)
    table(dest / "role_pairs.csv", conflicts)
    dump(dest, "short_controls", "control", control)
    dump(dest, "frames", "form source frame", single)
    dump(dest, "actions", "form source frame validity", actions)
    for tally in counts.values():
        for label in ("first", "last", "exact"):
            tally["stable_" + label] = tally.pop(label)
    dump(dest, "swaps", "form", counts)
    dump(dest, "groups", "form", groups)
    dump(dest, "permission", "transition form source frame", transitions(blocks))
    for n in (2, 3, 6):
        dump(
            dest,
            f"matched{n}",
            "arms form source frame",
            {k: v for k, v in compare.items() if k[2] == n},
        )
    print(
        "Verified",
        len(details),
        "single-message pairs,",
        len(conflicts),
        "role swaps,",
        len(evidence),
        "physical fixtures",
    )


if __name__ == "__main__":
    analyse(*map(Path, sys.argv[1:]))
