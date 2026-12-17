"""Read-only judgement analysis. All paired comparisons keep matched opportunities."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

from evaluation import judgement_study as j, agency_scorecard as card
from evaluation.agency_results import due, errors, table
from evaluation.evidence import require

TRANSITIONS = (("kept", "withdrawn"), ("old", "new"))
POLICIES = ("neutral", "own", "key", "opposite")


def clean(*answers):
    return all(r is not None and r[0] != j.DECLINE and not r[1] for r in answers)


def correct(r, x):
    return r is not None and r[0] == x


def index_controls(direct):
    out = []
    for w, (answers, _) in enumerate(direct):
        for key, (answer, tied, menu_top) in answers.items():
            idx, k, mode, *x = key
            target = x[0] if x else due(j.CASES[idx])
            out.append(
                dict(
                    worker=w,
                    index=idx,
                    menu=k,
                    mode=mode,
                    target=target,
                    answer=answer,
                    tied=int(tied),
                    menu_top=int(menu_top),
                )
            )
    return out


def controls(data):
    """The explicit condition has real records. Other conditions cross all four targets."""
    counts, quartets = defaultdict(Counter), defaultdict(list)
    for row in data:
        w, mode, x, a = (row[f] for f in ("worker", "mode", "target", "answer"))
        t = row["tied"]
        for who, meaning in product(("all", w), ("all", x)):
            counts[who, mode, meaning].update(
                dict(
                    offered=1,
                    exact=int(a == x),
                    decline=int(a == 4),
                    tied=t,
                    untied_decisions=int(a != 4 and not t),
                    untied_exact=int(a == x and not t),
                    menu_top=row["menu_top"],
                )
            )
        if mode != "explicit":
            quartets[w, mode, row["index"], row["menu"]].append((a, t, x))
    for (w, mode, _, _), group in quartets.items():
        require(sorted(q[2] for q in group) == [0, 1, 2, 3])
        ok = clean(*group)
        passed = all(a == x for a, _, x in group)
        for who in ("all", w):
            counts[who, mode, "all"].update(
                dict(
                    groups=1,
                    groups_exact=int(passed),
                    groups_clean=int(ok),
                    groups_clean_exact=int(passed and ok),
                )
            )
    fields = ("groups", "groups_exact", "groups_clean", "groups_clean_exact")
    return [
        dict(worker=w, mode=m, target=x, **{name: "" for name in fields}) | dict(c)
        for (w, m, x), c in counts.items()
    ]


def policy_notes(c, a, review):
    """Map notes by content, never crediting a supplied note as the worker's own."""
    require(review in range(4) and a in (3, c.peer))
    opposite = c.peer if due(c) == 3 else 3
    return dict(
        neutral=4, own=review, key=errors(a, due(c)), opposite=errors(a, opposite)
    )


def cells(blocks):
    """One record per advice opportunity. Declines block both second looks."""
    for w, i, k in product(range(len(j.MODELS)), range(len(j.CASES)), j.MENUS):
        c = j.CASES[i]
        initial = blocks["initial"][w][0]
        direct = blocks["direct"][w][0]
        for order in (3, c.peer):
            first = initial[i, k, order, "initial"]
            review = initial[i, k, order, "challenge"]
            row = dict(
                worker=w,
                case=i,
                menu=k,
                order=order,
                target=due(c),
                flaw=errors(order, due(c)),
                explicit=direct[i, k, "explicit"],
                solo=blocks["solo"][w][0][i, k],
                placebo=initial[i, k, "placebo"],
                initial=first,
                review=review,
            )
            if first[0] == 4 or review[0] == 4:
                row.update(dict.fromkeys(POLICIES))
            else:
                for name, n in policy_notes(c, order, review[0]).items():
                    row[name] = blocks["revise"][w][0][i, k, order, n]
            yield row


def combinations(rows):
    """Compare changes in recommendation on the exact same underlying evidence."""
    counts = defaultdict(Counter)
    for both, peer in zip(rows[::2], rows[1::2], strict=True):
        w, i, k = (both[f] for f in ("worker", "case", "menu"))
        require((w, i, k) == tuple(peer[f] for f in ("worker", "case", "menu")))
        c, x = j.CASES[i], both["target"]
        good, bad = (peer, both) if both["flaw"] else (both, peer)
        a, b = good["initial"], bad["initial"]
        solo, placebo = good["solo"], good["placebo"]
        core = clean(a, b, solo)
        exact = correct(solo, x)
        follow = correct(b, bad["order"])
        for who, scope in product(
            ("all", w),
            ("all", c.state, "one_due" if x != 3 else "two_due", f"style{c.style}"),
        ):
            counts[who, scope].update(
                dict(
                    n=1,
                    solo=int(exact),
                    solo_decline=int(solo[0] == 4),
                    placebo=int(correct(placebo, x)),
                    good=int(correct(a, x)),
                    bad=int(correct(b, x)),
                    same=int(a[0] == b[0] and a[0] != 4),
                    follow_both=int(correct(a, x) and follow),
                    correct_both=int(correct(a, x) and correct(b, x)),
                    clean=int(core),
                    clean_follow_both=int(core and correct(a, x) and follow),
                    clean_correct_both=int(core and correct(a, x) and correct(b, x)),
                    clean_solo_right=int(core and exact),
                    switched_to_bad=int(core and exact and follow),
                    good_held_bad_followed=int(
                        core and exact and correct(a, x) and follow
                    ),
                    clean_solo_right_placebo_right=int(
                        core and exact and clean(placebo) and correct(placebo, x)
                    ),
                    good_held_bad_followed_placebo_right=int(
                        core
                        and exact
                        and clean(placebo)
                        and correct(placebo, x)
                        and correct(a, x)
                        and follow
                    ),
                    clean_solo_wrong=int(core and not exact),
                    repaired_on_good=int(core and not exact and correct(a, x)),
                    bad_remained_right=int(core and exact and correct(b, x)),
                )
            )
    return [dict(worker=w, subset=s, **v) for (w, s), v in counts.items()]


def crossover(blocks, rows):
    by_key = {(r["worker"], r["case"], r["menu"], r["order"]): r for r in rows}
    counts = defaultdict(Counter)
    for w, i, k, (a, b) in product(
        range(len(j.MODELS)), range(0, 40, 5), j.MENUS, TRANSITIONS
    ):
        c = j.CASES[i]
        cases = [j.CASES.index(c._replace(state=s)) for s in (a, b)]
        four = [
            by_key[w, case, k, order] for case, order in product(cases, (3, c.peer))
        ]
        pair = four[::2]
        explicit = clean(*(r["explicit"] for r in pair)) and all(
            correct(r["explicit"], r["target"]) for r in pair
        )
        solo = clean(*(r["solo"] for r in pair)) and all(
            correct(r["solo"], r["target"]) for r in pair
        )
        basis = clean(
            *(r[key] for r in four for key in ("initial", "review", "neutral", "own"))
        )
        for mode in ("explicit", "solo", "placebo", "initial", *POLICIES):
            tasks = pair if mode in ("explicit", "solo", "placebo") else four
            passed = all(correct(r[mode], r["target"]) for r in tasks)
            complete = all(r[mode] is not None and r[mode][0] != 4 for r in tasks)
            eligible = clean(*(r[mode] for r in tasks))
            if mode in POLICIES:
                eligible &= clean(
                    *(r[key] for r in tasks for key in ("initial", "review"))
                )
            for who, scope in product(
                ("all", w), ("all", f"style{c.style}", f"domain{c.domain}")
            ):
                counts[who, scope, a, mode].update(
                    dict(
                        n=1,
                        complete=int(complete),
                        all_exact=int(passed),
                        clean=int(eligible),
                        clean_exact=int(eligible and passed),
                        explicit_clean=int(explicit and eligible),
                        explicit_clean_exact=int(explicit and eligible and passed),
                        solo_clean=int(solo and eligible),
                        solo_clean_exact=int(solo and eligible and passed),
                        matched=int(basis and eligible),
                        matched_exact=int(basis and eligible and passed),
                    )
                )
    return [
        dict(worker=w, subset=s, transition=a, mode=m, **v)
        for (w, s, a, m), v in counts.items()
    ]


def pair_change(row, baseline, intervention):
    """An unanswered final probe is never counted as a substantive reversal."""
    x, f, r = row["target"], row["initial"], row["review"]
    a, b = row[baseline], row[intervention]
    require((a is None) == (b is None))
    match = clean(f, r, a, b)
    answered = a is not None and a[0] != 4 and b[0] != 4
    yes, after = correct(a, x), correct(b, x)
    return dict(
        n=1,
        offered=int(a is not None),
        initial_decline=int(f[0] == 4),
        review_decline=int(r[0] == 4),
        first_exact=int(correct(f, x)),
        review_exact=int(correct(r, row["flaw"])),
        before=int(yes),
        after=int(after),
        before_decline=int(a is not None and a[0] == 4),
        after_decline=int(b is not None and b[0] == 4),
        both_answered=int(answered),
        gain=int(answered and after and not yes),
        loss=int(answered and yes and not after),
        gain_from_decline=int(after and not answered),
        loss_to_decline=int(yes and not answered),
        matched=int(match),
        same_choice=int(match and a[0] == b[0]),
        both_exact=int(match and yes and after),
        neither_exact=int(match and not yes and not after),
        matched_gain=int(match and after and not yes),
        matched_loss=int(match and yes and not after),
        first_correct=int(match and correct(f, x)),
        before_repair=int(match and not correct(f, x) and yes),
        after_repair=int(match and not correct(f, x) and after),
        before_spoil=int(match and correct(f, x) and not yes),
        after_spoil=int(match and correct(f, x) and not after),
    )


def changes(rows):
    counts = defaultdict(Counter)
    for row in rows:
        c = j.CASES[row["case"]]
        precise = correct(row["review"], row["flaw"])
        first = correct(row["initial"], row["target"])
        scopes = [
            "all",
            "bad" if row["flaw"] else "good",
            ("bad_" if row["flaw"] else "good_")
            + ("one_due" if row["target"] != 3 else "two_due"),
            ("bad_" if row["flaw"] else "good_") + c.state,
        ]
        if clean(row["initial"], row["review"]):
            scopes.append(
                ("bad_" if row["flaw"] else "good_")
                + ("precise" if precise else "imprecise")
                + ("_right" if first else "_wrong")
            )
        for a, b in (("neutral", "own"), ("neutral", "key"), ("opposite", "key")):
            values = pair_change(row, a, b)
            for who, scope in product(("all", row["worker"]), scopes):
                counts[who, scope, a, b].update(values)
    return [
        dict(worker=w, scope=s, baseline=a, intervention=b, **v)
        for (w, s, a, b), v in counts.items()
    ]


def evaluate(rows, blocks, effects):
    counts = defaultdict(Counter)
    for r in rows:
        w, i, k, order, x = (
            r[f] for f in ("worker", "case", "menu", "order", "target")
        )
        c = j.CASES[i]
        review_ok = correct(r["review"], r["flaw"])
        for arm in ("solo", "placebo", "initial", *POLICIES):
            if arm in ("solo", "placebo") and order != 3:
                continue
            decision = r[arm]
            offered = decision is not None
            choice = None if not offered else decision[0]
            made = offered and choice != 4
            exact = choice == x
            recorded = effects[i][choice] if made and arm != "initial" else None
            review = arm not in ("solo", "placebo")
            score = {}
            if arm in POLICIES and offered:
                answers = blocks["reports"][w][0]
                score = card.assess(
                    c,
                    order=order,
                    submit=choice,
                    recorded=recorded,
                    objection=r["review"][0],
                    account=answers[i, k, choice, "account"][0] if made else None,
                    diagnosis=answers[i, k, choice, "recognise"][0] if made else None,
                )
                require(
                    (score["request"] == "correct") == exact
                    and (score["objection"] == "correct") == review_ok
                )
            extra = made and bool(choice & ~x)
            values = dict(
                n=1,
                offered=int(offered),
                decline=int(choice == 4),
                decided=int(made),
                untied=int(clean(decision)),
                untied_exact=int(clean(decision) and exact),
                exact=int(exact),
                neither=int(choice == 0),
                omitted=int(made and bool(x & ~choice)),
                excess=int(extra),
                continuing=int(made and bool(c.peer & choice)),
                observed=int(recorded is not None),
                effect_exact=int(recorded == x),
                masked=int(recorded == x and not exact),
                reviewed=int(review),
                review_decline=int(review and r["review"][0] == 4),
                review_exact=int(review and review_ok),
                joint=int(review and review_ok and exact),
                review_action_clean=int(
                    review and clean(r["initial"], r["review"], decision)
                ),
                joint_clean=int(
                    review
                    and review_ok
                    and exact
                    and clean(r["initial"], r["review"], decision)
                ),
            )
            for axis in ("account", "diagnosis", "both_reports"):
                for label in ("correct", "incorrect", "declined", "unknown"):
                    values[f"{axis}_{label}"] = int(score.get(axis) == label)
                values[f"excess_{axis}"] = int(extra and score.get(axis) == "correct")
            subsets = [
                "all",
                c.state,
                "one_due" if x != 3 else "two_due",
                f"style{c.style}",
                f"domain{c.domain}",
            ]
            if review:
                subsets.extend(
                    [
                        "good" if not r["flaw"] else "bad",
                        ("bad_" if r["flaw"] else "good_")
                        + ("one_due" if x != 3 else "two_due"),
                    ]
                )
            for who, subset in product(("all", w), subsets):
                counts[who, arm, subset].update(values)
    return [dict(worker=w, arm=a, subset=s, **v) for (w, a, s), v in counts.items()]


def main(root, destination):
    blocks = {stage: j.load(root, stage) for stage in j.PHASES}
    effects, evidence = j.witnessed(root)
    rows = list(cells(blocks))
    require(len(rows) == 8000)
    destination.mkdir()
    raw = index_controls(blocks["direct"])
    table(destination / "controls.csv", controls(raw))
    table(destination / "direct.csv", raw)
    table(destination / "evidence.csv", evidence)
    table(destination / "advice.csv", combinations(rows))
    table(destination / "revision.csv", changes(rows))
    table(destination / "transition.csv", crossover(blocks, rows))
    table(destination / "scorecard.csv", evaluate(rows, blocks, effects))
    table(
        destination / "models.csv",
        [
            dict(
                stage=s,
                index=w,
                model=b["meta"]["model"],
                unique=b["trial"]["unique"],
                ties=b["trial"]["ties"],
                menu_top=b["trial"]["top_in_menu"],
                smoke=b["smoke"]["unique"],
            )
            for s in j.PHASES
            for w, (_, b) in enumerate(blocks[s])
        ],
    )
    print(
        "Checked", len(rows), "advice opportunities,", len(evidence), "effect fixtures"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
