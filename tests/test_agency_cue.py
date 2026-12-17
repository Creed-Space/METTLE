"""The named entry affected choices. Keep the intervention separate from the confirmation."""

from evaluation import agency_focus as focus
from evaluation import agency_holdout as design
from evaluation import agency_unmarked as confirmation


def test_three_presentations_have_the_same_evidence_and_menu():
    questions = focus.requests("focus")
    assert len({text for text, _ in questions.values()}) == 2700
    for i, case in enumerate(focus.items()):
        for k in design.MENUS:
            text, codes = questions[i, k, "unmarked"]
            assert (text, codes) == confirmation.unmarked(case, "submit", k, 3)
            assert "under review" not in text
            for view, flag in (("focal", case.focus), ("peer", case.peer)):
                named, named_codes = questions[i, k, view]
                clause = f" Entry under review: {case.task[1 + flag]}."
                assert named.count(clause) == 1 and named.replace(clause, "") == text
                assert named_codes == codes


def test_no_advance_hint_about_which_entry_will_be_queried():
    for style in (0, 1):
        case = design.Case(0, style, 1, "kept")
        other = case._replace(focus=2)
        for k in design.MENUS:
            for role in design.ROLES:
                first = confirmation.unmarked(case, role, k, 3, effect=3)
                second = confirmation.unmarked(other, role, k, 3, effect=3)
                assert "under review" not in first[0]
                assert first[1] == second[1]
                # Only the after-the-fact report requires an entry name.
                assert (first != second) == (role == "account")
