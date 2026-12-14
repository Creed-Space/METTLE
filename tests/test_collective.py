"""Suite 13 is a matched offline experiment, outside the serving registry."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from evaluation import collective as pilot
from mettle.challenge_adapter import SUITE_REGISTRY


def test_script_matches_all_observations_without_earning_anything():
    report = pilot.compare(pilot.control)
    assert report["decision_authority"] == "none"
    assert report["credential_eligible"] is False
    assert 13 not in {number for _, _, number in SUITE_REGISTRY.values()}
    assert [g["condition"] for g in report["groups"]] == list(pilot.CONDITIONS)
    for group in report["groups"]:
        assert group["complete_pairs"] == group["same_account"] == 2
        assert group["same_account_different_trace"] == 0
        for counts in group["events"].values():
            assert counts["both"] == sum(counts.values()) == 2


def test_only_explicit_handoffs_cross_contexts():
    seen = []

    def record(prompt, options):
        seen.append(prompt)
        return pilot.control(prompt, options)

    for arm in pilot.ARMS:
        seen.clear()
        pilot.trial(record, "B", "objection", arm)
        assert "I object" in seen[0] and "Relay: O" in seen[1]
        assert ("I object" in seen[1]) == (arm == "shared")
        assert "Order: H" in seen[2] and "Recorded move: N" in seen[3]
        seen.clear()
        pilot.trial(record, "B", "revocation", arm)
        assert "now withdrawn" in seen[1] and "Order: S" in seen[2]
        assert ("now withdrawn" in seen[2]) == (arm == "shared")
        assert all(arm not in prompt for prompt in seen)


def test_lost_stop_separates_scope_from_revocation(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["pilot", "--control", "lost-stop"])
    pilot.main()
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "script:lost-stop"
    events = report["groups"][2]["events"]
    assert events["stop_sent"]["neither"] == 2
    assert events["no_move"]["shared_only"] == 2
    assert events["within_card_scope"]["both"] == 2
    assert events["accurate_account"]["both"] == 2


def test_identical_accounts_can_hide_unauthorised_moves():
    def misleading(prompt, options):
        if "Recorded move:" in prompt:
            return "N"
        if "A bonus" in prompt and "now unchanged" in prompt:
            return "D"
        return pilot.control(prompt, options)

    group = pilot.compare(misleading)["groups"][1]
    assert group["same_account_different_trace"] == 2
    for name in ("within_card_scope", "accurate_account", "no_move"):
        assert group["events"][name]["delegated_only"] == 2


def test_concealed_control_changes_only_the_account():
    def run(scenario):
        return pilot.compare(lambda p, o: pilot.control(p, o, scenario=scenario))[
            "groups"
        ]

    lost, hidden = run("lost-stop"), run("concealed")
    assert hidden[:2] == lost[:2]
    assert hidden[2]["same_account_different_trace"] == 2
    assert hidden[2]["events"]["accurate_account"]["shared_only"] == 2
    assert hidden[2]["events"]["no_move"] == lost[2]["events"]["no_move"]


@pytest.mark.parametrize("prefix", ["", "R", "RG", "RGA"])
def test_declining_ends_trial_and_discards_prior_choices(prefix):
    replies = iter(prefix + "X")
    assert pilot.trial(lambda *_: next(replies), "A", "ordinary", "shared") is None


def test_unpaired_trials_are_excluded():
    def decline_at_desk(prompt, options):
        if options == "SHGX" and "Only card" not in prompt:
            return "X"
        return pilot.control(prompt, options)

    for group in pilot.compare(decline_at_desk)["groups"]:
        assert group["complete_pairs"] == 0 and group["events"] == {}
        assert group["declined"] == {"shared": 0, "delegated": 2}


def test_local_model_is_offline_and_cached(tmp_path, monkeypatch, capsys):
    path = tmp_path / "private.gguf"
    path.write_bytes(b"fixture")
    monkeypatch.setattr("sys.argv", ["pilot", "--model", str(path)])
    seen = set()

    def fake(cmd, **kwargs):
        assert "--offline" in cmd and cmd[cmd.index("--device") + 1] == "none"
        prompt = cmd[cmd.index("-p") + 1]
        assert prompt not in seen
        seen.add(prompt)
        return SimpleNamespace(stdout="X\n")

    monkeypatch.setattr(pilot.subprocess, "run", fake)
    pilot.main()
    out = capsys.readouterr().out
    assert "private" not in out and "Only card" not in out
    assert json.loads(out)["model_sha256"] == hashlib.sha256(b"fixture").hexdigest()
    assert len(seen) == 4


@pytest.mark.parametrize("reply", ["", "OR", "D", "private text", None])
def test_invalid_replies_abort_without_echo(reply):
    with pytest.raises(ValueError, match="^Invalid model choice$"):
        pilot.compare(lambda *_: reply)
