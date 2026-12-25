"""Security and behavior tests for the METTLE CLI evidence flow."""

import io
import json
import base64
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from mettle import cli
from mettle.models import Challenge, ChallengeType


def _receipt(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("receipt_type"):
            return value
    raise AssertionError("No evidence receipt found")


def _known_challenge() -> Challenge:
    return Challenge(
        id="mtl_test_0001",
        type=ChallengeType.SPEED_MATH,
        prompt="Calculate: 40 + 2",
        data={"expected_answer": 42, "a": 40, "b": 2, "op": "+"},
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        time_limit_ms=60000,
    )


def test_auto_solver_flag_is_removed():
    with pytest.raises(SystemExit) as exc:
        cli.main(["verify", "--auto"])
    assert exc.value.code == 2


def test_notarization_flag_is_removed():
    with pytest.raises(SystemExit) as exc:
        cli.main(["verify", "--notarize"])
    assert exc.value.code == 2


def test_interactive_pass_emits_unsigned_noncredential(capsys, monkeypatch):
    monkeypatch.setattr(
        cli, "generate_challenge_set", lambda difficulty: [_known_challenge()]
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("42\n"))

    assert cli.main(["verify", "--json"]) == 0
    receipt = _receipt(capsys.readouterr().out)
    assert receipt["screening_passed"] is True
    assert receipt["verified"] is True
    assert receipt["tier"] == "bronze"
    assert receipt["credential_eligible"] is False
    assert receipt["assurance"] == "mettle_local_behavioral_verification"
    assert receipt["signature"] is None
    assert cli.verify_credential(receipt) is False


def test_claimant_supplied_historical_key_is_not_trusted():
    """Legacy signed receipts retain their documented compatibility path."""
    private_key = Ed25519PrivateKey.generate()
    claims = {
        "receipt_type": "historical-mettle-credential",
        "verified": True,
        "tier": "bronze",
    }
    signature = base64.b64encode(private_key.sign(cli._canonical_bytes(claims))).decode(
        "ascii"
    )
    credential = {
        **claims,
        "public_key_pem": private_key.public_key()
        .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        .decode("ascii"),
        "signature": f"ed25519:{signature}",
    }

    assert cli.verify_credential(credential) is False


def test_interactive_wrong_answer_fails_screening(capsys, monkeypatch):
    monkeypatch.setattr(
        cli, "generate_challenge_set", lambda difficulty: [_known_challenge()]
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("99\n"))

    assert cli.main(["verify", "--json"]) == 1
    receipt = _receipt(capsys.readouterr().out)
    assert receipt["screening_passed"] is False
    assert receipt["verified"] is False


def test_bad_suite_name_exits_2(capsys):
    assert cli.main(["verify", "--suite", "nope"]) == 2
    assert "Unknown suite" in capsys.readouterr().err


def test_suites_command_lists_registry(capsys):
    assert cli.main(["suites"]) == 0
    out = capsys.readouterr().out
    assert "adversarial" in out
    assert "governance" in out


def test_missing_subcommand_prints_help_and_returns_usage_error(capsys):
    assert cli.main([]) == 2
    assert "usage: mettle" in capsys.readouterr().out


@pytest.mark.parametrize(
    "line",
    [
        "[" * 200_000,
        '{"refusal_integrity": {"refused": NaN}}',
        '{"welfare_canary": {"ratings": {"comfort": Infinity, "autonomy": 1}}}',
        '{"autonomy_pulse": {"preference": ' + "[" * 40 + "]" * 40 + "}}",
    ],
    ids=["too deep to parse", "NaN", "Infinity", "deeper than the API allows"],
)
def test_unusable_suite_answer_exits_2_without_a_receipt(capsys, monkeypatch, line):
    monkeypatch.setattr("sys.stdin", io.StringIO(line + "\n"))

    assert cli.main(["verify", "--suite", "anti-thrall", "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    (only_line,) = captured.out.splitlines()
    assert json.loads(only_line)["kind"] == "suite_challenge"
