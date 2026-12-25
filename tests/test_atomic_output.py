"""Protect the previous trial result and static sources on failed publication."""

import os
import stat

import pytest

from scripts.atomic_output import write_text_atomic


@pytest.mark.parametrize("operation", ["fchmod", "fsync", "replace"])
def test_interrupted_output(tmp_path, monkeypatch, operation):
    target = tmp_path / "result.json"
    target.write_bytes(b"previous")
    target.chmod(0o640)

    def fail(*args):
        raise OSError(operation)

    monkeypatch.setattr(os, operation, fail)
    with pytest.raises(OSError, match=operation):
        write_text_atomic(target, "new")
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"previous"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_modes_and_links(tmp_path):
    target = tmp_path / "result"
    write_text_atomic(target, "first")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    target.chmod(0o640)
    write_text_atomic(target, "café\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular"):
        write_text_atomic(link, "wrong")
    assert link.is_symlink()
    assert target.read_bytes() == "café\n".encode()
