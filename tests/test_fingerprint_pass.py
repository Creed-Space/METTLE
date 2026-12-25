"""Fingerprint each distinct asset once per read-only pass."""

from collections import Counter
from pathlib import Path

import pytest

from scripts import check_static_site as checker, update_asset_fingerprints as updater


@pytest.fixture
def site(tmp_path, monkeypatch):
    static = tmp_path / "static"
    static.mkdir()
    monkeypatch.setattr(checker, "STATIC", static)
    monkeypatch.setattr(updater, "STATIC", static)
    monkeypatch.setattr(updater, "ROOT", tmp_path)
    (static / "asset.svg").write_bytes(b"initial")
    (static / "style.css").write_text("url(/static/asset.svg)")
    for name in ("one.html", "two.html"):
        (static / name).write_text('"/static/style.css" "/static/asset.svg"')
    return static


def test_one_pass_is_consistent_and_independent(site, monkeypatch):
    updater.update(check=False)
    original = Path.read_text
    reads: Counter[str] = Counter()
    hashes: Counter[str] = Counter()
    version = updater.asset_version

    def count_read(path, *args, **kwargs):
        reads[path.name] += 1
        return original(path, *args, **kwargs)

    def count_hash(path):
        hashes[path.name] += 1
        return version(path)

    monkeypatch.setattr(Path, "read_text", count_read)
    monkeypatch.setattr(updater, "asset_version", count_hash)
    monkeypatch.setattr(checker, "asset_version", count_hash)
    assert updater.update(check=True) == []
    assert reads == {"one.html": 1, "two.html": 1, "style.css": 1}
    assert hashes == {"asset.svg": 1, "style.css": 1}
    hashes.clear()
    errors: list[str] = []
    checker._check_fingerprints(errors)
    assert not errors
    assert hashes == {"asset.svg": 1, "style.css": 1}

    (site / "asset.svg").write_bytes(b"replacement")
    checker._check_fingerprints(errors)
    assert len(errors) == 3
    assert len(updater.update(check=True)) == len(updater.update(check=False)) == 3
    assert updater.update(check=True) == []


def test_checker_reports_dangling_css_asset(site):
    updater.update(check=False)
    (site / "style.css").write_text("url(/static/missing.svg)")
    errors: list[str] = []
    checker._check_fingerprints(errors)
    assert any("style.css" in error and "missing.svg" in error for error in errors)


def test_failed_publication_preserves_sources(site, monkeypatch):
    before = {p: p.read_bytes() for p in site.iterdir()}

    def fail(*args):
        raise OSError("publication failed")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError, match="publication failed"):
        updater.update(check=False)
    assert {p: p.read_bytes() for p in site.iterdir()} == before
