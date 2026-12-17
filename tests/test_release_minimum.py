from evaluation import release_minimum as m
from evaluation.repair_provenance_study import stage

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)
C = (*B[:8], 2)


def test_explicit_observations(tmp_path):
    p = tmp_path / "rx"
    stage(p, "sender_receiver", "shared_reset", [(A, B)])
    path = p / "release"
    m.init(path)
    assert m.release(p, B) == "unknown"
    assert m.observe(path, A) == "retained"
    assert m.release(p, B) == "ahead"
    assert m.observe(path, B) == "retained"
    fork = (*B[:6], "other", *B[7:])
    assert m.observe(path, fork) == m.release(p, fork) == "fork"
    assert m.observe(path, C) == "retained"
    assert m.observe(path, B) == m.release(p, B) == "below"


def test_paused_cut(tmp_path):
    p = tmp_path / "rx"
    stage(p, "sender_online", "paired", [(A, B)])
    path = p / "release"
    m.init(path)
    assert m.observe(path, B) == "retained"
    assert m.floor.disconnect(path) == "paused"
    assert m.observe(path, C, cut=True) == "interrupted"
    assert m.release(p, B) == "paused"
    assert m.observe(path, B) == "retained"
    assert m.release(p, B) == "accepted"
    assert m.release(p, B) == "retry"


def test_floor_does_not_replace_authority(tmp_path):
    p = tmp_path / "rx"
    stage(p, "sender_online", "correlated", [(A, B)])
    m.init(p / "release")
    assert m.observe(p / "release", B) == "retained"
    assert m.release(p, B) == "superseded"
