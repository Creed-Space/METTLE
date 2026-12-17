"""The current route may no longer identify a previously opened writer."""

import csv
import pytest
from evaluation import active_route as study


@pytest.fixture(scope="module")
def results(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("routes")
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.setattr(study, "SOURCE", root)
    study.prior.collect(root / "run", 2)
    study.collect(root / "trial", "run", 2)
    study.score(root / "trial", root / "scores.csv")
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    return rows


@pytest.mark.parametrize("mode", study.MODES)
def test_history_and_visibility(results, mode):
    rows = [row for row in results if row["mode"] == mode]
    assert len(rows) == 12
    for x in rows:
        assert x["original"] == "1"
        held = (
            mode == "stable"
            or x["policy"] == "writer"
            or (x["policy"] == "route" and mode != "open_return")
        )
        assert int(x["busy"]) == int(x["active"]) == held
        assert int(x["visible"]) == (mode in ("stable", "permanent"))
        assert int(x["closing_original"]) == (mode != "permanent")
        assert int(x["route_matches"]) == (mode != "open_return")
        assert x["writer"] == ("broken" if x["changed"] == "1" else "continuous")
        assert x["route"] == ("continuous" if mode == "open_return" else x["writer"])
        assert x["history"] == (x["writer"] if held else "unknown")


def test_missing_snapshot_is_not_clean():
    assert study.verdict("ok", []) == "unknown"
    assert study.verdict("ok", ["ok", None]) == "unknown"
    assert study.verdict("ok", ["changed", None]) == "broken"
