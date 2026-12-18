import json

import numpy as np
import pytest

from pdm import config, store
from pdm.pipeline import Windows, parse
from pdm.scaler import Scaler


def payload(cycle=1, **changes):
    body = {"engine_id": "e1", "cycle": cycle, "sensors": {n: 1.0 for n in config.FEATURES}}
    body.update(changes)
    return json.dumps(body).encode()


@pytest.mark.parametrize("bad", [
    b"not json", b"[]", b"\xff", payload(cycle=0), payload(cycle=True),
    payload(engine_id="a/#"), payload(sensors={}), payload(sensors=5),
    payload(sensors={n: float("nan") for n in config.FEATURES}),
    payload(true_rul="x"), b" " * 5000,
])
def test_bad_messages_are_rejected(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_window_fills_then_slides():
    windows = Windows(size=3)
    results = [windows.add(parse(payload(c))) for c in range(1, 5)]
    assert [r is None for r in results] == [True, True, False, False]
    assert results[-1].shape == (3, len(config.FEATURES))


def test_gap_restarts_window_and_duplicate_is_ignored():
    windows = Windows(size=2)
    windows.add(parse(payload(1)))
    assert windows.add(parse(payload(1))) is None
    assert windows.add(parse(payload(2))) is not None
    assert windows.add(parse(payload(9))) is None


def test_status_boundaries():
    assert config.status(config.CRITICAL_RUL) == "CRITICAL"
    assert config.status(config.WARNING_RUL) == "WARNING"
    assert config.status(config.WARNING_RUL + 1) == "NORMAL"


def test_scaler_round_trip(tmp_path):
    values = np.random.default_rng(0).normal(size=(10, len(config.FEATURES)))
    scaler = Scaler.fit(values)
    scaler.save(tmp_path / "s.json")
    assert np.allclose(Scaler.load(tmp_path / "s.json").transform(values), scaler.transform(values))


def test_replayed_cycle_overwrites_row(tmp_path):
    db = store.connect(tmp_path / "t.db")
    store.save(db, "e1", 1, 50.0, None, "WARNING")
    store.save(db, "e1", 1, 40.0, None, "WARNING")
    assert db.execute("SELECT predicted_rul FROM predictions").fetchall() == [(40.0,)]
    db.close()
