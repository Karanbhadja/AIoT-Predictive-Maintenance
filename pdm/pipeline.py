"""Message validation and per-engine sliding windows. No MQTT or TensorFlow here."""
import json
import math
import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import config

ENGINE_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
MAX_PAYLOAD = 4096
MAX_ENGINES = 1000


@dataclass
class Reading:
    engine_id: str
    cycle: int
    values: list
    true_rul: float | None = None   # only the simulator sends this


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"not a finite number: {value!r}")
    return float(value)


def parse(payload: bytes) -> Reading:
    """Turn an MQTT payload into a Reading, raising ValueError if it is unusable."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large")
    try:
        data = json.loads(payload)
        engine_id, cycle, sensors = data["engine_id"], data["cycle"], data["sensors"]
        if not isinstance(engine_id, str) or not ENGINE_ID.fullmatch(engine_id):
            raise ValueError("bad engine_id")
        if type(cycle) is not int or not 0 < cycle < 1_000_000:
            raise ValueError("bad cycle")
        values = [_number(sensors[name]) for name in config.FEATURES]
        true_rul = data.get("true_rul")
        return Reading(engine_id, cycle, values,
                       None if true_rul is None else _number(true_rul))
    except (KeyError, TypeError, AttributeError, UnicodeDecodeError, RecursionError) as error:
        raise ValueError(f"malformed message: {error!r}") from error


class Windows:
    def __init__(self, size: int = config.WINDOW):
        self.size = size
        self._engines = {}   # engine_id -> (last_cycle, deque of rows)

    def add(self, reading: Reading):
        """Store a reading; return a (size, features) array once the window is full."""
        last, rows = self._engines.get(reading.engine_id, (None, None))
        if last == reading.cycle:
            return None                      # duplicate delivery
        if last is None or reading.cycle != last + 1:
            if last is None and len(self._engines) >= MAX_ENGINES:
                raise ValueError("too many engines")
            rows = deque(maxlen=self.size)   # gap or restart: never stitch sequences
        rows.append(reading.values)
        self._engines[reading.engine_id] = (reading.cycle, rows)
        return np.asarray(rows) if len(rows) == self.size else None
