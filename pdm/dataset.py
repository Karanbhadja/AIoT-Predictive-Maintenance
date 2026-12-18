"""Loading and windowing for NASA C-MAPSS files."""
import numpy as np
import pandas as pd

from . import config

COLUMNS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load(name: str) -> pd.DataFrame:
    path = config.DATA_DIR / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python fetch_data.py")
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load_test_rul() -> np.ndarray:
    """True RUL at the last cycle of each test engine, in engine order."""
    return np.loadtxt(config.DATA_DIR / "RUL_FD001.txt")


def train_windows(frame: pd.DataFrame, scaler):
    """Every full window of every engine, with the capped RUL at its last cycle."""
    xs, ys = [], []
    for _, run in frame.groupby("engine"):
        values = scaler.transform(run[config.FEATURES].to_numpy())
        rul = np.minimum(run["cycle"].max() - run["cycle"].to_numpy(), config.RUL_CAP)
        for end in range(config.WINDOW, len(run) + 1):
            xs.append(values[end - config.WINDOW:end])
            ys.append(rul[end - 1])
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def last_windows(frame: pd.DataFrame, scaler):
    """The final window of every engine (standard C-MAPSS test protocol)."""
    return np.asarray(
        [scaler.transform(run[config.FEATURES].to_numpy()[-config.WINDOW:])
         for _, run in frame.groupby("engine")],
        np.float32,
    )
