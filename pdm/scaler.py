"""Standardisation stored as JSON, so loading it cannot execute code."""
import json

import numpy as np

from . import config


class Scaler:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float64)
        self.std = np.asarray(std, np.float64)

    @classmethod
    def fit(cls, values):
        std = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(std == 0, 1.0, std))

    def transform(self, values):
        return ((np.asarray(values) - self.mean) / self.std).astype(np.float32)

    def save(self, path=config.SCALER_PATH):
        path.write_text(json.dumps({"features": config.FEATURES, "mean": self.mean.tolist(),
                                    "std": self.std.tolist()}, indent=2))

    @classmethod
    def load(cls, path=config.SCALER_PATH):
        saved = json.loads(path.read_text())
        if saved["features"] != config.FEATURES:
            raise ValueError("Scaler features differ from config.FEATURES; retrain the model.")
        return cls(saved["mean"], saved["std"])
