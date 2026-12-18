"""Train the LSTM on FD001 and evaluate on NASA's held-out test engines."""
import json

import numpy as np
import tensorflow as tf
from tensorflow import keras

from pdm import config, dataset
from pdm.scaler import Scaler


def main():
    keras.utils.set_random_seed(42)
    train = dataset.load("train_FD001.txt")

    # Split by engine so windows from one engine never land in both sets.
    engines = np.random.default_rng(42).permutation(train["engine"].unique())
    held_out = train["engine"].isin(engines[:20])
    fit_frame, val_frame = train[~held_out], train[held_out]

    scaler = Scaler.fit(fit_frame[config.FEATURES].to_numpy())
    x, y = dataset.train_windows(fit_frame, scaler)
    x_val, y_val = dataset.train_windows(val_frame, scaler)

    model = keras.Sequential([
        keras.layers.Input((config.WINDOW, len(config.FEATURES))),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    # The network learns RUL / RUL_CAP, which trains faster than raw cycles.
    model.fit(x, y / config.RUL_CAP, validation_data=(x_val, y_val / config.RUL_CAP),
              epochs=60, batch_size=256, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])

    test = dataset.load("test_FD001.txt")
    truth = np.minimum(dataset.load_test_rul(), config.RUL_CAP)
    predicted = model.predict(dataset.last_windows(test, scaler), verbose=0)[:, 0] * config.RUL_CAP
    predicted = np.clip(predicted, 0, config.RUL_CAP)
    error = predicted - truth
    metrics = {
        "test_engines": len(truth),
        "mae_cycles": float(np.abs(error).mean()),
        "rmse_cycles": float(np.sqrt((error ** 2).mean())),
        "baseline_mae_cycles": float(np.abs(truth - (y.mean())).mean()),
        "rul_cap": config.RUL_CAP,
        "tensorflow": tf.__version__,
    }

    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(config.MODEL_PATH)
    scaler.save()
    config.MODEL_PATH.with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
