"""Subscribe to telemetry, run the LSTM and publish RUL predictions."""
import json
import logging
import queue

import numpy as np
import tensorflow as tf
from tensorflow import keras

from pdm import config, mqtt, store
from pdm.pipeline import Windows, parse
from pdm.scaler import Scaler

log = logging.getLogger("service")


class Predictor:
    def __init__(self):
        if not config.MODEL_PATH.exists():
            raise SystemExit("No trained model. Run: python train.py")
        self.scaler = Scaler.load()
        model = keras.models.load_model(config.MODEL_PATH)
        shape = (1, config.WINDOW, len(config.FEATURES))
        # Compiled once; an eager call per message is far slower for LSTMs.
        self.infer = tf.function(lambda x: model(x, training=False),
                                 input_signature=[tf.TensorSpec(shape, tf.float32)])
        self.infer(tf.zeros(shape))   # trace now, not on the first message

    def __call__(self, window: np.ndarray) -> float:
        x = self.scaler.transform(window)[None, ...]
        rul = float(self.infer(x)[0, 0]) * config.RUL_CAP
        return min(max(rul, 0.0), float(config.RUL_CAP))


def handle(payload, windows, predict, db):
    """Process one message; return (engine_id, result) when a prediction was made."""
    reading = parse(payload)
    window = windows.add(reading)
    if window is None:
        return None
    rul = predict(window)
    state = config.status(rul)
    store.save(db, reading.engine_id, reading.cycle, rul, reading.true_rul, state)
    return reading.engine_id, {"cycle": reading.cycle, "predicted_rul": round(rul, 1),
                               "status": state}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    predict, windows, db = Predictor(), Windows(), store.connect()
    inbox = queue.Queue(maxsize=10_000)

    def on_connect(client, userdata, flags, reason, properties):
        if reason.is_failure:
            log.error("broker refused connection: %s", reason)
            return
        client.subscribe(config.TELEMETRY_TOPIC, qos=1)
        log.info("subscribed to %s", config.TELEMETRY_TOPIC)

    def on_message(client, userdata, message):
        # Keep the network thread free: only queue here, infer on the main thread.
        try:
            inbox.put_nowait(message.payload)
        except queue.Full:
            log.warning("queue full, dropping message")

    client = mqtt.client()
    client.on_connect, client.on_message = on_connect, on_message
    client.connect(config.MQTT_HOST, config.MQTT_PORT)
    client.loop_start()
    try:
        while True:
            try:
                payload = inbox.get(timeout=0.5)   # timeout keeps Ctrl+C responsive
            except queue.Empty:
                continue
            try:
                result = handle(payload, windows, predict, db)
            except ValueError as error:
                log.warning("rejected: %s", error)
                continue
            if result:
                engine_id, body = result
                client.publish(f"{config.PREDICTION_TOPIC}/{engine_id}", json.dumps(body), qos=1)
                log.info("%s %s", engine_id, body)
    except KeyboardInterrupt:
        pass
    finally:
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()
