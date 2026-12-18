"""Settings shared by training, ingestion, simulation and the dashboard."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "cmapss"
MODEL_PATH = ROOT / "models" / "rul_lstm.keras"
SCALER_PATH = ROOT / "models" / "scaler.json"
DB_PATH = Path(os.getenv("PDM_DB", ROOT / "data" / "pdm.db"))

# FD001 sensors that actually vary; the other seven are (near) constant.
FEATURES = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
WINDOW = 30          # cycles per LSTM sequence
RUL_CAP = 125        # piecewise-linear RUL target, in cycles

# Alert thresholds in cycles. Defined once so service and dashboard agree.
CRITICAL_RUL = 30
WARNING_RUL = 60

MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_USER")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
MQTT_TLS = os.getenv("MQTT_TLS", "0") == "1"
TELEMETRY_TOPIC = "pdm/telemetry"
PREDICTION_TOPIC = "pdm/predictions"   # published as pdm/predictions/<engine_id>


def status(rul: float) -> str:
    if rul <= CRITICAL_RUL:
        return "CRITICAL"
    return "WARNING" if rul <= WARNING_RUL else "NORMAL"
