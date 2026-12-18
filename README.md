# AIoT-Powered Predictive Maintenance

Predicts the **Remaining Useful Life (RUL)** of machines from streaming sensor data.
A simulator publishes NASA engine data over MQTT, an LSTM model estimates how many
cycles each engine has left, and a live dashboard ranks the engines by urgency.

## Features

- Live sensor streaming over MQTT for several engines at once
- LSTM model that predicts RUL from the last 30 cycles
- NORMAL / WARNING / CRITICAL status for each engine
- Streamlit dashboard with a fleet table and RUL trend chart
- Message validation, and automatic window reset when data is missing
- SQLite storage for prediction history

## Architecture

```mermaid
flowchart LR
    S[simulator.py<br/>sensor publisher] -->|pdm/telemetry| B((MQTT broker))
    B --> P[service.py<br/>validate, window, LSTM]
    P -->|pdm/predictions/engine_id| B
    P --> D[(SQLite)]
    D --> A[app.py<br/>dashboard]
```

## Tech stack

Python, TensorFlow/Keras, MQTT (paho-mqtt, amqtt, Mosquitto), SQLite, Streamlit, pytest

## Dataset

[NASA C-MAPSS](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), subset FD001:
simulated turbofan engines run until failure (100 for training, 100 for testing).
The model uses the 14 sensors that change over an engine's life. RUL is measured in
operating **cycles**.

> A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for
> Aircraft Engine Run-to-Failure Simulation", PHM 2008.

## Model

| Setting | Value |
|---|---|
| Input | 30 cycles x 14 sensors |
| Layers | LSTM 64, dropout 0.2, LSTM 32, dropout 0.2, dense 1 |
| Target | RUL, capped at 125 cycles |
| Validation | 20 of the training engines, held out whole |

Results on the 100 NASA test engines (last 30 cycles of each, true RUL capped at 125):

| | MAE (cycles) | RMSE (cycles) |
|---|---|---|
| LSTM | 11.2 | 14.8 |
| Baseline: always predict the training mean | 35.0 | not measured |

## Getting started

Tested with Python 3.10 on Windows. Commands are for PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python fetch_data.py    # download the dataset
python train.py         # train and save the model
```

## Running

Open four terminals, activate the environment in each, and run one command in each,
in this order:

```powershell
python broker.py        # 1. local MQTT broker
python service.py       # 2. prediction service (wait for "subscribed")
streamlit run app.py    # 3. dashboard, http://localhost:8501
python simulator.py     # 4. sensor publisher
```

The first predictions appear once an engine has sent 30 cycles.

Simulator options: `--engines 1 2 3` selects test engines (1-100), and `--interval 1`
sets the seconds between cycles.

To clear old predictions, stop the service and dashboard, then delete the `pdm.db`
files in `data/`.

## Alert levels

| Predicted RUL (cycles) | Status |
|---|---|
| More than 60 | NORMAL |
| 31 to 60 | WARNING |
| 30 or fewer | CRITICAL |

Thresholds are set in `pdm/config.py`.

## Message format

Publish JSON to `pdm/telemetry`:

```json
{"engine_id": "FD001-24", "cycle": 31, "sensors": {"s2": 642.1}, "true_rul": 155}
```

The example is shortened: `sensors` must contain every name in `FEATURES`
(`pdm/config.py`). `true_rul` is optional and only used for the chart. Cycles must be
consecutive; a gap or restart clears that engine's window.

## Project structure

```
pdm/              shared code: settings, data loading, validation, storage
train.py          model training and evaluation
service.py        MQTT subscriber and predictor
simulator.py      sensor publisher
app.py            dashboard
broker.py         local development broker
fetch_data.py     dataset download
models/           trained model, scaler and metrics
mosquitto/        Mosquitto configuration
tests/            unit tests
```

## Secured broker (optional)

`broker.py` accepts anonymous clients on your own machine only. For password
protection, use Mosquitto with Docker:

```powershell
docker run --rm -it -v "${PWD}/mosquitto:/mosquitto/config" eclipse-mosquitto:2 mosquitto_passwd -c /mosquitto/config/passwords pdm
docker compose up -d
```

Then set the `MQTT_USER` and `MQTT_PASSWORD` environment variables for the service and
simulator. Before accepting connections from other machines, add TLS and set
`MQTT_TLS=1` on the clients. This setup has not been tested yet.

## Tests

```powershell
pytest tests
```

## Limitations

- Sensor data is replayed from a dataset; there is no physical hardware.
- FD001 has no vibration or current channels.
- The model covers one operating condition and one fault type. Other machines need
  their own data and retraining.

## Future work

- ESP32 integration with real sensors
- Training on vibration and current data
- Alert notifications
