"""Replay NASA FD001 test engines over MQTT, one cycle per tick."""
import argparse
import json
import time

from pdm import config, dataset, mqtt


def messages(engine_ids):
    """Yield one list of payloads per tick, one payload per still-running engine."""
    test = dataset.load("test_FD001.txt")
    final_rul = dataset.load_test_rul()
    runs = []
    for engine in engine_ids:
        run = test[test["engine"] == engine]
        if run.empty:
            raise SystemExit(f"no test engine {engine} (valid: 1-{len(final_rul)})")
        last = int(run["cycle"].max())
        runs.append([{
            "engine_id": f"FD001-{engine}",
            "cycle": int(row["cycle"]),
            "sensors": {name: float(row[name]) for name in config.FEATURES},
            "true_rul": float(final_rul[engine - 1] + last - row["cycle"]),
        } for row in run.to_dict("records")])
    for tick in range(max(map(len, runs))):
        yield [run[tick] for run in runs if tick < len(run)]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--engines", type=int, nargs="+", default=[24, 34, 76])
    args.add_argument("--interval", type=float, default=0.5, help="seconds between cycles")
    args = args.parse_args()

    client = mqtt.client()
    client.connect(config.MQTT_HOST, config.MQTT_PORT)
    client.loop_start()
    try:
        for batch in messages(args.engines):
            for body in batch:
                info = client.publish(config.TELEMETRY_TOPIC, json.dumps(body), qos=1)
                info.wait_for_publish(timeout=10)
                if not info.is_published():
                    raise SystemExit("broker did not acknowledge; is it running?")
            print("sent", ", ".join(f"{b['engine_id']}@{b['cycle']}" for b in batch))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()
