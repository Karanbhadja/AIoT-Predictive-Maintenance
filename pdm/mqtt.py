import paho.mqtt.client as mqtt

from . import config


def client() -> mqtt.Client:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if config.MQTT_USER:
        c.username_pw_set(config.MQTT_USER, config.MQTT_PASSWORD)
    if config.MQTT_TLS:
        c.tls_set()
    return c
