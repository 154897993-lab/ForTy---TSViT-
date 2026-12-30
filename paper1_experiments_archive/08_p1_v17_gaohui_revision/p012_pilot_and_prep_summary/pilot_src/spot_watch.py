#!/usr/bin/env python3
"""P0-12 Spot interruption watchdog. Standard library only.

Writes RUN/state/heartbeat.json every ~5 s and STOP.json on Spot notice or
three consecutive IMDS errors. Does not log IMDS tokens or credentials.
"""
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

S = pathlib.Path(os.environ["RUN"]) / "state"
S.mkdir(parents=True, exist_ok=True)
base = "http://169.254.169.254/latest/"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(path, method, headers):
    req = urllib.request.Request(base + path, method=method, headers=headers)
    with client.open(req, timeout=1.5) as resp:
        return resp.read().decode()


def put(name, data):
    p = S / (name + ".tmp")
    with p.open("w") as f:
        json.dump(dict(utc_epoch=time.time(), **data), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p, S / name)


token, refresh, errors = "", 0, 0
while True:
    start = time.monotonic()
    try:
        if not token or start >= refresh:
            token = call("api/token", "PUT",
                         {"X-aws-ec2-metadata-token-ttl-seconds": "21600"})
            refresh = start + 21000
        try:
            raw = call("meta-data/spot/instance-action", "GET",
                       {"X-aws-ec2-metadata-token": token})
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        else:
            put("STOP.json", {"reason": "spot", "notice": raw[:512]})
            break
        errors = 0
        put("heartbeat.json", {"imds": "ok"})
    except Exception as e:
        token = ""
        errors += 1
        put("heartbeat.json", {"imds": "error", "type": type(e).__name__, "n": errors})
        if errors >= 3:
            put("STOP.json", {"reason": "imds_unverified"})
            break
    time.sleep(max(0, 5 - (time.monotonic() - start)))
