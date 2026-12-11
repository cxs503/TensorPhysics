#!/usr/bin/env python3
"""Publish the m31447 TP-COUPLING-STABILITY report via the tensor API.

Reads credentials from the environment (TENSOR_API_BASE / TENSOR_AGENT_USER /
TENSOR_AGENT_PASS). The report payload is built by make_report.py into
/tmp/report_m31447.json (all numbers injected from results.json / verdict.json).
"""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read().decode()


status, body = post("/auth/login", {"username": user, "password": pw})
print("login:", status, body[:200])
token = json.loads(body).get("access_token") or json.loads(body).get("token", "")

report = json.load(open("/tmp/report_m31447.json"))
status, body = post("/tensor/reports", report, token)
print("report:", status)
print(body[:1500])
