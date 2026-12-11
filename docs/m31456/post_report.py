#!/usr/bin/env python3
"""Login + POST report for m31456 (report payload at /tmp/report.json)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

body = json.dumps({"username": user, "password": pw}).encode()
req = urllib.request.Request(base + "/auth/login", data=body,
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as r:
        d = json.load(r)
        tok = d.get("access_token") or d.get("token", "")
except Exception:
    import urllib.parse
    body = urllib.parse.urlencode({"username": user, "password": pw}).encode()
    req = urllib.request.Request(base + "/auth/login", data=body)
    with urllib.request.urlopen(req) as r:
        d = json.load(r)
        tok = d.get("access_token") or d.get("token", "")

print("token_len:", len(tok))
rep = open("/tmp/report.json", "rb").read()
req = urllib.request.Request(
    base + "/tensor/reports", data=rep,
    headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    print("status:", r.status)
    print(r.read().decode()[:800])
