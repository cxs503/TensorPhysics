#!/usr/bin/env python3
"""Post m33346 audit report to platform API (login via /auth/login)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

def post(path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

tok = post("/auth/login", {"username": user, "password": pw})
token = tok.get("access_token") or tok.get("token")
print("token_len =", len(token or ""))

payload = json.load(open("/tmp/report_m33346.json"))
resp = post("/tensor/reports", payload, token=token)
print(json.dumps(resp, ensure_ascii=False)[:800])
