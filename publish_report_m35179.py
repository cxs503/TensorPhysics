#!/usr/bin/env python3
"""Publish the R3 report for TP-SHAFT-TORSION-NEWMARK (m35179)."""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")


def login():
    req = urllib.request.Request(
        f"{BASE}/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["access_token"]


def main():
    tok = login()
    with open('/tmp/report_m35179.json') as f:
        report = json.load(f)
    req = urllib.request.Request(
        f"{BASE}/tensor/reports",
        data=json.dumps(report).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read().decode("utf-8", "replace")
            print("status:", r.status)
            print("body:", body[:500])
    except urllib.error.HTTPError as e:
        print("HTTPError:", e.code, e.read().decode("utf-8", "replace")[:500])


if __name__ == '__main__':
    main()
