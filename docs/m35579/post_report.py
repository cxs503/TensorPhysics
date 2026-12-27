#!/usr/bin/env python3
import json, os, sys
import urllib.request, urllib.error

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
login_data = json.dumps({"username": USER, "password": PASS}).encode("utf-8")
req = urllib.request.Request(f"{API_BASE}/tensor/login", data=login_data, headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())["token"]
        print(f"Token obtained: {token[:10]}...")
except Exception as e:
    print(f"Login failed: {e}", file=sys.stderr)
    sys.exit(1)

# Post report
with open("docs/m35579/report.json", "r") as f:
    report = json.load(f)

req2 = urllib.request.Request(
    f"{API_BASE}/tensor/reports",
    data=json.dumps(report).encode("utf-8"),
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    method="POST"
)
try:
    with urllib.request.urlopen(req2) as resp:
        result = json.loads(resp.read())
        print(json.dumps(result, indent=2, ensure_ascii=False))
except urllib.error.HTTPError as e:
    print(f"Report post failed: {e.code} {e.reason}", file=sys.stderr)
    print(e.read().decode("utf-8"), file=sys.stderr)
    sys.exit(1)
