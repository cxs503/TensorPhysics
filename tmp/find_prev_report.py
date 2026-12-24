#!/usr/bin/env python3
"""Get mission 34534 (previous failed attempt) full result + report."""
import json
import urllib.request

env = {}
with open("/root/tp-agent/agent.env", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k] = v

BASE = env.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = env["TENSOR_AGENT_USER"]
PASS = env["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    f"{BASE}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    tok = json.loads(r.read().decode())["access_token"]

def get(path):
    req = urllib.request.Request(f"{BASE}{path}",
                                 headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

m = get("/tensor/missions/34534")
print("=== MISSION 34534 RESULT (full) ===")
print(json.dumps(m.get("result", {}), ensure_ascii=False, indent=1)[:4000])
print("=== acceptance_criteria ===")
print(json.dumps(m.get("acceptance_criteria", {}), ensure_ascii=False, indent=1)[:2000])

# reports for 34534
try:
    d = get("/tensor/reports?limit=100&mission_id=34534")
    items = d if isinstance(d, list) else d.get("items", d.get("reports", []))
    print(f"=== reports for 34534: {len(items)} ===")
    for it in items:
        print("REPORT:", it.get("id"), str(it.get("title",""))[:120])
        print(it.get("markdown","")[:5000])
except Exception as e:
    print("ERR", repr(e)[:200])
