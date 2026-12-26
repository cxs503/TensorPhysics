#!/usr/bin/env python3
import json
import os
import requests

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
resp = requests.post(f"{API_BASE}/login", json={"username": USER, "password": PASS})
token = resp.json().get("access_token")
if not token:
    print("Login failed:", resp.text)
    exit(1)

# Submit report
with open("/tmp/report_m35379.json", 'r') as f:
    report_data = json.load(f)

headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(f"{API_BASE}/tensor/reports", headers=headers, json=report_data)
print("Submit status:", resp.status_code)
print("Response:", resp.text[:500])
