"""Submit report for TP-CYLSHELL-EXT-PRESS benchmark."""

import json
import urllib.request
import urllib.error
import os

TENSOR_API_BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
TENSOR_AGENT_USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
TENSOR_AGENT_PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Get token
auth_url = f"{TENSOR_API_BASE}/tensor/auth"
auth_data = f"user={TENSOR_AGENT_USER}&pass={TENSOR_AGENT_PASS}".encode("utf-8")
auth_req = urllib.request.Request(auth_url, data=auth_data, method="POST")
try:
    with urllib.request.urlopen(auth_req) as response:
        token = json.loads(response.read())["token"]
except Exception as e:
    print(f"Auth failed: {e}")
    exit(1)

# Load report
with open("report_m35398.json", "r") as fh:
    report = json.load(fh)

# Submit report
report_url = f"{TENSOR_API_BASE}/tensor/reports"
report_data = json.dumps(report).encode("utf-8")
report_req = urllib.request.Request(report_url, data=report_data, method="POST")
report_req.add_header("Authorization", f"Bearer {token}")
report_req.add_header("Content-Type", "application/json")

try:
    with urllib.request.urlopen(report_req) as response:
        result = json.loads(response.read())
        print(f"Report submitted successfully: {result}")
except urllib.error.HTTPError as e:
    print(f"Report submission failed: {e.code} {e.reason}")
    print(e.read().decode("utf-8"))
except Exception as e:
    print(f"Report submission failed: {e}")
