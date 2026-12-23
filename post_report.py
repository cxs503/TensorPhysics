"""Post report to Tensor API."""
import json
import urllib.request
import urllib.error

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
login_data = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(f"{API_BASE}/auth/login", data=login_data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())["access_token"]
except Exception as e:
    print(f"Login failed: {e}")
    exit(1)

# Read report
with open("docs/m34734/report.json", "r") as f:
    report = json.load(f)

# Post report
report_data = json.dumps(report).encode()
req = urllib.request.Request(
    f"{API_BASE}/tensor/reports",
    data=report_data,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
)
try:
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
        print(f"Report posted successfully: {result}")
except urllib.error.HTTPError as e:
    print(f"Report post failed: {e.code} {e.read().decode()}")
except Exception as e:
    print(f"Report post error: {e}")
