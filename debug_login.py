"""Debug login."""
import json
import urllib.request

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

login_data = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(f"{API_BASE}/auth/login", data=login_data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        print("Status:", resp.status)
        print("Headers:", resp.headers)
        print("Body:", resp.read().decode())
except Exception as e:
    print(f"Error: {e}")
