#!/bin/bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8010/api/v1/tensor/login \
  -H 'Content-Type: application/json' \
  -d '{"user": "eco_admin", "pass": "EcoTest!2026pass"}' | python -c "import sys, json; print(json.load(sys.stdin).get('token', ''))")
echo "Token: $TOKEN"
curl -s -X POST http://127.0.0.1:8010/api/v1/tensor/reports \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d @/root/tp-agent/work/m33702/report.json
