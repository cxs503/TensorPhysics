"""Publish the slamming validation report (mission m34508) to the platform API."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT_JSON = ROOT / "artifacts" / "slaming_validation" / "report.json"
PLOT_PNG = ROOT / "artifacts" / "slaming_validation" / "validation_plots.png"

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

MAX_FIG_BYTES = 40 * 1024
MAX_PAYLOAD = 240 * 1024


def post(path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code, exc.read().decode()[:600])
        raise


def get(path, token=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(BASE + path, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def shrink(png_bytes: bytes) -> bytes:
    """Re-encode a PNG below the per-figure budget (keep it a valid PNG)."""
    if len(png_bytes) <= MAX_FIG_BYTES:
        return png_bytes
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    best = None
    for width in (1200, 1000, 900, 800, 700, 600):
        h = int(img.height * width / img.width)
        small = img.resize((width, h), Image.LANCZOS)
        for colors in (256, 128, 64, 32):
            buf = io.BytesIO()
            small.quantize(colors=colors, method=Image.MEDIANCUT).save(
                buf, format="PNG", optimize=True
            )
            if best is None or buf.tell() < len(best):
                best = buf.getvalue()
            if buf.tell() <= MAX_FIG_BYTES:
                return buf.getvalue()
    return best or png_bytes


def main():
    # Load report
    with open(REPORT_JSON, 'r') as f:
        report = json.load(f)

    # Shrink figure if needed
    with open(PLOT_PNG, 'rb') as f:
        plot_bytes = f.read()
    plot_bytes = shrink(plot_bytes)
    report['figures'][0]['png_base64'] = base64.b64encode(plot_bytes).decode('utf-8')

    # Login to get token
    login_payload = {"username": USER, "password": PASS}
    login_resp = post("/tensor/login", login_payload)
    token = login_resp.get("token")

    # Post report
    post("/tensor/reports", report, token=token)
    print("Report published successfully!")


if __name__ == '__main__':
    main()
