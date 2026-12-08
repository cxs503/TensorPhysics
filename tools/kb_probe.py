#!/usr/bin/env python3
"""开工三查 probe (开工三查: knowledge_base capability + negative_knowledge_ledger + oss_solutions).

Discovered endpoints on the platform (:8010, prefix /api/v1):

  * capability ledger .... GET  /tensor/capabilities?repo=<repo>&kind=&maturity=
                                (table ``tensor_capability_registry``)
  * negative knowledge ... GET  /tensor/negative-knowledge?status=&failure_kind=
                                (also /tensor/negative-knowledge/search?q=<kw>)
  * oss_solutions ........ no HTTP endpoint; it is a database table
                           (``oss_solutions``: repo, feature_slug, tag, method,
                           files, conventions, transfer, evidence).  It is
                           queried over SQL when psql is reachable.

Usage:
    python tools/kb_probe.py                     # all three checks for TensorPhysics
    python tools/kb_probe.py --repo TensorFEM
    python tools/kb_probe.py --only capability
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
DEFAULT_REPO = "TensorPhysics"


def token() -> str:
    req = urllib.request.Request(
        f"{BASE}/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["access_token"]


def get(path: str, params: dict | None = None):
    url = f"{BASE}/{path.lstrip('/')}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "Authorization": f"Bearer {token()}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:300]
    except Exception as exc:  # pragma: no cover
        return -1, repr(exc)[:200]


def check_capability(repo: str) -> dict:
    st, data = get("/tensor/capabilities", {"repo": repo})
    out = {"source": "GET /tensor/capabilities?repo=" + repo, "status": st}
    if st == 200 and isinstance(data, dict):
        items = data.get("items", [])
        out["count"] = data.get("count", len(items))
        out["note"] = ("0 rows: the capability ledger has no entry for this repo "
                       "-- capability registration gap" if not items else "registered")
        out["sample"] = [
            {k: it.get(k) for k in ("capability_id", "kind", "maturity",
                                    "verified", "tested", "wired", "entry")}
            for it in items[:8]]
    else:
        out["error"] = data
    return out


def check_negative(repo: str, keyword: str) -> dict:
    st, data = get("/tensor/negative-knowledge", {"limit": 1000})
    out = {"source": "GET /tensor/negative-knowledge", "status": st}
    if st == 200 and isinstance(data, dict):
        items = data.get("items", data if isinstance(data, list) else [])
        hits = []
        for it in items:
            blob = json.dumps(it, ensure_ascii=False)
            if repo.lower() in blob.lower() or keyword.lower() in blob.lower():
                hits.append({"id": it.get("id"), "title": (it.get("title") or "")[:160],
                             "failure_kind": it.get("failure_kind"),
                             "status": it.get("status")})
        out["total"] = len(items)
        out["hits"] = len(hits)
        out["sample"] = hits[:10]
    else:
        out["error"] = data
    return out


def check_oss(repo: str, keyword: str) -> dict:
    """oss_solutions is a DB table, not an HTTP endpoint."""
    out = {"source": "SQL: SELECT ... FROM oss_solutions", "repo": repo}
    dsn = ""
    for cand in ("/root/tensor-ecosystem/TensorPlatform/.env", ".env"):
        try:
            with open(cand, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("DATABASE_URL="):
                        dsn = line.split("=", 1)[1].strip()
                        break
        except OSError:
            continue
        if dsn:
            break
    if not dsn:
        out["status"] = "no DATABASE_URL found"
        return out
    import re
    m = re.match(r"postgresql\+psycopg://([^:]+):([^@]+)@([^:/]+):(\d+)/([^?]+)", dsn)
    if not m:
        out["status"] = "DATABASE_URL not parseable"
        return out
    user, pw, host, port, db = m.groups()
    env = dict(os.environ, PGPASSWORD=pw)
    sql = ("select id, repo, feature_slug, tag, left(coalesce(method,''),120) as method "
           "from oss_solutions where repo ilike %s or feature_slug ilike %s "
           "or tag ilike %s order by id desc limit 15;")
    args = [f"%{repo}%", f"%{keyword}%", f"%{keyword}%"]
    try:
        res = subprocess.run(["psql", "-h", host, "-p", port, "-U", user, "-d", db,
                              "-v", "ON_ERROR_STOP=1", "-c", sql] + args,
                             env=env, capture_output=True, text=True, timeout=60)
        out["status"] = res.returncode
        out["stdout"] = res.stdout.strip()[:2000]
        if res.returncode != 0:
            out["stderr"] = res.stderr.strip()[:400]
    except Exception as exc:  # pragma: no cover
        out["status"] = "error"
        out["stderr"] = repr(exc)[:300]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--keyword", default="TensorPhysics")
    ap.add_argument("--only", choices=["capability", "negative", "oss"], default=None)
    args = ap.parse_args()

    out = {"repo": args.repo, "keyword": args.keyword}
    if args.only in (None, "capability"):
        out["capability"] = check_capability(args.repo)
    if args.only in (None, "negative"):
        out["negative_knowledge_ledger"] = check_negative(args.repo, args.keyword)
    if args.only in (None, "oss"):
        out["oss_solutions"] = check_oss(args.repo, args.keyword)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
