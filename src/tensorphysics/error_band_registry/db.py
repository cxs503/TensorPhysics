"""SQL data access for the error-band pipeline (tensor_reports, direct query).

The pipeline reads ``tensor_reports`` rows straight from PostgreSQL -- no
hand-typed numbers anywhere.  The DSN is taken from the environment
(``CAPABILITY_REUSE_DB_URL``) or the platform default, so the same code runs
in the worktree and on the cluster.
"""
from __future__ import annotations

import os
from typing import Iterable, Mapping

__all__ = ["default_dsn", "fetch_error_reports", "fetch_report_by_id"]

_DEFAULT_DSN = (
    "postgresql://foundation:uGTN-KwuQv_7l8Tw0MMWUx_kf-nF2Rzz"
    "@127.0.0.1:5432/tensorplatform"
)


def default_dsn() -> str:
    return os.environ.get("CAPABILITY_REUSE_DB_URL", _DEFAULT_DSN)


def _connect():
    import psycopg

    return psycopg.connect(default_dsn())


def fetch_error_reports(
    limit: int | None = None,
    min_id: int | None = None,
    max_id: int | None = None,
) -> list[dict]:
    """Fetch reports whose markdown carries an error/relative-error table.

    The SQL predicate is deliberately broad (``误差`` / ``error`` / ``rel.``
    plus a ``|``-table marker) so the extractor -- not the query -- decides
    what is and is not evidence.
    """
    sql = """
        SELECT id, title, summary, scenario_key, mission_id, tags, markdown,
               created_at
        FROM tensor_reports
        WHERE markdown ~ '误差|error|rel\\.|偏差'
          AND markdown ~ '\\|'
    """
    conds: list[str] = []
    params: list = []
    if min_id is not None:
        conds.append("id >= %s")
        params.append(min_id)
    if max_id is not None:
        conds.append("id <= %s")
        params.append(max_id)
    if conds:
        sql += " AND " + " AND ".join(conds)
    sql += " ORDER BY id"
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)

    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return rows


def fetch_report_by_id(report_id: int) -> dict | None:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, title, summary, scenario_key, mission_id, tags, markdown,
                   created_at
            FROM tensor_reports WHERE id = %s
            """,
            (report_id,),
        )
        cols = [d.name for d in cur.description]
        row = cur.fetchone()
    return dict(zip(cols, row)) if row else None
