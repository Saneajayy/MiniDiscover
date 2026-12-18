"""Phases 2 & 6: SQLite storage separating ai_findings from approved_labels.

Tables:
- studies: Cleaned study metadata and default thumbnail info.
- ai_findings: Machine-extracted finding mentions (NEVER overwritten by human reviews).
- approved_labels: Human accept/reject decisions with reviewer name & timestamp.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/cohort.db")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create studies, ai_findings, and approved_labels tables if they do not exist."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS studies (
            uid INTEGER PRIMARY KEY,
            clean_text TEXT NOT NULL,
            findings TEXT,
            impression TEXT,
            has_report_text INTEGER NOT NULL,
            has_xxxx INTEGER NOT NULL,
            default_image TEXT,
            default_projection TEXT,
            thumbnail_rel_path TEXT,
            num_images INTEGER NOT NULL,
            num_sentences INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ai_findings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid INTEGER NOT NULL,
            finding TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('present', 'absent', 'uncertain')),
            laterality TEXT NOT NULL CHECK (laterality IN ('left', 'right', 'bilateral', 'unspecified')),
            evidence_sentence TEXT NOT NULL,
            section TEXT NOT NULL,
            matched_term TEXT NOT NULL,
            span_start INTEGER NOT NULL,
            span_end INTEGER NOT NULL,
            is_template_normal INTEGER NOT NULL DEFAULT 0,
            is_past_mention INTEGER NOT NULL DEFAULT 0,
            extractor_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (uid) REFERENCES studies(uid)
        );

        CREATE INDEX IF NOT EXISTS idx_ai_findings_uid ON ai_findings(uid);
        CREATE INDEX IF NOT EXISTS idx_ai_findings_finding_status
            ON ai_findings(finding, status, laterality);

        CREATE TABLE IF NOT EXISTS study_findings (
            uid INTEGER NOT NULL,
            finding TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('present', 'absent', 'uncertain', 'conflict')),
            laterality TEXT NOT NULL CHECK (laterality IN ('left', 'right', 'bilateral', 'unspecified')),
            mention_count INTEGER NOT NULL,
            has_contradictory_absent INTEGER NOT NULL DEFAULT 0,
            extractor_version TEXT NOT NULL,
            PRIMARY KEY (uid, finding),
            FOREIGN KEY (uid) REFERENCES studies(uid)
        );

        CREATE INDEX IF NOT EXISTS idx_study_findings_lookup
            ON study_findings(finding, status, laterality);

        CREATE TABLE IF NOT EXISTS approved_labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ai_finding_id INTEGER NOT NULL,
            uid INTEGER NOT NULL,
            finding TEXT NOT NULL,
            decision TEXT NOT NULL CHECK (decision IN ('accepted', 'rejected')),
            reviewer_name TEXT NOT NULL,
            notes TEXT DEFAULT '',
            reviewed_at TEXT NOT NULL,
            FOREIGN KEY (ai_finding_id) REFERENCES ai_findings(id),
            FOREIGN KEY (uid) REFERENCES studies(uid)
        );

        CREATE INDEX IF NOT EXISTS idx_approved_labels_ai_id
            ON approved_labels(ai_finding_id);
        CREATE INDEX IF NOT EXISTS idx_approved_labels_uid
            ON approved_labels(uid);
        """
    )
    conn.commit()


def replace_studies_and_ai_findings(
    conn: sqlite3.Connection,
    studies: list[dict[str, Any]],
    mentions: list[dict[str, Any]],
) -> None:
    """Populate studies, ai_findings, and aggregated study_findings freshly."""
    from src.extract import aggregate_study_findings

    now = datetime.now(timezone.utc).isoformat()
    mentions_by_uid: dict[int, list[dict[str, Any]]] = {}
    for m in mentions:
        mentions_by_uid.setdefault(int(m["uid"]), []).append(m)

    study_finding_rows: list[tuple[Any, ...]] = []
    for uid, uid_mentions in mentions_by_uid.items():
        agg = aggregate_study_findings(uid_mentions)
        for finding, info in agg.items():
            study_finding_rows.append(
                (
                    uid,
                    finding,
                    info["status"],
                    info["laterality"],
                    int(info["mention_count"]),
                    1 if info["has_contradictory_absent"] else 0,
                    info["extractor_version"],
                )
            )

    with conn:
        # Clear dependent tables in FK-safe order when rebuilding extraction from scratch.
        conn.execute("DELETE FROM approved_labels;")
        conn.execute("DELETE FROM study_findings;")
        conn.execute("DELETE FROM ai_findings;")
        conn.execute("DELETE FROM studies;")

        conn.executemany(
            """
            INSERT INTO studies (
                uid, clean_text, findings, impression, has_report_text,
                has_xxxx, default_image, default_projection, thumbnail_rel_path,
                num_images, num_sentences
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    int(s["uid"]),
                    s["clean_text"],
                    s.get("findings", ""),
                    s.get("impression", ""),
                    1 if s.get("has_report_text", True) else 0,
                    1 if s.get("has_xxxx", False) else 0,
                    s.get("default_image"),
                    s.get("default_projection"),
                    s.get("thumbnail_rel_path"),
                    int(s.get("num_images", 0)),
                    int(s.get("num_sentences", 0)),
                )
                for s in studies
            ],
        )

        conn.executemany(
            """
            INSERT INTO ai_findings (
                uid, finding, status, laterality, evidence_sentence, section,
                matched_term, span_start, span_end, is_template_normal,
                is_past_mention, extractor_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    int(m["uid"]),
                    m["finding"],
                    m["status"],
                    m["laterality"],
                    m["evidence_sentence"],
                    m["section"],
                    m["matched_term"],
                    int(m["span_start"]),
                    int(m["span_end"]),
                    1 if m.get("is_template_normal", False) else 0,
                    1 if m.get("is_past_mention", False) else 0,
                    m["extractor_version"],
                    now,
                )
                for m in mentions
            ],
        )

        conn.executemany(
            """
            INSERT INTO study_findings (
                uid, finding, status, laterality, mention_count,
                has_contradictory_absent, extractor_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            study_finding_rows,
        )


def get_study_finding_counts(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return study-level aggregated counts per finding and status."""
    rows = conn.execute(
        """
        SELECT
            finding,
            status,
            COUNT(*) AS study_count,
            SUM(has_contradictory_absent) AS present_with_absent_count
        FROM study_findings
        GROUP BY finding, status
        ORDER BY finding, status
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_finding_status_counts(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return mention counts and unique-study counts grouped by finding and status."""
    rows = conn.execute(
        """
        SELECT
            finding,
            status,
            COUNT(*) AS mention_count,
            COUNT(DISTINCT uid) AS study_count
        FROM ai_findings
        GROUP BY finding, status
        ORDER BY finding, status
        """
    ).fetchall()
    return [dict(r) for r in rows]


def record_review_decision(
    conn: sqlite3.Connection,
    ai_finding_id: int,
    decision: str,
    reviewer_name: str,
    notes: str = "",
) -> int:
    """Insert a human review decision into approved_labels without touching ai_findings."""
    if decision not in ("accepted", "rejected"):
        raise ValueError(f"Invalid decision: {decision!r}")

    row = conn.execute(
        "SELECT uid, finding FROM ai_findings WHERE id = ?", (ai_finding_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"ai_finding_id={ai_finding_id} does not exist")

    now = datetime.now(timezone.utc).isoformat()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO approved_labels (
                ai_finding_id, uid, finding, decision, reviewer_name, notes, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ai_finding_id,
                int(row["uid"]),
                row["finding"],
                decision,
                reviewer_name.strip() or "reviewer",
                notes.strip(),
                now,
            ),
        )
        return int(cur.lastrowid)


def get_latest_reviews_for_uids(
    conn: sqlite3.Connection, uids: list[int]
) -> dict[int, dict[str, Any]]:
    """Return {ai_finding_id: latest approved_labels row} for the given study uids."""
    if not uids:
        return {}
    placeholders = ",".join("?" for _ in uids)
    rows = conn.execute(
        f"""
        SELECT al.id, al.ai_finding_id, al.uid, al.finding, al.decision,
               al.reviewer_name, al.notes, al.reviewed_at
        FROM approved_labels al
        INNER JOIN (
            SELECT ai_finding_id, MAX(id) AS max_id
            FROM approved_labels
            WHERE uid IN ({placeholders})
            GROUP BY ai_finding_id
        ) latest ON al.id = latest.max_id
        """,
        [int(u) for u in uids],
    ).fetchall()
    return {int(r["ai_finding_id"]): dict(r) for r in rows}


def get_recent_approved_labels(
    conn: sqlite3.Connection, limit: int = 50
) -> list[dict[str, Any]]:
    """Return recent human decisions from approved_labels (separate from ai_findings)."""
    rows = conn.execute(
        """
        SELECT
            al.id AS review_id,
            al.ai_finding_id,
            al.uid,
            al.finding,
            af.status AS ai_status,
            af.laterality AS ai_laterality,
            al.decision,
            al.reviewer_name,
            al.notes,
            al.reviewed_at
        FROM approved_labels al
        JOIN ai_findings af ON af.id = al.ai_finding_id
        ORDER BY al.id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    return [dict(r) for r in rows]
