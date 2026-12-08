"""SQLite persistence and immutability layer for NammaHelp."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(__file__).resolve().parent / "nammahelp.db"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
POLICE_DOMAINS = ("@ksp.gov.in", "@police.gov.in")

SLA_DELTAS = {
    "CRITICAL": timedelta(hours=24),
    "HIGH": timedelta(hours=72),
    "NORMAL": timedelta(days=7),
}

CLOSED_STATUSES = {"Resolved", "Closed"}


def _get_connection(db_path: str | os.PathLike[str] = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection with Row factory, timeout, and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def _db_session(db_path: str | os.PathLike[str] = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on clean exit, rolls back on error, and always closes."""
    conn = _get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _calculate_sla_deadline(created_at: datetime, priority: str) -> str:
    """Compute the SLA deadline timestamp string based on complaint priority."""
    normalized = (priority or "NORMAL").strip().upper()
    delta = SLA_DELTAS.get(normalized, SLA_DELTAS["NORMAL"])
    return (created_at + delta).strftime(TIMESTAMP_FORMAT)


def _generate_unique_tracking_id(conn: sqlite3.Connection) -> str:
    """Generate a unique NH-2026-XXXX tracking identifier."""
    for _ in range(500):
        candidate = f"NH-2026-{random.randint(1000, 9999)}"
        exists = conn.execute(
            "SELECT 1 FROM complaints WHERE tracking_id = ?",
            (candidate,),
        ).fetchone()
        if not exists:
            return candidate
    raise RuntimeError("Unable to generate a unique tracking ID.")


def hash_password(password: str) -> str:
    """Return the SHA-256 hex digest for a plaintext password."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def determine_role_from_email(email: str) -> str:
    """Assign 'police' for @ksp.gov.in or @police.gov.in emails, else 'citizen'."""
    clean_email = email.strip().lower()
    if clean_email.endswith(POLICE_DOMAINS):
        return "police"
    return "citizen"


SEEDED_OFFICER_BY_ID = {
    "NH-2026-1001": "Inspector Rao",
    "NH-2026-1002": "Unassigned",
    "NH-2026-1003": "SI Priya Nair",
    "NH-2026-1004": "Unassigned",
    "NH-2026-1005": "Inspector Karthik",
    "NH-2026-1006": "Inspector Karthik",
}

DEFAULT_OFFICER_ROSTER = [
    "Unassigned",
    "Inspector Rao",
    "SI Priya Nair",
    "Inspector Karthik",
    "Inspector Kavitha R.",
    "SI Mahesh Babu",
]


def init_db(db_path: str | os.PathLike[str] = DB_PATH) -> None:
    """Initialize SQLite tables, immutability triggers, and seed data if empty."""
    with _db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS complaints (
                tracking_id TEXT PRIMARY KEY,
                citizen_name TEXT,
                citizen_email TEXT DEFAULT '',
                phone TEXT,
                location TEXT,
                incident_date TEXT,
                raw_text TEXT,
                formal_text TEXT,
                ai_summary TEXT,
                ai_category TEXT,
                bns_ipc_code TEXT,
                verified_bns TEXT,
                priority TEXT,
                sla_deadline TEXT,
                status TEXT,
                created_at TEXT,
                assigned_officer TEXT DEFAULT 'Unassigned'
            );

            CREATE TABLE IF NOT EXISTS case_updates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tracking_id TEXT,
                update_text TEXT,
                updated_by TEXT,
                timestamp TEXT,
                FOREIGN KEY (tracking_id) REFERENCES complaints(tracking_id)
            );
            """
        )

        # Migrate existing DBs that predate assigned_officer or citizen_email
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(complaints)").fetchall()
        }
        migrated_officer_col = False
        if "assigned_officer" not in columns:
            conn.execute(
                "ALTER TABLE complaints ADD COLUMN assigned_officer TEXT DEFAULT 'Unassigned';"
            )
            migrated_officer_col = True
        if "citizen_email" not in columns:
            conn.execute(
                "ALTER TABLE complaints ADD COLUMN citizen_email TEXT DEFAULT '';"
            )

        # Always refresh update trigger so assigned_officer is permitted alongside verified_bns and status
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS enforce_complaints_immutability_update;

            CREATE TRIGGER enforce_complaints_immutability_update
            BEFORE UPDATE ON complaints
            FOR EACH ROW
            WHEN (
                OLD.tracking_id IS NOT NEW.tracking_id OR
                OLD.citizen_name IS NOT NEW.citizen_name OR
                OLD.citizen_email IS NOT NEW.citizen_email OR
                OLD.phone IS NOT NEW.phone OR
                OLD.location IS NOT NEW.location OR
                OLD.incident_date IS NOT NEW.incident_date OR
                OLD.raw_text IS NOT NEW.raw_text OR
                OLD.formal_text IS NOT NEW.formal_text OR
                OLD.ai_summary IS NOT NEW.ai_summary OR
                OLD.ai_category IS NOT NEW.ai_category OR
                OLD.bns_ipc_code IS NOT NEW.bns_ipc_code OR
                OLD.priority IS NOT NEW.priority OR
                OLD.sla_deadline IS NOT NEW.sla_deadline OR
                OLD.created_at IS NOT NEW.created_at
            )
            BEGIN
                SELECT RAISE(ABORT, 'Original complaint data is immutable');
            END;

            CREATE TRIGGER IF NOT EXISTS enforce_complaints_immutability_delete
            BEFORE DELETE ON complaints
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'Original complaint data is immutable');
            END;

            CREATE TRIGGER IF NOT EXISTS enforce_case_updates_immutability_update
            BEFORE UPDATE ON case_updates
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'Audit log entries cannot be modified');
            END;

            CREATE TRIGGER IF NOT EXISTS enforce_case_updates_immutability_delete
            BEFORE DELETE ON case_updates
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'Audit log entries cannot be deleted');
            END;
            """
        )

        if migrated_officer_col:
            for tid, officer in SEEDED_OFFICER_BY_ID.items():
                conn.execute(
                    "UPDATE complaints SET assigned_officer = ? WHERE tracking_id = ?",
                    (officer, tid),
                )
            conn.execute(
                "UPDATE complaints SET assigned_officer = 'Unassigned' WHERE assigned_officer IS NULL"
            )

        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            _seed_default_users(conn)


def seed_sample_complaints(db_path: str | os.PathLike[str] = DB_PATH) -> None:
    """Explicitly seed sample Bengaluru complaints into an empty database (not called by init_db)."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
        if row_count == 0:
            _seed_initial_complaints(conn)


def _seed_default_users(conn: sqlite3.Connection) -> None:
    """Seed the two default demo accounts into the users table."""
    demo_users = [
        ("rahul.k@gmail.com", "Rahul K.", hash_password("Citizen@123"), "citizen"),
        ("inspector.rao@ksp.gov.in", "Inspector Rao", hash_password("Police@123"), "police"),
    ]
    conn.executemany(
        """
        INSERT INTO users (email, full_name, password_hash, role)
        VALUES (?, ?, ?, ?)
        """,
        demo_users,
    )


def _seed_initial_complaints(conn: sqlite3.Connection) -> None:
    """Seed 6 realistic Bengaluru complaints and initial audit trail entries."""
    now = datetime.now()

    c1_created = now - timedelta(hours=3)
    c2_created = now - timedelta(hours=96)  # HIGH (+72h SLA) -> 24h overdue
    c3_created = now - timedelta(hours=14)
    c4_created = now - timedelta(days=2)
    c5_created = now - timedelta(days=3)
    c6_created = now - timedelta(days=6)

    seeded_complaints = [
        {
            "tracking_id": "NH-2026-1001",
            "citizen_name": "Rohan Kulkarni",
            "phone": "+91-9845011223",
            "location": "Koramangala 4th Block, near Sony World Signal, Bengaluru",
            "incident_date": c1_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "Two men on a black Pulsar bike stopped me near Sony World Signal around 9 PM, "
                "showed a knife, hit me on the shoulder, and snatched my gold chain and wallet."
            ),
            "formal_text": (
                "To the Station House Officer, Koramangala Police Station, Bengaluru. "
                "I, Rohan Kulkarni, hereby report that at approximately 21:00 hours near Sony World Signal, "
                "Koramangala 4th Block, two unidentified individuals riding a black Pulsar motorcycle intercepted me, "
                "threatened me with a sharp weapon (knife), inflicted physical assault on my shoulder, and forcibly "
                "robbed my gold chain and wallet. Kindly register an FIR and initiate urgent investigation."
            ),
            "ai_summary": "Armed robbery and physical assault with a knife by two bike-borne assailants in Koramangala.",
            "ai_category": "Robbery / Armed Assault",
            "bns_ipc_code": "BNS 309(6) / IPC 394",
            "verified_bns": "BNS 309(6) / IPC 394",
            "priority": "CRITICAL",
            "sla_deadline": _calculate_sla_deadline(c1_created, "CRITICAL"),
            "status": "Under Investigation",
            "created_at": c1_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: CRITICAL.",
                    "System (Citizen Portal)",
                    c1_created.strftime(TIMESTAMP_FORMAT),
                ),
                (
                    "Verified BNS 309(6) / IPC 394. Patrol team dispatched to Sony World Signal; CCTV footage from BBMP junction camera requested.",
                    "Inspector Kavitha R.",
                    (c1_created + timedelta(minutes=45)).strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
        {
            "tracking_id": "NH-2026-1002",
            "citizen_name": "Ananya Deshmukh",
            "phone": "+91-9900234567",
            "location": "Whitefield, ITPL Main Road, Bengaluru",
            "incident_date": c2_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "Someone called pretending to be from my bank KYC team, sent a link on WhatsApp, "
                "and within 5 minutes Rs 85,000 was debited from my SBI account via UPI."
            ),
            "formal_text": (
                "To the Station House Officer, Whitefield CEN Police Station, Bengaluru. "
                "I, Ananya Deshmukh, report an incident of online financial fraud wherein an unknown caller "
                "impersonating bank KYC personnel sent a fraudulent phishing link via WhatsApp, resulting in "
                "unauthorized UPI debits totaling INR 85,000 from my SBI savings account. I request immediate "
                "account freeze coordination and cybercrime investigation."
            ),
            "ai_summary": "UPI phishing fraud of INR 85,000 by impersonator posing as bank KYC support in Whitefield.",
            "ai_category": "Cybercrime / Financial Fraud",
            "bns_ipc_code": "BNS 318(4) / IPC 420 & IT Act 66D",
            "verified_bns": "Pending Verification",
            "priority": "HIGH",
            "sla_deadline": _calculate_sla_deadline(c2_created, "HIGH"),
            "status": "Submitted",
            "created_at": c2_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: HIGH.",
                    "System (Citizen Portal)",
                    c2_created.strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
        {
            "tracking_id": "NH-2026-1003",
            "citizen_name": "Karthik Gowda",
            "phone": "+91-9741188990",
            "location": "Indiranagar Metro Station Parking, 100 Feet Road, Bengaluru",
            "incident_date": c3_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "I parked my Honda Activa KA-03-JQ-4821 outside Indiranagar metro station at 8 AM. "
                "When I returned at 6:30 PM, the scooter was missing."
            ),
            "formal_text": (
                "To the Station House Officer, Indiranagar Police Station, Bengaluru. "
                "I, Karthik Gowda, report the theft of my two-wheeler, a Honda Activa bearing registration "
                "KA-03-JQ-4821, which was parked near Indiranagar Metro Station on 100 Feet Road at 08:00 hours "
                "and discovered stolen at 18:30 hours. Kindly trace the vehicle and take necessary legal action."
            ),
            "ai_summary": "Two-wheeler (Honda Activa KA-03-JQ-4821) stolen from Indiranagar Metro Station parking.",
            "ai_category": "Vehicle Theft",
            "bns_ipc_code": "BNS 303(2) / IPC 379",
            "verified_bns": "BNS 303(2) / IPC 379",
            "priority": "HIGH",
            "sla_deadline": _calculate_sla_deadline(c3_created, "HIGH"),
            "status": "FIR Registered",
            "created_at": c3_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: HIGH.",
                    "System (Citizen Portal)",
                    c3_created.strftime(TIMESTAMP_FORMAT),
                ),
                (
                    "Verified BNS 303(2) / IPC 379. FIR registered; vehicle registration circulated to Bengaluru Traffic Police ANPR alerts.",
                    "SI Mahesh Babu",
                    (c3_created + timedelta(hours=3)).strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
        {
            "tracking_id": "NH-2026-1004",
            "citizen_name": "Meera Nair",
            "phone": "+91-9611445522",
            "location": "Kempegowda Bus Station (Majestic), Platform 12, Bengaluru",
            "incident_date": c4_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "While boarding a crowded BMTC Volvo bus at Majestic Platform 12, someone pickpocketed "
                "my Samsung Galaxy phone from my handbag."
            ),
            "formal_text": (
                "To the Station House Officer, Upparpet Police Station, Bengaluru. "
                "I, Meera Nair, state that while boarding a crowded BMTC bus at Kempegowda Bus Station, "
                "Platform 12, an unknown person committed theft of my Samsung Galaxy mobile phone from my handbag. "
                "I request assistance in blocking the IMEI via CEIR and recovering the device."
            ),
            "ai_summary": "Mobile phone pickpocketing reported at Majestic Bus Station Platform 12.",
            "ai_category": "Theft / Pickpocketing",
            "bns_ipc_code": "BNS 303(2) / IPC 379",
            "verified_bns": "Pending Verification",
            "priority": "NORMAL",
            "sla_deadline": _calculate_sla_deadline(c4_created, "NORMAL"),
            "status": "Submitted",
            "created_at": c4_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: NORMAL.",
                    "System (Citizen Portal)",
                    c4_created.strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
        {
            "tracking_id": "NH-2026-1005",
            "citizen_name": "Suresh Hegde",
            "phone": "+91-9448077661",
            "location": "Jayanagar 4th Block, 11th Main Road, Bengaluru",
            "incident_date": c5_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "My neighbor has been dumping construction debris in front of my gate and verbally "
                "threatened my elderly parents when we asked him to clear it."
            ),
            "formal_text": (
                "To the Station House Officer, Jayanagar Police Station, Bengaluru. "
                "I, Suresh Hegde, resident of Jayanagar 4th Block, submit that my neighbor has repeatedly "
                "obstructed our entrance by dumping construction debris and issued verbal threats of harm "
                "toward my elderly parents upon objection. Kindly intervene and prevent breach of peace."
            ),
            "ai_summary": "Neighbor dispute involving gate obstruction and criminal intimidation of elderly residents in Jayanagar.",
            "ai_category": "Criminal Intimidation / Harassment",
            "bns_ipc_code": "BNS 351(2) / IPC 506",
            "verified_bns": "BNS 351(2) / IPC 506",
            "priority": "NORMAL",
            "sla_deadline": _calculate_sla_deadline(c5_created, "NORMAL"),
            "status": "Under Investigation",
            "created_at": c5_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: NORMAL.",
                    "System (Citizen Portal)",
                    c5_created.strftime(TIMESTAMP_FORMAT),
                ),
                (
                    "Beat constable visited 11th Main Road, Jayanagar; both parties summoned for station counseling and debris clearance notice issued.",
                    "ASI Prakash Rao",
                    (c5_created + timedelta(days=1)).strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
        {
            "tracking_id": "NH-2026-1006",
            "citizen_name": "Deepak Venkatesh",
            "phone": "+91-9886512340",
            "location": "Malleshwaram 8th Cross, Sampige Road, Bengaluru",
            "incident_date": c6_created.strftime("%Y-%m-%d"),
            "raw_text": (
                "Last night someone threw stones and smashed the rear windshield of my parked car "
                "near Malleshwaram 8th Cross."
            ),
            "formal_text": (
                "To the Station House Officer, Malleshwaram Police Station, Bengaluru. "
                "I, Deepak Venkatesh, report an act of mischief and property damage wherein unknown miscreants "
                "pelted stones and shattered the rear windshield of my parked passenger vehicle near "
                "Malleshwaram 8th Cross during the night. Kindly investigate and take appropriate action."
            ),
            "ai_summary": "Vandalism and damage to parked car windshield at Malleshwaram 8th Cross.",
            "ai_category": "Property Damage / Mischief",
            "bns_ipc_code": "BNS 324(4) / IPC 427",
            "verified_bns": "BNS 324(4) / IPC 427",
            "priority": "NORMAL",
            "sla_deadline": _calculate_sla_deadline(c6_created, "NORMAL"),
            "status": "Resolved",
            "created_at": c6_created.strftime(TIMESTAMP_FORMAT),
            "updates": [
                (
                    "Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: NORMAL.",
                    "System (Citizen Portal)",
                    c6_created.strftime(TIMESTAMP_FORMAT),
                ),
                (
                    "Spot mahazar completed; nearby apartment CCTV reviewed and suspect identified.",
                    "HC Raghavendra S.",
                    (c6_created + timedelta(hours=18)).strftime(TIMESTAMP_FORMAT),
                ),
                (
                    "Suspect apprehended, compensation settled for vehicle repair, and NCR/case report closed.",
                    "Inspector Vinay Kumar",
                    (c6_created + timedelta(days=2)).strftime(TIMESTAMP_FORMAT),
                ),
            ],
        },
    ]

    for item in seeded_complaints:
        assigned_officer = SEEDED_OFFICER_BY_ID.get(item["tracking_id"], "Unassigned")
        conn.execute(
            """
            INSERT INTO complaints (
                tracking_id, citizen_name, phone, location, incident_date,
                raw_text, formal_text, ai_summary, ai_category, bns_ipc_code,
                verified_bns, priority, sla_deadline, status, created_at, assigned_officer
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["tracking_id"],
                item["citizen_name"],
                item["phone"],
                item["location"],
                item["incident_date"],
                item["raw_text"],
                item["formal_text"],
                item["ai_summary"],
                item["ai_category"],
                item["bns_ipc_code"],
                item["verified_bns"],
                item["priority"],
                item["sla_deadline"],
                item["status"],
                item["created_at"],
                assigned_officer,
            ),
        )
        for update_text, updated_by, ts in item["updates"]:
            conn.execute(
                """
                INSERT INTO case_updates (tracking_id, update_text, updated_by, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (item["tracking_id"], update_text, updated_by, ts),
            )


def add_complaint(
    citizen_name: str,
    phone: str,
    location: str,
    incident_date: str,
    raw_text: str,
    formal_text: str,
    ai_summary: str,
    ai_category: str,
    bns_ipc_code: str,
    priority: str,
    citizen_email: str = "",
    db_path: str | os.PathLike[str] = DB_PATH,
) -> str:
    """Insert a new immutable citizen complaint, log initial audit entry, and return tracking_id."""
    init_db(db_path)

    now = datetime.now()
    created_at_str = now.strftime(TIMESTAMP_FORMAT)
    normalized_priority = (priority or "NORMAL").strip().upper()
    if normalized_priority not in SLA_DELTAS:
        normalized_priority = "NORMAL"

    sla_deadline_str = _calculate_sla_deadline(now, normalized_priority)
    status = "Submitted"
    verified_bns = "Pending Verification"
    assigned_officer = "Unassigned"
    clean_email = (citizen_email or "").strip().lower()

    with _db_session(db_path) as conn:
        tracking_id = _generate_unique_tracking_id(conn)
        conn.execute(
            """
            INSERT INTO complaints (
                tracking_id, citizen_name, citizen_email, phone, location, incident_date,
                raw_text, formal_text, ai_summary, ai_category, bns_ipc_code,
                verified_bns, priority, sla_deadline, status, created_at, assigned_officer
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tracking_id,
                citizen_name.strip(),
                clean_email,
                phone.strip(),
                location.strip(),
                incident_date.strip(),
                raw_text.strip(),
                formal_text.strip(),
                ai_summary.strip(),
                ai_category.strip(),
                bns_ipc_code.strip(),
                verified_bns,
                normalized_priority,
                sla_deadline_str,
                status,
                created_at_str,
                assigned_officer,
            ),
        )
        conn.execute(
            """
            INSERT INTO case_updates (tracking_id, update_text, updated_by, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (
                tracking_id,
                f"Complaint submitted by citizen via NammaHelp Portal. Automated triage assigned priority: {normalized_priority}.",
                "System (Citizen Portal)",
                created_at_str,
            ),
        )

    return tracking_id


def get_all_complaints(db_path: str | os.PathLike[str] = DB_PATH) -> list[dict[str, Any]]:
    """Return all complaints ordered with CRITICAL and overdue open cases first."""
    init_db(db_path)
    now_str = datetime.now().strftime(TIMESTAMP_FORMAT)

    with _db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM complaints
            ORDER BY
                CASE WHEN status IN ('Resolved', 'Closed') THEN 1 ELSE 0 END ASC,
                CASE
                    WHEN UPPER(priority) = 'CRITICAL' AND sla_deadline < ? THEN 0
                    WHEN UPPER(priority) = 'CRITICAL' THEN 1
                    WHEN status NOT IN ('Resolved', 'Closed') AND sla_deadline < ? THEN 2
                    WHEN UPPER(priority) = 'HIGH' THEN 3
                    ELSE 4
                END ASC,
                sla_deadline ASC,
                created_at DESC
            """,
            (now_str, now_str),
        ).fetchall()

    return [dict(row) for row in rows]


def get_complaints_by_citizen(
    email: str,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> list[dict[str, Any]]:
    """Return complaints filed by a given citizen email, ordered newest first."""
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return []

    init_db(db_path)
    with _db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM complaints
            WHERE LOWER(COALESCE(citizen_email, '')) = ?
               OR LOWER(citizen_name) LIKE ?
            ORDER BY created_at DESC
            """,
            (clean_email, f"%({clean_email})%"),
        ).fetchall()

    return [dict(row) for row in rows]


def get_complaint_by_id(
    tracking_id: str,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> dict[str, Any] | None:
    """Return complaint details and chronological case_updates for tracking_id, or None."""
    if not tracking_id or not tracking_id.strip():
        return None

    init_db(db_path)
    clean_id = tracking_id.strip().upper()

    with _db_session(db_path) as conn:
        complaint_row = conn.execute(
            "SELECT * FROM complaints WHERE UPPER(tracking_id) = ?",
            (clean_id,),
        ).fetchone()
        if not complaint_row:
            return None

        update_rows = conn.execute(
            """
            SELECT id, tracking_id, update_text, updated_by, timestamp
            FROM case_updates
            WHERE tracking_id = ?
            ORDER BY timestamp ASC, id ASC
            """,
            (complaint_row["tracking_id"],),
        ).fetchall()

    result = dict(complaint_row)
    result["case_updates"] = [dict(row) for row in update_rows]
    return result


def police_verify_and_update(
    tracking_id: str,
    verified_bns: str,
    new_status: str,
    finding_text: str,
    officer_name: str = "Duty Officer",
    assigned_officer: str | None = None,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> None:
    """Update ONLY verified_bns, status, and assigned_officer on complaints, and append an audit entry."""
    init_db(db_path)
    clean_id = tracking_id.strip().upper()
    timestamp_str = datetime.now().strftime(TIMESTAMP_FORMAT)
    clean_bns = verified_bns.strip()
    clean_status = new_status.strip()
    clean_officer = (officer_name or "Duty Officer").strip()
    clean_finding = (finding_text or "").strip()

    with _db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT tracking_id, assigned_officer FROM complaints WHERE UPPER(tracking_id) = ?",
            (clean_id,),
        ).fetchone()
        if not existing:
            raise ValueError(f"Complaint with tracking_id '{tracking_id}' was not found.")

        actual_id = existing["tracking_id"]
        target_assigned = (
            assigned_officer.strip()
            if assigned_officer is not None and assigned_officer.strip()
            else (existing["assigned_officer"] or "Unassigned")
        )

        if not clean_finding:
            clean_finding = (
                f"Status updated to '{clean_status}'; Verified BNS/IPC: '{clean_bns}'; "
                f"Assigned Officer: '{target_assigned}'."
            )

        conn.execute(
            """
            UPDATE complaints
            SET verified_bns = ?, status = ?, assigned_officer = ?
            WHERE tracking_id = ?
            """,
            (clean_bns, clean_status, target_assigned, actual_id),
        )
        conn.execute(
            """
            INSERT INTO case_updates (tracking_id, update_text, updated_by, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (actual_id, clean_finding, clean_officer, timestamp_str),
        )


def get_police_officers(db_path: str | os.PathLike[str] = DB_PATH) -> list[str]:
    """Return an ordered list of available officers combining default roster and registered police users."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        db_officers = [
            row["full_name"]
            for row in conn.execute(
                "SELECT full_name FROM users WHERE role = 'police' ORDER BY full_name ASC"
            ).fetchall()
        ]
        assigned_existing = [
            row["assigned_officer"]
            for row in conn.execute(
                "SELECT DISTINCT assigned_officer FROM complaints WHERE assigned_officer IS NOT NULL"
            ).fetchall()
        ]

    seen: set[str] = set()
    roster: list[str] = []
    for name in [*DEFAULT_OFFICER_ROSTER, *db_officers, *assigned_existing]:
        clean = (name or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            roster.append(clean)
    return roster


def get_monthly_and_officer_stats(db_path: str | os.PathLike[str] = DB_PATH) -> dict[str, Any]:
    """Return current-month crime category counts and officer workload breakdown."""
    init_db(db_path)
    current_month = datetime.now().strftime("%Y-%m")

    with _db_session(db_path) as conn:
        monthly_total = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE substr(created_at, 1, 7) = ?",
            (current_month,),
        ).fetchone()[0]

        monthly_cat_rows = conn.execute(
            """
            SELECT ai_category, COUNT(*) AS case_count
            FROM complaints
            WHERE substr(created_at, 1, 7) = ?
            GROUP BY ai_category
            ORDER BY case_count DESC, ai_category ASC
            """,
            (current_month,),
        ).fetchall()

        workload_rows = conn.execute(
            """
            SELECT
                COALESCE(NULLIF(TRIM(assigned_officer), ''), 'Unassigned') AS assigned_officer,
                tracking_id,
                ai_category,
                priority,
                status,
                sla_deadline,
                created_at
            FROM complaints
            ORDER BY
                CASE WHEN COALESCE(NULLIF(TRIM(assigned_officer), ''), 'Unassigned') = 'Unassigned' THEN 1 ELSE 0 END ASC,
                assigned_officer ASC,
                CASE WHEN status IN ('Resolved', 'Closed') THEN 1 ELSE 0 END ASC,
                CASE UPPER(priority)
                    WHEN 'CRITICAL' THEN 0
                    WHEN 'HIGH' THEN 1
                    ELSE 2
                END ASC,
                created_at DESC
            """
        ).fetchall()

    officer_groups: dict[str, dict[str, Any]] = {}
    workload_list: list[dict[str, Any]] = []
    for row in workload_rows:
        item = dict(row)
        workload_list.append(item)
        officer = item["assigned_officer"]
        if officer not in officer_groups:
            officer_groups[officer] = {
                "assigned_officer": officer,
                "total_cases": 0,
                "open_cases": 0,
                "tracking_ids": [],
            }
        officer_groups[officer]["total_cases"] += 1
        if item["status"] not in CLOSED_STATUSES:
            officer_groups[officer]["open_cases"] += 1
        officer_groups[officer]["tracking_ids"].append(item["tracking_id"])

    return {
        "current_month": current_month,
        "monthly_total": int(monthly_total),
        "monthly_by_category": [dict(r) for r in monthly_cat_rows],
        "officer_workload": workload_list,
        "officer_summary": list(officer_groups.values()),
    }


def register_user(
    full_name: str,
    email: str,
    password: str,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> dict[str, str]:
    """Create a new user account with SHA-256 password hash and email-derived role."""
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    if not clean_name:
        raise ValueError("Full name is required.")
    if not clean_email or "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    init_db(db_path)
    role = determine_role_from_email(clean_email)
    pw_hash = hash_password(password)

    with _db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT 1 FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if existing:
            raise ValueError(f"An account with email '{clean_email}' is already registered.")

        conn.execute(
            """
            INSERT INTO users (email, full_name, password_hash, role)
            VALUES (?, ?, ?, ?)
            """,
            (clean_email, clean_name, pw_hash, role),
        )

    return {
        "email": clean_email,
        "full_name": clean_name,
        "role": role,
    }


def authenticate_user(
    email: str,
    password: str,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> dict[str, str] | None:
    """Verify email and SHA-256 password against users table; return user dict or None."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return None

    init_db(db_path)
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT email, full_name, password_hash, role FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()

    if not row:
        return None

    expected_hash = hash_password(password)
    if not hmac.compare_digest(row["password_hash"], expected_hash):
        return None

    return {
        "email": row["email"],
        "full_name": row["full_name"],
        "role": row["role"],
    }


def get_user_by_email(
    email: str,
    db_path: str | os.PathLike[str] = DB_PATH,
) -> dict[str, str] | None:
    """Return non-sensitive user profile dict for session restoration by email, or None."""
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return None

    init_db(db_path)
    with _db_session(db_path) as conn:
        row = conn.execute(
            "SELECT email, full_name, role FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()

    if not row:
        return None

    return {
        "email": row["email"],
        "full_name": row["full_name"],
        "role": row["role"],
    }
