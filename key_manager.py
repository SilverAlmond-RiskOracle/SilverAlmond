"""
key_manager.py — API key management with SQLite backend.

Stores hashed API keys with metadata (owner, tier, creation date, revocation).
Falls back to the SILVER_ALMOND_API_KEYS env var when no database is configured.

Usage (programmatic):
    from key_manager import create_key, validate_key, revoke_key, list_keys

    raw_key = create_key(owner="acme-corp", tier="standard")
    print(f"Your API key: {raw_key}")  # only shown once

    is_valid = validate_key(raw_key)  # True

    revoke_key(raw_key)
    validate_key(raw_key)  # False

Usage (CLI):
    uv run python key_manager.py create --owner acme-corp --tier standard
    uv run python key_manager.py list
    uv run python key_manager.py revoke <key>

Set SILVER_ALMOND_KEY_DB to a path (default: keys.db) to enable.
If the DB file does not exist, it is created automatically.

When SILVER_ALMOND_KEY_DB is empty and SILVER_ALMOND_API_KEYS is set,
the env var keys are used as a fallback (legacy mode).
"""

import hashlib
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from typing import Optional

_DB_PATH = os.getenv("SILVER_ALMOND_KEY_DB", "keys.db")
_ENV_KEYS = os.getenv("SILVER_ALMOND_API_KEYS", "")

# ── Database ─────────────────────────────────────────────────────────────────

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    key_hash    TEXT    NOT NULL UNIQUE,
    key_prefix  TEXT    NOT NULL,
    owner       TEXT    NOT NULL DEFAULT '',
    tier        TEXT    NOT NULL DEFAULT 'standard',
    created_at  TEXT    NOT NULL,
    revoked_at  TEXT
);
"""


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(_CREATE_TABLE)
    conn.commit()
    return conn


def _db_available() -> bool:
    """Check if we should use DB-backed keys (explicit DB path set or file exists)."""
    return bool(os.getenv("SILVER_ALMOND_KEY_DB")) or os.path.exists(_DB_PATH)


# ── Public API ───────────────────────────────────────────────────────────────


def create_key(owner: str = "", tier: str = "standard") -> str:
    """
    Generate a new API key, store its hash in the database, and return the raw key.

    The raw key is only available at creation time — it is never stored.
    """
    raw_key = f"sa-{secrets.token_hex(24)}"
    key_hash = _hash_key(raw_key)
    key_prefix = raw_key[:10] + "..."

    db = _get_db()
    try:
        db.execute(
            "INSERT INTO api_keys (key_hash, key_prefix, owner, tier, created_at) VALUES (?, ?, ?, ?, ?)",
            (key_hash, key_prefix, owner, tier, datetime.now(timezone.utc).isoformat()),
        )
        db.commit()
    finally:
        db.close()

    return raw_key


def validate_key(raw_key: str) -> bool:
    """Check if a raw API key is valid (exists and not revoked)."""
    # Try DB first if available
    if _db_available():
        key_hash = _hash_key(raw_key)
        db = _get_db()
        try:
            row = db.execute(
                "SELECT revoked_at FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        finally:
            db.close()

        if row is not None:
            return row["revoked_at"] is None

    # Fallback: env var keys (legacy mode)
    env_keys_raw = os.getenv("SILVER_ALMOND_API_KEYS", "")
    if env_keys_raw:
        env_keys = {k.strip() for k in env_keys_raw.split(",") if k.strip()}
        return raw_key in env_keys

    return False


def revoke_key(raw_key: str) -> bool:
    """Revoke an API key. Returns True if the key was found and revoked."""
    key_hash = _hash_key(raw_key)
    db = _get_db()
    try:
        cursor = db.execute(
            "UPDATE api_keys SET revoked_at = ? WHERE key_hash = ? AND revoked_at IS NULL",
            (datetime.now(timezone.utc).isoformat(), key_hash),
        )
        db.commit()
        return cursor.rowcount > 0
    finally:
        db.close()


def list_keys() -> list:
    """List all API keys (prefix only — raw key is never stored)."""
    if not _db_available():
        return [
            {"key_prefix": k[:10] + "...", "owner": "env", "tier": "default"} for k in _ENV_KEYS.split(",") if k.strip()
        ]

    db = _get_db()
    try:
        rows = db.execute(
            "SELECT key_prefix, owner, tier, created_at, revoked_at FROM api_keys ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        db.close()


def get_key_tier(raw_key: str) -> Optional[str]:
    """Get the rate-limit tier for a key. Returns None if key is invalid."""
    if _db_available():
        key_hash = _hash_key(raw_key)
        db = _get_db()
        try:
            row = db.execute(
                "SELECT tier FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,),
            ).fetchone()
        finally:
            db.close()
        if row:
            return row["tier"]
    return None


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Silver Almond API Key Manager")
    sub = parser.add_subparsers(dest="command")

    create_p = sub.add_parser("create", help="Create a new API key")
    create_p.add_argument("--owner", default="", help="Key owner name")
    create_p.add_argument(
        "--tier", default="standard", choices=["standard", "premium", "internal"], help="Rate limit tier"
    )

    sub.add_parser("list", help="List all API keys")

    revoke_p = sub.add_parser("revoke", help="Revoke an API key")
    revoke_p.add_argument("key", help="The raw API key to revoke")

    args = parser.parse_args()

    if args.command == "create":
        key = create_key(owner=args.owner, tier=args.tier)
        print(f"Created API key (save this — it won't be shown again):\n  {key}")
    elif args.command == "list":
        keys = list_keys()
        if not keys:
            print("No API keys found.")
        for k in keys:
            status = "REVOKED" if k.get("revoked_at") else "active"
            print(f"  {k['key_prefix']:16s}  owner={k.get('owner', ''):20s}  tier={k.get('tier', ''):10s}  {status}")
    elif args.command == "revoke":
        if revoke_key(args.key):
            print("Key revoked.")
        else:
            print("Key not found or already revoked.")
    else:
        parser.print_help()
