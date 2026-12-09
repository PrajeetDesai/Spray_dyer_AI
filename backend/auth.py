"""Local authentication, password hashing, and role access helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import AUTH_SECRET
from .db import get_conn, utc_now_iso

security = HTTPBearer(auto_error=False)

SEEDED_USERS = [
    ("operator", "Plant Operator (SDP1)", "Operator", "operator123"),
    ("qa", "QA Laboratory Analyst", "QA", "qa123"),
    ("engineer", "Process Engineer", "Engineer", "engineer123"),
    ("manager", "Plant Manager", "Manager", "manager123"),
]


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000).hex()
    return f"{salt_val}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt_val, _ = stored_hash.split("$", 1)
    return hmac.compare_digest(_hash_password(password, salt_val), stored_hash)


def ensure_default_users() -> None:
    with get_conn() as conn:
        for username, full_name, role, raw_pw in SEEDED_USERS:
            existing = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if not existing:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, full_name, role, _hash_password(raw_pw), utc_now_iso()),
                )


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
    }


def create_access_token(user: dict[str, Any], ttl_seconds: int = 86400) -> str:
    payload = {
        "sub": user["username"],
        "full_name": user["full_name"],
        "role": user["role"],
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        b64, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed authentication token") from exc
    expected = hmac.new(AUTH_SECRET.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication signature")
    padded = b64 + "=" * (-len(b64) % 4)
    payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session token expired")
    return payload


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any]:
    if not credentials or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    payload = decode_access_token(credentials.credentials)
    return {
        "username": payload["sub"],
        "full_name": payload["full_name"],
        "role": payload["role"],
    }


def get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any] | None:
    if not credentials or not credentials.credentials:
        return None
    try:
        payload = decode_access_token(credentials.credentials)
        return {
            "username": payload["sub"],
            "full_name": payload["full_name"],
            "role": payload["role"],
        }
    except HTTPException:
        return None
