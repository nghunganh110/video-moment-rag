"""Multi-tenant HS256 JWT authentication with single-user local-dev compatibility.

Modes (controlled by `AUTH_MODE` env var):
  - `single_user` (default): local dev convenience; falls back to `SINGLE_USER_ID`,
    while still honoring a valid `Authorization: Bearer <jwt>` when supplied.
  - `jwt`: strict multi-tenant mode; every request must carry a valid, unexpired
    HS256 Bearer JWT signed with `JWT_SECRET`, and the verified `sub` claim becomes
    the tenant `user_id` scoping every Postgres row, Qdrant filter, and object key.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from typing import Any

from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel

from .. import config

_USER_ID = re.compile(r"[^/\\\x00-\x1f\x7f]{1,128}\Z")
_MEDIA_COOKIE = "ms_media_auth"

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def _auth_mode() -> str:
    return os.getenv("AUTH_MODE", config.AUTH_MODE).strip().lower()


def _jwt_secret(explicit: str | None = None) -> str:
    if explicit is not None:
        return explicit
    return os.getenv("JWT_SECRET", config.JWT_SECRET).strip()


def issue_token(
    user_id: str,
    *,
    name: str | None = None,
    ttl_seconds: int | None = None,
    secret: str | None = None,
) -> str:
    """Mint a signed HS256 JWT for a tenant (`sub` = `user_id`)."""
    key = _jwt_secret(secret)
    if not key:
        raise ValueError("JWT_SECRET must be set to issue tokens")
    uid = user_id.strip()
    if uid in {".", ".."} or not _USER_ID.fullmatch(uid):
        raise ValueError("user_id contains unsupported characters")

    now = int(time.time())
    ttl = int(ttl_seconds if ttl_seconds is not None else config.JWT_TTL_SECONDS)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": uid,
        "name": name or uid,
        "iat": now,
        "exp": now + max(1, ttl),
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_token(token: str, *, secret: str | None = None) -> dict[str, Any]:
    """Verify HS256 signature, expiration, and required `sub` claim."""
    key = _jwt_secret(secret)
    if not key:
        raise HTTPException(status_code=500, detail="JWT_SECRET is not configured on the server")

    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Malformed bearer token")

    h_b64, p_b64, s_b64 = parts
    try:
        header = json.loads(_b64url_decode(h_b64))
        payload = json.loads(_b64url_decode(p_b64))
        provided_sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid token encoding") from exc

    if not isinstance(header, dict) or not isinstance(payload, dict) or header.get("alg") != "HS256":
        raise HTTPException(status_code=401, detail="Unsupported JWT algorithm")

    expected_sig = hmac.new(
        key.encode("utf-8"),
        f"{h_b64}.{p_b64}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise HTTPException(status_code=401, detail="Invalid token signature")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or not math.isfinite(exp) or time.time() >= float(exp):
        raise HTTPException(status_code=401, detail="Token expired")

    sub = str(payload.get("sub") or "").strip()
    if sub in {".", ".."} or not _USER_ID.fullmatch(sub):
        raise HTTPException(status_code=401, detail="Invalid token subject claim")

    return {"user_id": sub, "name": str(payload.get("name") or sub), "exp": int(exp)}


def resolve_request_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """FastAPI dependency returning `{user_id, name, auth_mode}` for the current request."""
    mode = _auth_mode()
    token: str | None = None
    if authorization:
        scheme, _, creds = authorization.partition(" ")
        if scheme.lower() == "bearer" and creds.strip():
            token = creds.strip()

    if mode == "jwt":
        if not token:
            raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <token>")
        claims = verify_token(token)
        return {**claims, "auth_mode": "jwt"}

    # single_user dev mode: honor valid JWT if presented, otherwise default tenant
    if token and _jwt_secret():
        claims = verify_token(token)
        return {**claims, "auth_mode": "jwt"}

    return {
        "user_id": config.SINGLE_USER_ID,
        "name": config.SINGLE_USER_NAME,
        "auth_mode": "single_user",
    }


def resolve_user_id(user: dict[str, Any] = Depends(resolve_request_user)) -> str:
    return str(user["user_id"])


class TokenRequest(BaseModel):
    user_id: str
    name: str | None = None
    ttl_seconds: int | None = None


@router.post("/token")
def create_token(
    req: TokenRequest,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> dict[str, Any]:
    """Mint a tenant JWT (protected by `ADMIN_TOKEN` when configured)."""
    admin_secret = os.getenv("ADMIN_TOKEN", config.ADMIN_TOKEN).strip()
    if _auth_mode() == "jwt" and not admin_secret:
        raise HTTPException(status_code=503, detail="JWT token minting requires ADMIN_TOKEN")
    if admin_secret:
        if not x_admin_token or not hmac.compare_digest(x_admin_token, admin_secret):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token")
    try:
        tok = issue_token(req.user_id, name=req.name, ttl_seconds=req.ttl_seconds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "access_token": tok,
        "token_type": "bearer",
        "user_id": req.user_id.strip(),
    }


@router.get("/me")
def me(user: dict[str, Any] = Depends(resolve_request_user)) -> dict[str, Any]:
    """Return the active tenant identity."""
    return {
        "name": user["name"],
        "user_id": user["user_id"],
        "auth_mode": user["auth_mode"],
    }


def media_user(authorization: str | None = Header(default=None),
               media_token: str | None = Cookie(default=None, alias=_MEDIA_COOKIE)) -> str:
    bearer = authorization or (f"Bearer {media_token}" if media_token and _auth_mode() == "jwt" else None)
    return str(resolve_request_user(bearer)["user_id"])


@router.post("/media-session")
def create_media_session(request: Request, response: Response,
                         authorization: str | None = Header(default=None)) -> dict[str, bool]:
    user = resolve_request_user(authorization)
    if _auth_mode() == "jwt" and authorization:
        response.set_cookie(
            _MEDIA_COOKIE, authorization.partition(" ")[2].strip(), path="/api",
            max_age=max(0, user["exp"] - int(time.time())), httponly=True,
            samesite="strict", secure=request.url.scheme == "https",
        )
    return {"ok": True}


@router.delete("/media-session")
def clear_media_session(response: Response) -> dict[str, bool]:
    response.delete_cookie(_MEDIA_COOKIE, path="/api", httponly=True, samesite="strict")
    return {"ok": True}
