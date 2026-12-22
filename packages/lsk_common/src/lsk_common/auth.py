"""OIDC-compatible JWT authentication and RBAC helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from lsk_common.config import get_settings
from lsk_common.states import ROLE_RANK, Role

bearer_scheme = HTTPBearer(auto_error=False)

# Local development identities. Production deployments must use an external IdP.
LOCAL_USERS: dict[str, dict[str, str]] = {
    "viewer": {"password": "viewer-local", "role": Role.VIEWER.value, "team": "platform"},
    "developer": {"password": "developer-local", "role": Role.DEVELOPER.value, "team": "risk"},
    "approver": {"password": "approver-local", "role": Role.APPROVER.value, "team": "governance"},
    "admin": {"password": "admin-local", "role": Role.ADMIN.value, "team": "platform"},
}


@dataclass(frozen=True)
class Principal:
    username: str
    role: Role
    team: str

    def has_at_least(self, required: Role) -> bool:
        return ROLE_RANK[self.role] >= ROLE_RANK[required]


def authenticate_local(username: str, password: str) -> Principal:
    record = LOCAL_USERS.get(username)
    if record is None or record["password"] != password:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid credentials")
    return Principal(username=username, role=Role(record["role"]), team=record["team"])


def issue_token(principal: Principal) -> dict[str, Any]:
    settings = get_settings()
    now = int(time.time())
    payload = {
        "sub": principal.username,
        "role": principal.role.value,
        "team": principal.team,
        "iss": settings.lsk_jwt_issuer,
        "aud": settings.lsk_jwt_audience,
        "iat": now,
        "exp": now + settings.lsk_token_ttl_seconds,
        "token_use": "access",
    }
    token = jwt.encode(payload, settings.lsk_jwt_secret, algorithm="HS256")
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.lsk_token_ttl_seconds,
        "role": principal.role.value,
        "team": principal.team,
    }


def decode_token(token: str) -> Principal:
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.lsk_jwt_secret,
            algorithms=["HS256"],
            audience=settings.lsk_jwt_audience,
            issuer=settings.lsk_jwt_issuer,
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid token") from exc
    try:
        return Principal(
            username=str(payload["sub"]),
            role=Role(payload["role"]),
            team=str(payload.get("team", "unknown")),
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="malformed token") from exc


def get_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing bearer token")
    return decode_token(credentials.credentials)


def require_role(required: Role) -> Callable[[Principal], Principal]:
    def _dependency(principal: Principal = Depends(get_principal)) -> Principal:
        if not principal.has_at_least(required):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"role {required.value} required",
            )
        return principal

    return _dependency
