"""Who is calling the gateway, and how the gateway identifies itself to the API.

With ``FINANCE_AUTH_MODE=off`` (the development default) nothing changes: identity is the client-side ``X-User-Id`` /
``user_id`` as before. With ``on`` (forced by ``ENVIRONMENT=production``) every request must carry a JWT issued by
finance-assistant-api, in the ``fa_session`` cookie or as ``Authorization: Bearer``; the gateway verifies it with the
shared ``FINANCE_AUTH_SECRET`` and ignores whatever user id the client claims in the body or headers.

The signature alone cannot tell a revoked token (logout-all, a deleted personal access token, a disabled user) from a
live one, so the first time a token is seen the gateway asks the API (``GET /api/auth/me`` with that token) and keeps
the answer for a few minutes. Towards the API the gateway signs short-lived ``service`` tokens for the user it acts
for: tool calls during a turn, background jobs (statements, Amazon, bank sync), confirmed actions and the chat
history all outlive the request that started them, so the user's own token is never forwarded.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

COOKIE_NAME = "fa_session"
ALGORITHM = "HS256"
SERVICE_TTL_SECONDS = 300
TOKEN_KINDS = frozenset({"session", "pat", "service"})
CHECK_TTL_SECONDS = 300
# routes a browser or a bank reaches before (or without) a token: health, docs and the bank's redirect back
PUBLIC_PATHS = frozenset(
    {"/health", "/", "/docs", "/openapi.json", "/redoc", "/agent/info", "/banking/callback", "/banking/status",
     "/webhooks/amazon-email"}  # its own shared secret (X-Webhook-Secret), see src.routes.webhooks
)


def auth_mode() -> str:
    """``off`` | ``on``. Production is always ``on``."""
    if os.getenv("ENVIRONMENT", "development").strip().lower() == "production":
        return "on"
    mode = os.getenv("FINANCE_AUTH_MODE", "off").strip().lower()
    return "on" if mode in ("on", "1", "true", "yes", "required") else "off"


def secrets_dir() -> Path:
    return Path(os.getenv("FINANCE_SECRETS_DIR", str(Path.home() / ".finance-assistant" / "secrets")))


def auth_secret() -> str | None:
    """``FINANCE_AUTH_SECRET``, else the secret the API generated for development (same file, same machine)."""
    secret = os.getenv("FINANCE_AUTH_SECRET", "").strip()
    if secret:
        return secret
    path = secrets_dir() / "auth-secret"
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def require_secret() -> str:
    secret = auth_secret()
    if not secret:
        raise RuntimeError(
            "FINANCE_AUTH_MODE=on but no FINANCE_AUTH_SECRET: set the same secret the API uses "
            "(or start the API first in development, it writes ~/.finance-assistant/secrets/auth-secret)"
        )
    return secret


@dataclass
class Identity:
    user_id: str | None
    kind: str  # user | service | legacy | anonymous
    token: str | None = None
    claims: dict[str, Any] | None = None
    is_admin: bool = False

    @property
    def authenticated(self) -> bool:
        return self.kind in ("user", "service")


def decode(token: str, secret: str | None = None) -> dict[str, Any]:
    """The claims of a token signed with our secret; raises ``jwt.InvalidTokenError`` otherwise."""
    claims = jwt.decode(
        token,
        secret or require_secret(),
        algorithms=[ALGORITHM],
        options={"require": ["exp", "sub", "kind"]},
    )
    if claims.get("kind") not in TOKEN_KINDS or not isinstance(claims.get("sub"), str):
        raise jwt.InvalidTokenError("unknown token kind")
    return claims


def service_token(user_id: str | None, ttl: float = SERVICE_TTL_SECONDS) -> str:
    """A token the API trusts for ``user_id`` (``gateway`` when there is none: workspace-level system jobs)."""
    now = int(time.time())
    return jwt.encode(
        {"sub": user_id or "gateway", "kind": "service", "iat": now, "exp": now + int(ttl), "jti": uuid.uuid4().hex},
        require_secret(),
        algorithm=ALGORITHM,
    )


def background_token(user_id: str | None) -> str | None:
    """What the gateway sends the API when it works for ``user_id`` outside the user's own request. None in mode off."""
    if auth_mode() == "off":
        return None
    return service_token(user_id)


def token_from_request(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header[:7].lower() == "bearer " and header[7:].strip():
        return header[7:].strip()
    return request.cookies.get(COOKIE_NAME) or None


def cross_site(request: Request, allowed_origins: list[str]) -> bool:
    """CSRF guard for cookie-authenticated requests: the browser says where the request comes from."""
    site = request.headers.get("sec-fetch-site", "").lower()
    if site in ("same-origin", "none"):
        return False
    origin = request.headers.get("origin", "").rstrip("/")
    if origin and origin in allowed_origins:
        return False
    return True


class TokenChecker:
    """Confirms a token with the API once, then trusts it for ``ttl`` seconds (keyed by ``jti``)."""

    def __init__(self, api_url: str | None = None, ttl: float = CHECK_TTL_SECONDS, transport: Any = None):
        self.api_url = (api_url or os.getenv("FINANCE_API_URL", "http://localhost:8080")).rstrip("/")
        self.ttl = ttl
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(base_url=self.api_url, timeout=5.0, transport=self._transport)
        return self._client

    async def check(self, token: str, claims: dict[str, Any]) -> dict[str, Any]:
        """The API's view of the user behind ``token`` (``/api/auth/me``). Raises 401 when the API refuses it."""
        key = str(claims.get("jti") or token)
        now = time.monotonic()
        hit = self._cache.get(key)
        if hit and now - hit[0] < self.ttl:
            return hit[1]
        try:
            res = await self._http().get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            logger.warning("Cannot confirm a token with the API: %s", exc)
            raise HTTPException(status_code=503, detail="The data service is not reachable") from exc
        if res.status_code in (401, 403):
            self._cache.pop(key, None)
            raise HTTPException(status_code=401, detail="Session expired or revoked: sign in again")
        if res.status_code >= 400:
            raise HTTPException(status_code=503, detail="The data service could not confirm the session")
        user = res.json()
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[key] = (now, user)
        return user

    def forget(self, claims: dict[str, Any]) -> None:
        self._cache.pop(str(claims.get("jti") or ""), None)

    async def aclose(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None


_checker: TokenChecker | None = None


def checker() -> TokenChecker:
    global _checker
    if _checker is None:
        _checker = TokenChecker()
    return _checker


def reset_checker() -> None:
    global _checker
    _checker = None


async def authenticate(request: Request, allowed_origins: list[str]) -> Identity:
    """The identity of a request. In mode ``off`` it is whatever ``X-User-Id`` says (legacy); in mode ``on`` a valid
    token is required (401 otherwise, 403 for a cookie request coming from another site)."""
    if auth_mode() == "off":
        return Identity(request.headers.get("x-user-id") or None, "legacy")
    token = token_from_request(request)
    if not token:
        raise HTTPException(status_code=401, detail="Sign in to use the assistant")
    try:
        claims = decode(token)
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired: sign in again")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid session token")
    if claims["kind"] == "service":
        return Identity(None if claims["sub"] == "gateway" else claims["sub"], "service", token, claims)
    via_cookie = not request.headers.get("authorization", "")[:7].lower() == "bearer "
    if via_cookie and request.method not in ("GET", "HEAD", "OPTIONS") and cross_site(request, allowed_origins):
        raise HTTPException(status_code=403, detail="Cross-site request refused")
    user = await checker().check(token, claims)
    return Identity(str(user.get("id") or claims["sub"]), "user", token, claims, bool(user.get("is_admin")))


def current_identity(request: Request) -> Identity:
    """FastAPI dependency: the identity the middleware attached to the request."""
    identity = getattr(request.state, "identity", None)
    if identity is None:  # a route reached without the middleware (tests mounting a bare router)
        identity = Identity(request.headers.get("x-user-id") or None, "legacy")
    return identity


def effective_user_id(identity: Identity, claimed: str | None) -> str | None:
    """The user a request acts for: the token's user in mode on, the client's claim otherwise."""
    if identity.kind == "legacy":
        return claimed or identity.user_id
    return identity.user_id


def is_public_path(path: str) -> bool:
    return path.rstrip("/") in PUBLIC_PATHS or path in PUBLIC_PATHS
