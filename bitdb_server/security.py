"""Authentication (API Key / Bearer), RBAC, Multi-Tenant Isolation & Token-Bucket Rate Limiting."""

from __future__ import annotations

import hmac
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Set

from fastapi import HTTPException, Request

VALID_TENANT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "reader": {"read"},
    "writer": {"read", "write"},
    "admin": {"read", "write", "admin"},
}


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    tenant: Optional[str] = None  # None means unrestricted (admin can scope via X-BitDB-Tenant)

    def has_permission(self, perm: str) -> bool:
        return perm in ROLE_PERMISSIONS.get(self.role, set())


class ApiKeyAuthenticator:
    """Constant-time API key authentication with RBAC roles and tenant binding."""

    def __init__(self, api_keys: Optional[Dict[str, Principal]] = None) -> None:
        self._keys: Dict[str, Principal] = dict(api_keys or {})

    @property
    def enabled(self) -> bool:
        return len(self._keys) > 0

    def authenticate(self, request: Request) -> Principal:
        if not self.enabled:
            tenant = request.headers.get("X-BitDB-Tenant")
            if tenant and not VALID_TENANT_RE.match(tenant):
                raise HTTPException(status_code=400, detail="Invalid X-BitDB-Tenant header")
            return Principal(subject="anonymous", role="admin", tenant=tenant)

        raw_token = request.headers.get("X-API-Key")
        if not raw_token:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                raw_token = auth[7:].strip()

        if not raw_token:
            raise HTTPException(status_code=401, detail="Missing API key or Bearer token")

        matched: Optional[Principal] = None
        for key, principal in self._keys.items():
            if hmac.compare_digest(key.encode("utf-8"), raw_token.encode("utf-8")):
                matched = principal
                break

        if matched is None:
            raise HTTPException(status_code=401, detail="Invalid API key")

        # Tenant isolation: key-bound tenant cannot be overridden by header
        req_tenant = request.headers.get("X-BitDB-Tenant")
        if req_tenant:
            if not VALID_TENANT_RE.match(req_tenant):
                raise HTTPException(status_code=400, detail="Invalid X-BitDB-Tenant header")
            if matched.tenant is not None and matched.tenant != req_tenant:
                raise HTTPException(status_code=403, detail="Cross-tenant access denied")
            return Principal(subject=matched.subject, role=matched.role, tenant=req_tenant)
        return matched


class TokenBucketRateLimiter:
    """Thread-safe per-subject token-bucket rate limiter."""

    def __init__(self, requests_per_second: float = 0.0, burst: int = 0) -> None:
        self.rps = float(requests_per_second)
        self.burst = max(1, int(burst or max(1, int(self.rps))))
        self._lock = threading.Lock()
        self._buckets: Dict[str, tuple[float, float]] = {}

    @property
    def enabled(self) -> bool:
        return self.rps > 0.0

    def check(self, key: str) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            elapsed = max(0.0, now - last)
            tokens = min(float(self.burst), tokens + elapsed * self.rps)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            self._buckets[key] = (tokens - 1.0, now)


def qualify_collection_name(tenant: Optional[str], name: str) -> str:
    """Prefixes collection name with tenant namespace for hard multi-tenant isolation."""
    if not tenant:
        return name
    return f"{tenant}__{name}"


def unqualify_collection_name(tenant: Optional[str], full_name: str) -> Optional[str]:
    if not tenant:
        return full_name
    prefix = f"{tenant}__"
    if full_name.startswith(prefix):
        return full_name[len(prefix):]
    return None
