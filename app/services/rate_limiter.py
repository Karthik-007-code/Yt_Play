"""Transactional sliding-window request admission."""

from ipaddress import ip_address, ip_network
from math import ceil
from time import time

from app.services.service_error import ServiceError
from app.workspaces import WorkspaceStore


def client_identity(request, trusted_networks: list[str]) -> str:
    peer = request.client.host if request.client else "unknown"
    try:
        address = ip_address(peer)
    except ValueError:
        return "unknown"
    networks = [ip_network(network) for network in trusted_networks]
    if not any(address in network for network in networks):
        return str(address)
    values = request.headers.getlist("x-forwarded-for")
    if len(values) != 1 or len(values[0]) > 1024:
        return str(address)
    try:
        chain = [ip_address(value.strip()) for value in values[0].split(",")]
    except ValueError:
        return str(address)
    for hop in reversed(chain):
        if not any(hop in network for network in networks):
            return str(hop)
    return str(address)


class RateLimiter:
    def __init__(self, store: WorkspaceStore):
        self.store = store

    def consume(self, policy: str, identity: str, limit: int, window: int) -> dict:
        with self.store._db(write=True) as conn:
            now = time()
            count, reset = conn.execute(
                """SELECT COUNT(*), MIN(expires) FROM rate_events
                WHERE policy=? AND identity=? AND expires>?""",
                (policy, identity, now),
            ).fetchone()
            headers = {
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": str(max(0, limit - count - 1)),
                "X-RateLimit-Reset": str(ceil(reset or now + window)),
            }
            if count >= limit:
                retry = max(1, ceil(reset - now))
                headers["Retry-After"] = str(retry)
                raise ServiceError(
                    429,
                    "RATE_LIMIT_EXCEEDED",
                    "Too many requests. Please try again later.",
                    headers=headers,
                    retry_after=retry,
                )
            conn.execute(
                "INSERT INTO rate_events VALUES (?,?,?)",
                (policy, identity, now + window),
            )
        return headers
