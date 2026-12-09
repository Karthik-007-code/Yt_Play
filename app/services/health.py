"""Cached, single-flight readiness checks."""

import asyncio
from time import monotonic

from app.services.vector_store import QDRANT_CHECKS, VectorStoreError


class Readiness:
    def __init__(self, settings, store, vectors):
        self.settings = settings
        self.store = store
        self.vectors = vectors
        self._pending = {}
        self._lock = asyncio.Lock()
        self._last = None
        self._expires = 0.0
        self._revision = None

    def check_in_progress(self):
        return any(not task.done() for task in self._pending.values())

    def _sqlite(self):
        # Read/write access to the existing database is needed by admission and auth.
        with self.store._db(write=True) as conn:
            conn.execute("SELECT tenant_id FROM accounts LIMIT 1").fetchone()

    async def _check(self, name, function):
        task = self._pending.get(name)
        if task is None or task.done():
            task = asyncio.create_task(asyncio.to_thread(function))
            self._pending[name] = task
        try:
            task.add_done_callback(
                lambda completed: (
                    completed.exception() if not completed.cancelled() else None
                )
            )
            await asyncio.wait_for(
                asyncio.shield(task), self.settings.health_check_timeout_seconds
            )
            return "verified"
        except TimeoutError:
            return "timeout"
        except VectorStoreError as exc:
            return exc
        except Exception:  # noqa: BLE001 -- provider and SQLite failure boundary
            return "unavailable"

    async def get(self):
        async with self._lock:
            revision = getattr(self.vectors, "schema_revision", None)
            if revision == self._revision and monotonic() < self._expires:
                return self._last
            keys = self.settings.keys_configured()
            checks = {
                "gemini": "configured" if keys["gemini_api_key"] else "missing",
                "groq": "configured" if keys["groq_api_key"] else "missing",
            }
            checks["sqlite"], vector_result = await asyncio.gather(
                self._check("sqlite", self._sqlite),
                self._check("qdrant", lambda: self.vectors.check_collection())
                if keys["qdrant_url"] and keys["qdrant_api_key"]
                else asyncio.sleep(0, result="missing"),
            )
            checks["qdrant"] = (
                vector_result if isinstance(vector_result, str) else "unavailable"
            )
            qdrant = dict.fromkeys(
                QDRANT_CHECKS,
                "verified" if vector_result == "verified" else "unchecked",
            )
            if isinstance(vector_result, VectorStoreError):
                phase = vector_result.phase or "connectivity"
                for step in QDRANT_CHECKS[: QDRANT_CHECKS.index(phase)]:
                    qdrant[step] = "verified"
                qdrant[phase] = "failed"
                qdrant["error_code"] = vector_result.code
                if vector_result.fields:
                    field_key = (
                        "incompatible_indexes"
                        if vector_result.code.endswith("TYPE_MISMATCH")
                        else "missing_indexes"
                    )
                    qdrant[field_key] = list(vector_result.fields)
            elif vector_result != "verified":
                qdrant["connectivity"] = vector_result
            if vector_result == "verified" and not getattr(
                self.vectors, "payload_indexes_enforced", True
            ):
                qdrant["payload_indexes"] = "not_enforced"
            ready = all(
                value in {"configured", "verified"} for value in checks.values()
            )
            self._last = {
                "status": "ready" if ready else "unavailable",
                "checks": checks,
                "dependencies": {
                    "sqlite": {"status": checks["sqlite"]},
                    "qdrant": qdrant,
                    "gemini": {"status": checks["gemini"]},
                    "groq": {"status": checks["groq"]},
                },
            }
            current = getattr(self.vectors, "schema_revision", None)
            self._revision = current
            # Do not cache a successful observation invalidated during its probe.
            self._expires = monotonic() + self.settings.health_check_cache_seconds
            if vector_result == "verified" and revision != current:
                self._expires = 0.0
            return self._last
