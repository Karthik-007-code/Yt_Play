"""Bound request bodies before application JSON parsing."""

from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse


class ApiSecurityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        settings = scope["app"].state.settings
        downstream = self.app
        if settings.cors_origins:
            downstream = CORSMiddleware(
                downstream,
                allow_origins=settings.cors_origins,
                allow_credentials=True,
                allow_methods=["GET", "POST", "DELETE"],
                allow_headers=["Content-Type", "Idempotency-Key"],
                expose_headers=[
                    "Retry-After",
                    "X-RateLimit-Limit",
                    "X-RateLimit-Remaining",
                    "X-RateLimit-Reset",
                ],
            )
        if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            return await downstream(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > settings.max_api_body_bytes:
                response = JSONResponse(
                    {"detail": "Request is too large."},
                    status_code=413,
                    headers={"Cache-Control": "no-store"},
                )
                return await response(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body"):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await downstream(scope, replay, send)
