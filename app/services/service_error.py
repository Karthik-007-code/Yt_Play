class ServiceError(Exception):
    """An operational error whose fields are safe to return to clients."""

    def __init__(
        self, status: int, code: str, message: str, *, headers=None, **details
    ):
        super().__init__(message)
        self.status = status
        self.body = {"code": code, "message": message, **details}
        self.headers = headers
