class UpstreamError(Exception):
    """A safe error message from an external service boundary."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable
