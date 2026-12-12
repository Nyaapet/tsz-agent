class Problem(Exception):
    def __init__(self, status: int, code: str, *, headers: dict[str, str] | None = None):
        self.status, self.code = status, code
        self.headers = headers
