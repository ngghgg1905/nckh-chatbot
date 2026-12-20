"""API Key authentication and in-memory sliding-window rate limiting."""

from collections import deque
import hmac
import threading
import time
from typing import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from app.config import RATE_LIMIT, TRANSACTION_RATE_LIMIT, get_api_key

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

_PERIOD_SECONDS = {
    "second": 1.0,
    "sec": 1.0,
    "s": 1.0,
    "minute": 60.0,
    "min": 60.0,
    "m": 60.0,
    "hour": 3600.0,
    "h": 3600.0,
}


def parse_rate_limit(spec: str, default_limit: int = 60, default_window: float = 60.0) -> tuple[int, float]:
    """Parse rate limit string such as '60/minute' or '10/second'."""
    try:
        count_str, period_str = spec.strip().lower().split("/", 1)
        limit = max(1, int(count_str.strip()))
        window = _PERIOD_SECONDS.get(period_str.strip(), default_window)
        return limit, window
    except (ValueError, AttributeError):
        return default_limit, default_window


class InMemoryRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter (single-worker scope)."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._cleanup_interval = min(max(window_seconds, 1.0), 60.0)
        self._next_cleanup_at = 0.0

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if now >= self._next_cleanup_at:
                for stale_key, stale_bucket in list(self._hits.items()):
                    while stale_bucket and stale_bucket[0] <= cutoff:
                        stale_bucket.popleft()
                    if not stale_bucket:
                        del self._hits[stale_key]
                self._next_cleanup_at = now + self._cleanup_interval

            bucket = self._hits.get(key)
            if bucket is None:
                bucket = deque()
            else:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    bucket = deque()
            self._hits[key] = bucket
            if len(bucket) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
            self._next_cleanup_at = 0.0


_inf_limit, _inf_window = parse_rate_limit(RATE_LIMIT, default_limit=60, default_window=60.0)
_tx_limit, _tx_window = parse_rate_limit(
    TRANSACTION_RATE_LIMIT, default_limit=20, default_window=60.0
)

inference_rate_limiter = InMemoryRateLimiter(_inf_limit, _inf_window)
transaction_rate_limiter = InMemoryRateLimiter(_tx_limit, _tx_window)


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def verify_api_key(provided_key: str | None = Depends(api_key_header)) -> None:
    """Enforce X-API-Key authentication (fail-closed if API_KEY is not configured)."""
    expected_key = get_api_key()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Xác thực API chưa được cấu hình trên máy chủ.",
        )
    if not provided_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Thiếu header X-API-Key.",
        )
    if not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="X-API-Key không hợp lệ.",
        )


def make_rate_limit_dependency(
    limiter: InMemoryRateLimiter, bucket_name: str
) -> Callable[[Request], None]:
    def _dependency(request: Request) -> None:
        client_ip = _extract_client_ip(request)
        allowed, retry_after = limiter.check(f"{bucket_name}:{client_ip}")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Vượt quá giới hạn tần suất yêu cầu. Vui lòng thử lại sau.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency


limit_inference = make_rate_limit_dependency(inference_rate_limiter, "inference")
limit_transaction = make_rate_limit_dependency(transaction_rate_limiter, "transaction")
