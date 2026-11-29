"""Shared HTTP transport for model-service providers.

The transport is deliberately inert at construction time.  Provider health checks
and inference calls are the only operations that access the network.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import random
import time
from typing import Any

import requests

from cap_harness.errors import ApiError, ErrorCode

_TRANSIENT_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})

TimeoutSpec = float | tuple[float, float]


class ProviderHttpError(RuntimeError):
    """Internal exception carrying the public structured provider failure."""

    def __init__(self, error: ApiError) -> None:
        super().__init__(error.message)
        self.error = error


class HttpProviderClient:
    """Small, injectable JSON client with bounded transient retries.

    Transient failures (connection errors, timeouts and the HTTP statuses in
    ``_TRANSIENT_STATUS_CODES``) are retried up to ``max_retries`` times with
    exponential backoff ``retry_backoff_s * 2**n``.  Optional knobs (all
    defaulting to the historical behaviour):

    * ``max_backoff_s`` caps each individual delay;
    * ``jitter`` in ``[0, 1)`` scales each delay by a uniform factor in
      ``[1 - jitter, 1]`` so concurrent clients do not retry in lock-step (the
      jittered delay never exceeds the un-jittered one, so caps stay caps);
    * ``max_read_timeout_retries`` bounds retries caused by *read* timeouts
      separately, since each one already cost a full read timeout.  ``None``
      means read timeouts share the ``max_retries`` budget.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: TimeoutSpec = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.1,
        max_backoff_s: float | None = None,
        jitter: float = 0.0,
        max_read_timeout_retries: int | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if not base_url or not base_url.strip():
            raise ValueError("base_url must be non-empty")
        if isinstance(timeout_s, tuple):
            if len(timeout_s) != 2 or any(value <= 0 for value in timeout_s):
                raise ValueError("timeout_s tuple must contain positive connect/read timeouts")
        elif timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be non-negative")
        if max_backoff_s is not None and max_backoff_s < 0:
            raise ValueError("max_backoff_s must be non-negative")
        if not 0.0 <= jitter < 1.0:
            raise ValueError("jitter must be in [0, 1)")
        if max_read_timeout_retries is not None and max_read_timeout_retries < 0:
            raise ValueError("max_read_timeout_retries must be non-negative")

        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.max_backoff_s = max_backoff_s
        self.jitter = jitter
        self.max_read_timeout_retries = max_read_timeout_retries
        self.session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._rng = rng

    def health(
        self,
        path: str = "/openapi.json",
        *,
        max_retries: int | None = None,
        timeout_s: TimeoutSpec | None = None,
    ) -> bool:
        """Return whether the service responds successfully to an explicit probe."""
        try:
            self.request_json("GET", path, max_retries=max_retries, timeout_s=timeout_s)
        except ProviderHttpError:
            return False
        return True

    def backoff_delay(self, failed_attempt: int) -> float:
        """Upper bound (before jitter) of the delay after ``failed_attempt`` (0-based)."""
        delay = self.retry_backoff_s * (2**failed_attempt)
        if self.max_backoff_s is not None:
            delay = min(delay, self.max_backoff_s)
        return delay

    def post_json(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", path, payload=payload)

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        max_retries: int | None = None,
        timeout_s: TimeoutSpec | None = None,
    ) -> dict[str, Any]:
        """Issue a request and decode a JSON object.

        ``max_retries`` counts retries after the initial attempt, so the total
        number of requests is always bounded by ``max_retries + 1``.  The
        keyword overrides apply to this call only.
        """
        url = self._url(path)
        retries = self.max_retries if max_retries is None else max_retries
        if retries < 0:
            raise ValueError("max_retries must be non-negative")
        total_attempts = retries + 1
        timeout = self.timeout_s if timeout_s is None else timeout_s
        read_timeout_budget = self.max_read_timeout_retries
        last_error: BaseException | None = None

        for attempt in range(total_attempts):
            try:
                response = self.session.request(
                    method.upper(),
                    url,
                    json=dict(payload) if payload is not None else None,
                    timeout=timeout,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
                # ConnectTimeout subclasses ConnectionError too; only a pure read
                # timeout counts against the separate read-timeout budget.
                is_read_timeout = isinstance(exc, requests.Timeout) and not isinstance(
                    exc, requests.ConnectionError
                )
                if is_read_timeout and read_timeout_budget is not None:
                    if read_timeout_budget <= 0:
                        raise self._unavailable_error(url, attempt + 1, exc) from exc
                    read_timeout_budget -= 1
                if attempt + 1 < total_attempts:
                    self._backoff(attempt)
                    continue
                raise self._unavailable_error(url, total_attempts, exc) from exc
            except requests.RequestException as exc:
                raise ProviderHttpError(
                    ApiError(
                        code=ErrorCode.PROVIDER_UNAVAILABLE,
                        message=f"HTTP request to provider failed: {url}",
                        details={"url": url, "error": str(exc), "attempt": attempt + 1},
                    )
                ) from exc

            if response.status_code in _TRANSIENT_STATUS_CODES:
                last_error = requests.HTTPError(
                    f"transient HTTP {response.status_code}", response=response
                )
                if attempt + 1 < total_attempts:
                    self._backoff(attempt)
                    continue
                raise self._unavailable_error(url, total_attempts, last_error)

            if not 200 <= response.status_code < 300:
                code = (
                    ErrorCode.INVALID_REQUEST
                    if 400 <= response.status_code < 500
                    else ErrorCode.PROVIDER_UNAVAILABLE
                )
                raise ProviderHttpError(
                    ApiError(
                        code=code,
                        message=f"Provider returned HTTP {response.status_code}: {url}",
                        details={
                            "url": url,
                            "status_code": response.status_code,
                            "response": response.text[:512],
                            "attempt": attempt + 1,
                        },
                    )
                )

            try:
                decoded = response.json()
            except (ValueError, requests.RequestException) as exc:
                raise ProviderHttpError(
                    ApiError(
                        code=ErrorCode.INTERNAL,
                        message=f"Provider returned invalid JSON: {url}",
                        recoverable=False,
                        details={"url": url, "response": response.text[:512]},
                    )
                ) from exc

            if not isinstance(decoded, dict):
                raise ProviderHttpError(
                    ApiError(
                        code=ErrorCode.INTERNAL,
                        message=f"Provider JSON response must be an object: {url}",
                        recoverable=False,
                        details={"url": url, "response_type": type(decoded).__name__},
                    )
                )
            return decoded

        # The loop is exhaustive, but retaining an explicit typed failure keeps
        # static analyzers and future retry-policy edits honest.
        raise self._unavailable_error(url, total_attempts, last_error)

    def _url(self, path: str) -> str:
        if not path:
            return self.base_url
        return f"{self.base_url}/{path.lstrip('/')}"

    def _backoff(self, failed_attempt: int) -> None:
        delay = self.backoff_delay(failed_attempt)
        if self.jitter > 0:
            delay *= 1.0 - self.jitter * self._rng()
        if delay > 0:
            self._sleep(delay)

    @staticmethod
    def _unavailable_error(
        url: str, attempts: int, error: BaseException | None
    ) -> ProviderHttpError:
        return ProviderHttpError(
            ApiError(
                code=ErrorCode.PROVIDER_UNAVAILABLE,
                message=f"Provider unavailable after {attempts} attempts: {url}",
                details={"url": url, "attempts": attempts, "error": str(error)},
            )
        )


__all__ = ["HttpProviderClient", "ProviderHttpError"]
