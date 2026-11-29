"""Retry/backoff and readiness behaviour of the SAM3 client against a fake transport."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest
import requests

from cap_harness.contracts import CameraObservation, Pose
from cap_harness.errors import ErrorCode
from cap_harness.providers.http import HttpProviderClient
from cap_harness.providers.sam3 import Sam3Provider
from cap_harness.providers.sam3.client import (
    DEFAULT_SAM3_MAX_RETRIES,
    DEFAULT_SAM3_TIMEOUT_S,
)

_ENV_VARS = (
    "CAP_HARNESS_SAM3_MAX_RETRIES",
    "CAP_HARNESS_SAM3_RETRY_BACKOFF_S",
    "CAP_HARNESS_SAM3_MAX_BACKOFF_S",
    "CAP_HARNESS_SAM3_MAX_READ_TIMEOUT_RETRIES",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class FakeResponse:
    def __init__(self, status_code: int, payload: object, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> object:
        return self._payload


class FakeSession:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, FakeResponse)
        return outcome


def _camera() -> CameraObservation:
    return CameraObservation(
        rgb=np.zeros((2, 3, 3), dtype=np.uint8),
        depth_m=np.ones((2, 3), dtype=np.float64),
        intrinsics=np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]),
        frame="camera/agentview",
        camera_pose=Pose(
            position=np.zeros(3),
            quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            frame="robot_base",
        ),
    )


def _ok_segment() -> FakeResponse:
    mask = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
    return FakeResponse(
        200,
        {
            "results": [
                {
                    "mask_base64": base64.b64encode(mask.tobytes()).decode("ascii"),
                    "shape": [2, 3],
                    "box": [0, 0, 2, 2],
                    "score": 0.9,
                    "label": "cup",
                }
            ]
        },
    )


def _provider(session: FakeSession, sleeps: list[float], **kwargs: Any) -> Sam3Provider:
    kwargs.setdefault("jitter", 0.0)
    return Sam3Provider(session=session, sleep=sleeps.append, **kwargs)  # type: ignore[arg-type]


def test_transient_failures_then_success() -> None:
    session = FakeSession(
        [
            requests.ConnectionError("connection refused"),
            requests.ConnectTimeout("connect timed out"),
            FakeResponse(502, {}, "bad gateway"),
            FakeResponse(503, {"detail": "busy"}),
            FakeResponse(504, {}, "gateway timeout"),
            _ok_segment(),
        ]
    )
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "cup")

    assert result.ok, result.error
    assert len(session.calls) == 6
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 15.0]
    assert session.calls[0]["timeout"] == DEFAULT_SAM3_TIMEOUT_S


def test_persistent_failure_is_provider_unavailable_after_all_attempts() -> None:
    attempts = DEFAULT_SAM3_MAX_RETRIES + 1
    session = FakeSession([requests.ConnectionError("refused")] * attempts)
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "cup")

    assert not result.ok
    assert result.error is not None
    assert result.error.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert result.error.details["attempts"] == attempts
    assert len(session.calls) == attempts
    assert len(sleeps) == DEFAULT_SAM3_MAX_RETRIES
    assert sum(sleeps) <= 30.0


@pytest.mark.parametrize("status", [400, 404, 422])
def test_non_transient_http_error_is_not_retried(status: int) -> None:
    session = FakeSession([FakeResponse(status, {"detail": "bad"}, "bad input")])
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "cup")

    assert not result.ok
    assert result.error is not None
    assert result.error.code is ErrorCode.INVALID_REQUEST
    assert len(session.calls) == 1
    assert sleeps == []


def test_429_is_retried() -> None:
    session = FakeSession([FakeResponse(429, {}, "slow down"), _ok_segment()])
    sleeps: list[float] = []

    assert _provider(session, sleeps).segment_text(_camera(), "cup").ok
    assert sleeps == [1.0]


def test_bad_input_never_reaches_transport() -> None:
    session = FakeSession([])
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "  ")

    assert result.error is not None
    assert result.error.code is ErrorCode.INVALID_REQUEST
    assert session.calls == []


def test_read_timeout_retried_once_only() -> None:
    session = FakeSession([requests.ReadTimeout("slow"), requests.ReadTimeout("slow")])
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "cup")

    assert result.error is not None
    assert result.error.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert len(session.calls) == 2
    assert sleeps == [1.0]


def test_backoff_schedule_is_capped_and_jitter_only_shortens() -> None:
    client = HttpProviderClient(
        "http://sam3.test",
        max_retries=8,
        retry_backoff_s=1.0,
        max_backoff_s=15.0,
    )
    assert [client.backoff_delay(n) for n in range(7)] == [1, 2, 4, 8, 15, 15, 15]

    attempts = 6
    session = FakeSession([requests.ConnectionError("refused")] * attempts)
    sleeps: list[float] = []
    Sam3Provider(
        session=session,  # type: ignore[arg-type]
        sleep=sleeps.append,
        jitter=0.25,
    ).segment_text(_camera(), "cup")
    nominal = [1.0, 2.0, 4.0, 8.0, 15.0]
    assert len(sleeps) == len(nominal)
    for actual, cap in zip(sleeps, nominal, strict=True):
        assert 0.75 * cap <= actual <= cap
    assert sum(sleeps) <= 30.0


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAP_HARNESS_SAM3_MAX_RETRIES", "2")
    monkeypatch.setenv("CAP_HARNESS_SAM3_RETRY_BACKOFF_S", "0.5")
    session = FakeSession([requests.ConnectionError("refused")] * 3)
    sleeps: list[float] = []

    result = _provider(session, sleeps).segment_text(_camera(), "cup")

    assert result.error is not None
    assert result.error.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_invalid_env_value_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAP_HARNESS_SAM3_MAX_RETRIES", "many")
    with pytest.raises(ValueError, match="CAP_HARNESS_SAM3_MAX_RETRIES"):
        Sam3Provider()


def test_explicit_arguments_take_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAP_HARNESS_SAM3_MAX_RETRIES", "9")
    provider = Sam3Provider(max_retries=1, retry_backoff_s=0.0)
    assert provider.http.max_retries == 1
    assert provider.http.retry_backoff_s == 0.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_until_ready_polls_healthz_until_up() -> None:
    clock = FakeClock()
    session = FakeSession(
        [
            requests.ConnectionError("refused"),
            requests.ConnectionError("refused"),
            FakeResponse(200, {"ok": True, "request_limit": 1}),
        ]
    )
    provider = Sam3Provider(
        session=session,  # type: ignore[arg-type]
        sleep=clock.sleep,
        clock=clock,
    )

    assert provider.wait_until_ready(10.0, poll_interval_s=1.0)
    assert [call["url"] for call in session.calls] == ["http://127.0.0.1:8114/healthz"] * 3
    assert clock.now == 2.0


def test_wait_until_ready_times_out() -> None:
    clock = FakeClock()
    session = FakeSession([requests.ConnectionError("refused")] * 10)
    provider = Sam3Provider(
        session=session,  # type: ignore[arg-type]
        sleep=clock.sleep,
        clock=clock,
    )

    assert not provider.wait_until_ready(3.0, poll_interval_s=1.0)
    assert clock.now == 3.0
    assert len(session.calls) == 4


def test_health_falls_back_to_openapi_without_healthz() -> None:
    session = FakeSession([FakeResponse(404, {"detail": "Not Found"}), FakeResponse(200, {})])
    provider = Sam3Provider(session=session)  # type: ignore[arg-type]

    assert provider.health()
    assert [call["url"].rsplit("/", 1)[-1] for call in session.calls] == [
        "healthz",
        "openapi.json",
    ]


def test_health_is_a_single_probe_when_down() -> None:
    session = FakeSession([requests.ConnectionError("refused")])
    sleeps: list[float] = []

    assert not _provider(session, sleeps).health()
    assert len(session.calls) == 1
    assert sleeps == []
