"""Typed SAM3 client for the provider service wire format."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable, Mapping
import os
import struct
import time
from typing import Any
import zlib

import numpy as np
import requests

from cap_harness.contracts import CameraObservation, Segmentation, SegmentationSet
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.providers.http import HttpProviderClient, ProviderHttpError
from cap_harness.providers.sam3.wire import SEGMENT_PATH, SEGMENT_POINT_PATH

DEFAULT_SAM3_URL = "http://127.0.0.1:8114"
MAX_SEGMENTATIONS = 5

# Retry policy for a SAM3 server shared by several simulators.  Five retries
# with delays 1, 2, 4, 8, 15 s (capped) wait at most 30 s in total before a call
# reports ``provider_unavailable``; jitter (each delay scaled into [75%, 100%])
# keeps concurrent simulators from retrying in lock-step.  Connect timeouts are
# short (localhost); the read timeout stays long for queued GPU inference.  A
# read timeout already cost the full read timeout, so it is retried only once.
DEFAULT_SAM3_TIMEOUT_S: tuple[float, float] = (10.0, 120.0)
DEFAULT_SAM3_MAX_RETRIES = 5
DEFAULT_SAM3_RETRY_BACKOFF_S = 1.0
DEFAULT_SAM3_MAX_BACKOFF_S = 15.0
DEFAULT_SAM3_RETRY_JITTER = 0.25
DEFAULT_SAM3_MAX_READ_TIMEOUT_RETRIES = 1
HEALTH_PATH = "/healthz"
FALLBACK_HEALTH_PATH = "/openapi.json"


def _env_number(name: str, default: float, *, integer: bool = False) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw) if integer else float(raw)
    except ValueError as exc:
        kind = "an integer" if integer else "a number"
        raise ValueError(f"{name} must be {kind}, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {raw!r}")
    return value


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = binascii.crc32(kind)
    checksum = binascii.crc32(payload, checksum) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def _encode_rgb_png(image: np.ndarray) -> str:
    """Encode an RGB array without adding Pillow as a runtime dependency."""
    if np.issubdtype(image.dtype, np.floating):
        rgb = np.rint(image * 255.0).astype(np.uint8)
    else:
        rgb = image.astype(np.uint8, copy=False)
    height, width, _ = rgb.shape
    scanlines = b"".join(b"\x00" + row.tobytes(order="C") for row in rgb)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def _decode_raw_array(value: object, *, dtype: np.dtype[Any], shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(value, str):
        # Preserve the invalid-data ValueError contract.
        raise ValueError("base64 array payload must be a string")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 array payload") from exc
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"decoded array has {len(raw)} bytes, expected {expected_bytes} for shape {shape}"
        )
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


class Sam3Provider:
    """Typed client for SAM3 on port 8114.

    ``CameraObservation`` does not carry a separate dictionary key, so its stable
    camera frame is also used as the segmentation's camera identity.

    Retry settings left as ``None`` come from the environment
    (``CAP_HARNESS_SAM3_MAX_RETRIES``, ``CAP_HARNESS_SAM3_RETRY_BACKOFF_S``,
    ``CAP_HARNESS_SAM3_MAX_BACKOFF_S``, ``CAP_HARNESS_SAM3_MAX_READ_TIMEOUT_RETRIES``)
    and otherwise from the ``DEFAULT_SAM3_*`` constants above.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_SAM3_URL,
        *,
        timeout_s: float | tuple[float, float] = DEFAULT_SAM3_TIMEOUT_S,
        max_retries: int | None = None,
        retry_backoff_s: float | None = None,
        max_backoff_s: float | None = None,
        max_read_timeout_retries: int | None = None,
        jitter: float = DEFAULT_SAM3_RETRY_JITTER,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_retries is None:
            max_retries = int(
                _env_number(
                    "CAP_HARNESS_SAM3_MAX_RETRIES", DEFAULT_SAM3_MAX_RETRIES, integer=True
                )
            )
        if retry_backoff_s is None:
            retry_backoff_s = _env_number(
                "CAP_HARNESS_SAM3_RETRY_BACKOFF_S", DEFAULT_SAM3_RETRY_BACKOFF_S
            )
        if max_backoff_s is None:
            max_backoff_s = _env_number(
                "CAP_HARNESS_SAM3_MAX_BACKOFF_S", DEFAULT_SAM3_MAX_BACKOFF_S
            )
        if max_read_timeout_retries is None:
            max_read_timeout_retries = int(
                _env_number(
                    "CAP_HARNESS_SAM3_MAX_READ_TIMEOUT_RETRIES",
                    DEFAULT_SAM3_MAX_READ_TIMEOUT_RETRIES,
                    integer=True,
                )
            )
        self._sleep = sleep
        self._clock = clock
        self._http = HttpProviderClient(
            base_url,
            timeout_s=timeout_s,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
            max_backoff_s=max_backoff_s,
            jitter=jitter,
            max_read_timeout_retries=max_read_timeout_retries,
            session=session,
            sleep=sleep,
        )

    @property
    def base_url(self) -> str:
        return self._http.base_url

    @property
    def http(self) -> HttpProviderClient:
        """The underlying transport (read-only access for diagnostics/tests)."""
        return self._http

    def health(self) -> bool:
        """Single quick probe: ``/healthz``, falling back to ``/openapi.json``.

        Not retried, so a down server is reported promptly; use
        :meth:`wait_until_ready` to wait for one that is starting or busy.
        """
        return self._probe(timeout_s=(5.0, 10.0))

    def wait_until_ready(self, timeout_s: float = 60.0, *, poll_interval_s: float = 1.0) -> bool:
        """Poll the health endpoint until it answers or ``timeout_s`` elapses.

        ``/healthz`` bypasses the server's inference semaphore, so it answers even
        while the GPU is busy with other simulators' requests.  Returns ``True``
        once the server is reachable and ``False`` on timeout; never raises for
        an unreachable server.
        """
        if timeout_s < 0:
            raise ValueError("timeout_s must be non-negative")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        deadline = self._clock() + timeout_s
        while True:
            remaining = deadline - self._clock()
            probe_timeout = max(0.1, min(5.0, remaining))
            if self._probe(timeout_s=(probe_timeout, max(probe_timeout, min(10.0, remaining)))):
                return True
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            self._sleep(min(poll_interval_s, remaining))

    def _probe(self, *, timeout_s: tuple[float, float]) -> bool:
        try:
            self._http.request_json("GET", HEALTH_PATH, max_retries=0, timeout_s=timeout_s)
            return True
        except ProviderHttpError as exc:
            # An older server without /healthz answers 404 (-> invalid_request):
            # it is up, so confirm via the always-present OpenAPI schema.
            if exc.error.details.get("status_code") != 404:
                return False
        return self._http.health(FALLBACK_HEALTH_PATH, max_retries=0, timeout_s=timeout_s)

    def segment_text(
        self,
        observation: CameraObservation,
        query: str,
    ) -> SegmentationSet:
        if not isinstance(observation, CameraObservation):
            return self._failure(ErrorCode.INVALID_REQUEST, "observation must be CameraObservation")
        if not isinstance(query, str) or not query.strip():
            return self._failure(ErrorCode.INVALID_REQUEST, "query must be a non-empty string")
        query = query.strip()
        try:
            response = self._http.post_json(
                SEGMENT_PATH,
                {"image_base64": _encode_rgb_png(observation.rgb), "text_prompt": query},
            )
            raw_results = response.get("results")
            if not isinstance(raw_results, list):
                # Preserve the invalid-data ValueError contract.
                raise ValueError("response field 'results' must be a list")

            segmentations: list[Segmentation] = []
            for item in raw_results:
                if not isinstance(item, Mapping):
                    # Preserve the invalid-data ValueError contract.
                    raise ValueError("each result must be an object")
                shape = self._shape(item.get("shape"), dimensions=2)
                if shape != observation.rgb.shape[:2]:
                    raise ValueError(
                        f"mask shape {shape} does not match image shape {observation.rgb.shape[:2]}"
                    )
                mask = _decode_raw_array(
                    item.get("mask_base64"), dtype=np.dtype(np.uint8), shape=shape
                ).astype(bool)
                label = item.get("label", query)
                if not isinstance(label, str) or not label.strip():
                    label = query
                segmentations.append(
                    Segmentation(
                        mask=mask,
                        label=label,
                        score=float(item.get("score")),
                        camera_name=observation.frame,
                        frame=observation.frame,
                        box_xyxy=np.asarray(item.get("box"), dtype=np.float64),
                    )
                )
        except ProviderHttpError as exc:
            return SegmentationSet(ok=False, error=exc.error)
        except (TypeError, ValueError, KeyError) as exc:
            return self._failure(
                ErrorCode.PERCEPTION_FAILED,
                "SAM3 returned an invalid text-segmentation response",
                details={"provider": "sam3", "error": str(exc)},
            )

        if not segmentations:
            return self._failure(
                ErrorCode.NO_SEGMENTATION,
                f"SAM3 found no segmentation for {query!r}",
                details={"provider": "sam3", "query": query},
            )
        segmentations.sort(key=lambda item: item.score, reverse=True)
        segmentations = segmentations[:MAX_SEGMENTATIONS]
        return SegmentationSet(
            ok=True,
            segmentations=segmentations,
            diagnostics={"provider": "sam3", "query": query},
        )

    def segment_points(
        self,
        observation: CameraObservation,
        points_px: np.ndarray,
        *,
        point_labels: np.ndarray | None = None,
    ) -> SegmentationSet:
        if not isinstance(observation, CameraObservation):
            return self._failure(ErrorCode.INVALID_REQUEST, "observation must be CameraObservation")
        try:
            points = np.asarray(points_px, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return self._failure(
                ErrorCode.INVALID_REQUEST,
                "points_px must be a finite Nx2 array",
                details={"error": str(exc)},
            )
        if points.shape != (1, 2) or not bool(np.all(np.isfinite(points))):
            return self._failure(
                ErrorCode.UNSUPPORTED,
                "the SAM3 service wire format supports exactly one finite point prompt",
            )
        if point_labels is not None:
            labels = np.asarray(point_labels)
            if labels.shape != (1,) or labels[0] not in (1, True):
                return self._failure(
                    ErrorCode.UNSUPPORTED,
                    "the SAM3 service wire format supports one positive point only",
                )
        x, y = (float(points[0, 0]), float(points[0, 1]))
        height, width = observation.rgb.shape[:2]
        if not (0.0 <= x < width and 0.0 <= y < height):
            return self._failure(ErrorCode.INVALID_REQUEST, "point prompt is outside the image")

        try:
            response = self._http.post_json(
                SEGMENT_POINT_PATH,
                {"image_base64": _encode_rgb_png(observation.rgb), "point_coords": [x, y]},
            )
            scores_raw = response.get("scores")
            if not isinstance(scores_raw, list):
                # Preserve the invalid-data ValueError contract.
                raise ValueError("response field 'scores' must be a list")
            scores = np.asarray(scores_raw, dtype=np.float64)
            if scores.ndim != 1 or not bool(np.all(np.isfinite(scores))):
                raise ValueError("scores must be a finite vector")
            shape = self._shape(response.get("masks_shape"), dimensions=3)
            if shape[0] != len(scores) or shape[1:] != observation.rgb.shape[:2]:
                raise ValueError("point-mask shape does not match scores and image")
            dtype_name = response.get("masks_dtype", "float32")
            if dtype_name not in {"bool", "uint8", "float32", "float64"}:
                raise ValueError(f"unsupported masks_dtype {dtype_name!r}")
            masks = _decode_raw_array(
                response.get("masks_base64"), dtype=np.dtype(dtype_name), shape=shape
            )
            segmentations = [
                Segmentation(
                    mask=mask > 0,
                    label=f"point({x:g}, {y:g})",
                    score=float(score),
                    camera_name=observation.frame,
                    frame=observation.frame,
                )
                for mask, score in zip(masks, scores, strict=False)
            ]
        except ProviderHttpError as exc:
            return SegmentationSet(ok=False, error=exc.error)
        except (TypeError, ValueError, KeyError) as exc:
            return self._failure(
                ErrorCode.PERCEPTION_FAILED,
                "SAM3 returned an invalid point-segmentation response",
                details={"provider": "sam3", "error": str(exc)},
            )

        if not segmentations:
            return self._failure(
                ErrorCode.NO_SEGMENTATION,
                "SAM3 found no segmentation for the point prompt",
                details={"provider": "sam3", "point_px": (x, y)},
            )
        segmentations.sort(key=lambda item: item.score, reverse=True)
        segmentations = segmentations[:MAX_SEGMENTATIONS]
        return SegmentationSet(
            ok=True,
            segmentations=segmentations,
            diagnostics={"provider": "sam3", "point_px": (x, y)},
        )

    @staticmethod
    def _shape(value: object, *, dimensions: int) -> tuple[int, ...]:
        if not isinstance(value, list | tuple) or len(value) != dimensions:
            raise ValueError(f"shape must contain {dimensions} dimensions")
        if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
            raise ValueError("shape dimensions must be non-negative integers")
        return tuple(value)

    @staticmethod
    def _failure(
        code: ErrorCode,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> SegmentationSet:
        return SegmentationSet(
            ok=False,
            error=ApiError(code=code, message=message, details=details or {}),
        )


SAM3Provider = Sam3Provider
Sam3Client = Sam3Provider

__all__ = ["DEFAULT_SAM3_URL", "SAM3Provider", "Sam3Client", "Sam3Provider"]
