"""Locked-down MCP server for live Video Mag tuning and band sweeps.

Talks exclusively to the running local FastAPI backend over localhost HTTP so
the AI assistant and browser UI share the exact same live Session state.
"""
import json
import os
import time
from collections import deque
from typing import Literal
from urllib.parse import urlparse

import requests
from mcp import types
from mcp.server.mcpserver import MCPServer

DEFAULT_API_URL = "http://127.0.0.1:8000"
MAX_SAMPLES = 4
RATE_WINDOW_S = 10.0
RATE_MAX_CALLS = 20

_call_times: deque[float] = deque(maxlen=RATE_MAX_CALLS * 2)


def _api_base() -> str:
    raw = os.environ.get("VIDEO_MAG_API_URL", DEFAULT_API_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("VIDEO_MAG_API_URL must point to http://127.0.0.1 or http://localhost")
    return raw


def _check_rate_limit():
    now = time.monotonic()
    while _call_times and now - _call_times[0] > RATE_WINDOW_S:
        _call_times.popleft()
    if len(_call_times) >= RATE_MAX_CALLS:
        raise RuntimeError("Rate limit exceeded; wait a few seconds before calling again.")
    _call_times.append(now)


def _request(method: str, path: str, *, params: dict | None = None, payload: dict | None = None, timeout: float = 15.0) -> dict:
    url = f"{_api_base()}{path}"
    try:
        response = requests.request(method, url, params=params, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach local Video Mag backend at {_api_base()}: {exc}") from exc
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not response.ok:
        detail = data.get("detail") if isinstance(data, dict) else response.text
        raise RuntimeError(f"Backend rejected request ({response.status_code}): {detail}")
    return data


mcp = MCPServer(
    "video-mag",
    instructions=(
        "You assist an operator tuning a live Video Magnification preview on a real camera feed. "
        "Always call get_session_status first to check capture state, FPS, warnings, and current revision. "
        "When adjusting preview settings, always pass expected_revision from the latest status and explain "
        "why you chose each band/gain setting. Keep gain conservative to avoid clipping."
    ),
)


@mcp.tool()
def get_session_status() -> dict:
    """Return live capture state, FPS, active band/gain config, revision, warnings, ROIs, change log, and sweep status."""
    _check_rate_limit()
    data = _request("GET", "/api/status")
    return {
        "state": data.get("state"),
        "source": data.get("source"),
        "fps": data.get("fps"),
        "frames": data.get("frames"),
        "clipping_pct": data.get("clipping"),
        "device": data.get("device"),
        "config": data.get("config"),
        "revision": data.get("revision"),
        "filter_revision": data.get("filter_revision"),
        "warnings": data.get("warnings", []),
        "rois": data.get("rois"),
        "recording": data.get("recording"),
        "sweep": data.get("sweep"),
        "pulse": data.get("pulse"),
        "recent_changes": (data.get("change_log") or [])[-5:],
    }


@mcp.tool()
def get_preview_samples(
    kind: Literal["original", "amplified"] = "amplified",
    count: int = 3,
) -> list[types.TextContent | types.ImageContent]:
    """Return up to 4 bounded timestamped JPEG preview frames (original or amplified) with current metrics."""
    _check_rate_limit()
    if not (1 <= count <= MAX_SAMPLES):
        raise ValueError(f"count must be between 1 and {MAX_SAMPLES}")
    data = _request("GET", "/api/preview/samples", params={"kind": kind, "count": count})
    summary = {
        "kind": data["kind"],
        "count": data["count"],
        "revision": data["revision"],
        "fps": data["fps"],
        "clipping_pct": data["clipping"],
        "config": data["config"],
        "warnings": data.get("warnings", []),
        "timestamps_s": [s["timestamp_s"] for s in data.get("samples", [])],
    }
    blocks: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=json.dumps(summary, indent=2))
    ]
    for sample in data.get("samples", []):
        blocks.append(
            types.ImageContent(type="image", data=sample["jpeg_base64"], mime_type="image/jpeg")
        )
    return blocks


@mcp.tool()
def set_preview_settings(
    low: float | None = None,
    high: float | None = None,
    gain: float | None = None,
    expected_revision: int | None = None,
    mode: Literal["color", "motion"] | None = None,
    method: Literal["linear", "riesz", "pulse"] | None = None,
    rppg_method: Literal["auto", "pos", "chrom"] | None = None,
    reason: str = "",
    reset: bool = False,
) -> dict:
    """Update live preview band/gain settings with backend validation and stale-revision protection, or reset to defaults."""
    _check_rate_limit()
    if reset:
        data = _request(
            "POST",
            "/api/settings/reset",
            payload={"actor": "ai", "reason": reason or "AI reset to defaults"},
        )
        return {
            "revision": data["revision"],
            "config": data["config"],
            "warnings": data.get("warnings", []),
        }

    if expected_revision is None:
        raise ValueError("expected_revision is required; call get_session_status first.")

    current = _request("GET", "/api/status")
    cfg = dict(current["config"])
    if low is not None:
        cfg["low"] = float(low)
    if high is not None:
        cfg["high"] = float(high)
    if gain is not None:
        cfg["gain"] = float(gain)
    if mode is not None:
        cfg["mode"] = mode
    if method is not None:
        cfg["method"] = method
    if rppg_method is not None:
        cfg["rppg_method"] = rppg_method

    payload = {
        **cfg,
        "expected_revision": int(expected_revision),
        "actor": "ai",
        "reason": reason or "AI preview tuning",
    }
    updated = _request("PUT", "/api/settings", payload=payload)
    return {
        "revision": updated["revision"],
        "filter_revision": updated["filter_revision"],
        "config": updated["config"],
        "clipping_pct": updated["clipping"],
        "warnings": updated.get("warnings", []),
    }


@mcp.tool()
def run_band_sweep(
    low_hz: float = 1.0,
    high_hz: float = 14.0,
    step_hz: float = 1.0,
    settle_s: float = 3.0,
    measure_s: float = 1.5,
    gain: float = 15.0,
    expected_revision: int | None = None,
    target_roi: list[float] | None = None,
    reference_roi: list[float] | None = None,
    wait: bool = True,
    stop: bool = False,
) -> dict:
    """Step through frequency bands on the live feed and return per-band vibration scores for the graph, or stop an active sweep.
    Optional target_roi / reference_roi are normalized [x, y, w, h] boxes in [0, 1] if not already drawn in the UI.
    """
    _check_rate_limit()
    if stop:
        return _request("POST", "/api/sweep/stop")

    started = _request(
        "POST",
        "/api/sweep/start",
        payload={
            "low_hz": float(low_hz),
            "high_hz": float(high_hz),
            "step_hz": float(step_hz),
            "settle_s": float(settle_s),
            "measure_s": float(measure_s),
            "gain": float(gain),
            "expected_revision": expected_revision,
            "target_roi": target_roi,
            "reference_roi": reference_roi,
            "actor": "ai",
        },
    )
    if not wait:
        return started

    total_bands = max(1, int(started.get("total_bands", 1)))
    deadline = time.monotonic() + total_bands * (float(settle_s) + float(measure_s)) + 25.0
    latest = started
    while latest.get("state") == "running" and time.monotonic() < deadline:
        time.sleep(0.4)
        latest = _request("GET", "/api/sweep/status")
    return latest


if __name__ == "__main__":
    mcp.run(transport="stdio")
