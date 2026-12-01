"""Tests for Method A live band sweep and the 4-tool locked-down MCP server."""
import socket
import threading
import time

import pytest
import uvicorn

from app import main as app_main
from app.capture import Session
from app.sweep import BandSweepManager
import mcp_server


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_band_sweep_validation_and_peak_detection_on_demo():
    session = Session()
    sweep = BandSweepManager(session)
    try:
        # Cannot sweep before capture is running
        with pytest.raises(ValueError, match="Start live capture"):
            sweep.start(low_hz=0.5, high_hz=3.5, target_roi=[0.55, 0.2, 0.35, 0.6])

        session.configure({"mode": "motion", "method": "linear", "gain": 10, "low": 0.7, "high": 3.0, "fps": 30, "device": "cpu"})
        session.start("demo")
        deadline = time.monotonic() + 4.0
        while session.status()["frames"] < 5 and time.monotonic() < deadline:
            time.sleep(0.02)

        # Missing target ROI rejected
        with pytest.raises(ValueError, match="Target ROI"):
            sweep.start(low_hz=0.5, high_hz=3.5)

        # Invalid bands rejected
        with pytest.raises(ValueError, match="low_hz"):
            sweep.start(low_hz=4.0, high_hz=2.0, target_roi=[0.55, 0.2, 0.35, 0.6])
        with pytest.raises(ValueError, match="low_hz"):
            sweep.start(low_hz=1.0, high_hz=16.0, target_roi=[0.55, 0.2, 0.35, 0.6])

        # Demo moving stripe is at 1.2 Hz on the right half (x ~ 0.72), static background at top-left
        target = [0.60, 0.25, 0.25, 0.50]
        ref = [0.02, 0.02, 0.08, 0.08]
        rev = session.status()["revision"]
        sweep.start(
            low_hz=0.7,
            high_hz=3.7,
            step_hz=1.0,
            settle_s=0.6,
            measure_s=0.6,
            gain=15.0,
            expected_revision=rev,
            target_roi=target,
            reference_roi=ref,
        )

        wait_until = time.monotonic() + 12.0
        while sweep.status()["state"] == "running" and time.monotonic() < wait_until:
            time.sleep(0.1)

        final = sweep.status()
        assert final["state"] == "completed"
        assert len(final["results"]) == 3
        assert final["peak_band"] is not None
        # 1.2 Hz signal lies inside the first band (0.7–1.7 Hz)
        assert final["peak_band"]["low_hz"] == pytest.approx(0.7, abs=0.05)
        assert final["peak_band"]["score"] > final["results"][-1]["score"]
    finally:
        sweep.stop()
        session.stop()


def test_band_sweep_aborts_when_human_changes_settings_mid_sweep():
    session = Session()
    sweep = BandSweepManager(session)
    try:
        session.configure({"mode": "motion", "method": "linear", "gain": 10, "low": 0.7, "high": 3.0, "fps": 30, "device": "cpu"})
        session.start("demo")
        deadline = time.monotonic() + 4.0
        while session.status()["frames"] < 5 and time.monotonic() < deadline:
            time.sleep(0.02)

        sweep.start(
            low_hz=1.0,
            high_hz=5.0,
            step_hz=1.0,
            settle_s=2.0,
            measure_s=1.0,
            target_roi=[0.6, 0.25, 0.25, 0.5],
        )
        time.sleep(0.25)
        assert sweep.status()["state"] == "running"

        # Human changes gain externally -> sweep must abort cleanly and keep human's gain
        session.configure({"mode": "motion", "method": "linear", "gain": 33, "low": 1.0, "high": 4.0, "fps": 30, "device": "cpu"}, actor="user")
        wait_until = time.monotonic() + 3.0
        while sweep.status()["state"] == "running" and time.monotonic() < wait_until:
            time.sleep(0.05)

        assert sweep.status()["state"] == "aborted"
        assert session.status()["config"]["gain"] == 33
    finally:
        sweep.stop()
        session.stop()


def test_mcp_server_four_tools_end_to_end(monkeypatch):
    fresh_session = Session()
    fresh_sweep = BandSweepManager(fresh_session)
    monkeypatch.setattr(app_main, "session", fresh_session)
    monkeypatch.setattr(app_main, "sweep_manager", fresh_sweep)
    mcp_server._call_times.clear()

    port = _free_port()
    config = uvicorn.Config(app_main.app, host="127.0.0.1", port=port, log_level="error", loop="asyncio")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    monkeypatch.setenv("VIDEO_MAG_API_URL", f"http://127.0.0.1:{port}")
    try:
        # Wait for local test server to listen
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)

        # Start demo capture on backend
        fresh_session.configure({"mode": "motion", "method": "linear", "gain": 10, "low": 0.7, "high": 3.0, "fps": 30, "device": "cpu"})
        fresh_session.set_rois(target=[0.60, 0.25, 0.25, 0.50], reference=[0.02, 0.02, 0.08, 0.08])
        fresh_session.start("demo")
        deadline = time.monotonic() + 4.0
        while fresh_session.status()["frames"] < 8 and time.monotonic() < deadline:
            time.sleep(0.02)

        # 1. get_session_status
        st = mcp_server.get_session_status()
        assert st["state"] == "running"
        rev = st["revision"]

        # 2. get_preview_samples
        blocks = mcp_server.get_preview_samples(kind="amplified", count=2)
        assert len(blocks) == 3  # 1 TextContent + 2 ImageContent
        assert blocks[1].type == "image"
        with pytest.raises(ValueError):
            mcp_server.get_preview_samples(kind="amplified", count=10)

        # 3. set_preview_settings (valid + stale revision rejection)
        updated = mcp_server.set_preview_settings(low=0.8, high=2.5, gain=18, expected_revision=rev, reason="Boost 1.2 Hz clarity")
        assert updated["revision"] == rev + 1
        assert updated["config"]["gain"] == 18

        with pytest.raises(RuntimeError, match="409"):
            mcp_server.set_preview_settings(low=1.0, high=3.0, gain=12, expected_revision=rev, reason="Stale attempt")

        # 4. run_band_sweep (wait=True)
        sw = mcp_server.run_band_sweep(low_hz=0.7, high_hz=2.7, step_hz=1.0, settle_s=0.5, measure_s=0.5, gain=15.0, expected_revision=updated["revision"], wait=True)
        assert sw["state"] == "completed"
        assert len(sw["results"]) == 2
        assert sw["peak_band"]["low_hz"] == pytest.approx(0.7, abs=0.05)

        # Non-localhost URL rejected
        monkeypatch.setenv("VIDEO_MAG_API_URL", "https://example.com")
        with pytest.raises(ValueError, match="localhost"):
            mcp_server.get_session_status()
    finally:
        fresh_sweep.stop()
        fresh_session.stop()
        server.should_exit = True
        thread.join(timeout=5)
