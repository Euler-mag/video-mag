"""Tests for live session revisions, settings reset, preview samples, and timestamped recording."""
import base64
import csv
import json
import time

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app import recording as rec_mod
from app.capture import RateLimitError, RevisionConflictError, Session


def test_original_recording_saves_mp4_timestamps_and_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(rec_mod, "RECORDINGS", tmp_path)
    session = Session()
    try:
        session.configure({"mode": "motion", "gain": 10, "low": 0.7, "high": 3.0, "fps": 30, "device": "cpu"})
        session.start("demo")
        deadline = time.monotonic() + 4.0
        while session.status()["frames"] < 5 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert session.status()["state"] == "running"

        st = session.start_recording(mode="original")
        assert st["recording"] is True
        assert st["recording_mode"] == "original"
        time.sleep(0.55)
        result = session.stop_recording()

        assert result["mode"] == "original"
        assert result["frames"] >= 6
        assert result["has_timestamps"] is True
        assert result["actual_fps"] is not None and result["actual_fps"] > 10

        paths = rec_mod.recording_paths(result["id"])
        assert paths["video"].is_file() and paths["video"].stat().st_size > 1000
        assert paths["timestamps"].is_file()
        assert paths["meta"].is_file()

        with paths["timestamps"].open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == result["frames"]
        ts = [float(r["monotonic_s"]) for r in rows]
        assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))

        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        assert meta["id"] == result["id"]
        assert meta["frames"] == result["frames"]

        listed = rec_mod.list_recordings()
        assert any(item["id"] == result["id"] and item["has_timestamps"] for item in listed)
    finally:
        if session.recording is not None:
            session.stop_recording()
        session.stop()


def test_settings_revision_conflict_reset_and_audit_log():
    session = Session()
    r0 = session.status()["revision"]
    s1 = session.configure({"mode": "motion", "gain": 12, "low": 1.0, "high": 4.0, "fps": 30}, expected_revision=r0, actor="ai", reason="Initial tune")
    assert s1["revision"] == r0 + 1
    assert s1["change_log"][-1]["actor"] == "ai"
    assert s1["change_log"][-1]["reason"] == "Initial tune"

    with pytest.raises(RevisionConflictError):
        session.configure({"mode": "motion", "gain": 20, "low": 1.0, "high": 4.0, "fps": 30}, expected_revision=r0, actor="ai")

    s2 = session.reset_settings(actor="user", reason="Back to safe defaults")
    assert s2["revision"] == s1["revision"] + 1
    assert s2["config"]["gain"] == 20.0
    assert s2["config"]["mode"] == "color"
    assert s2["change_log"][-1]["reason"] == "Back to safe defaults"


def test_preview_samples_bounds_and_rate_limit():
    session = Session()
    try:
        session.configure({"mode": "motion", "gain": 10, "low": 0.7, "high": 3.0, "fps": 30, "device": "cpu"})
        session.start("demo")
        deadline = time.monotonic() + 4.0
        while session.status()["frames"] < 8 and time.monotonic() < deadline:
            time.sleep(0.02)

        with pytest.raises(ValueError):
            session.get_preview_samples(kind="amplified", count=5)
        with pytest.raises(ValueError):
            session.get_preview_samples(kind="amplified", count=0)

        out = session.get_preview_samples(kind="amplified", count=3)
        assert out["kind"] == "amplified"
        assert 1 <= out["count"] <= 3
        raw = base64.b64decode(out["samples"][0]["jpeg_base64"])
        assert raw.startswith(b"\xff\xd8")

        # Exhaust rate limit (12 calls within 10s; 1 already used)
        for _ in range(11):
            session.get_preview_samples(kind="original", count=1)
        with pytest.raises(RateLimitError):
            session.get_preview_samples(kind="original", count=1)
    finally:
        session.stop()


def test_api_stale_revision_returns_409_and_rois_endpoint(monkeypatch):
    fresh = Session()
    monkeypatch.setattr(app_main, "session", fresh)
    client = TestClient(app_main.app)

    status = client.get("/api/status").json()
    rev = status["revision"]
    cfg = status["config"]

    ok = client.put("/api/settings", json={**cfg, "gain": 15, "expected_revision": rev, "actor": "ai", "reason": "Test"})
    assert ok.status_code == 200
    assert ok.json()["revision"] == rev + 1

    stale = client.put("/api/settings", json={**cfg, "gain": 25, "expected_revision": rev, "actor": "ai", "reason": "Stale"})
    assert stale.status_code == 409

    roi_resp = client.put("/api/rois", json={"target": [0.2, 0.2, 0.3, 0.3], "reference": [0.05, 0.05, 0.15, 0.15]})
    assert roi_resp.status_code == 200
    assert roi_resp.json()["rois"]["target"] == [0.2, 0.2, 0.3, 0.3]

    bad_roi = client.put("/api/rois", json={"target": [0.9, 0.9, 0.5, 0.5]})
    assert bad_roi.status_code == 400
