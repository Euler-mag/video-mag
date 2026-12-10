"""Tests for high-speed camera parsing/resolution and RTX CUDA/Triton magnification kernels."""
import time
import numpy as np
import pytest

from app import capture as cap_mod
from app.evm import Magnifier

SAMPLE_SCRCPY_LIST = """
[server] INFO: List of cameras:
    --camera-id=0    (back, 4080x3060, fps={15, 20, 24, 30}, zoom-range=[0.55, 8])
        - 3840x2160
        - 2560x1440
        - 1920x1080
        - 1280x720
      High speed capture (--camera-high-speed):
        - 1280x720 (fps={120, 240})
        - 1920x1080 (fps={120, 240})
    --camera-id=2    (back, 4000x3000, fps={15, 20, 24, 30}, zoom-range=[1, 8])
        - 1920x1080
        - 1280x720
"""


def test_parse_camera_list_extracts_high_speed_profiles():
    cams = cap_mod.parse_camera_list(SAMPLE_SCRCPY_LIST)
    assert len(cams) == 2

    cam0 = cams[0]
    assert cam0["id"] == "0"
    assert cam0["normal_fps"] == [15, 20, 24, 30]
    assert cam0["fps"] == [15, 20, 24, 30, 60]
    assert cam0["high_speed"] == {"1280x720": [120, 240], "1920x1080": [120, 240]}
    assert "1920x1080" in cam0["sizes"]
    assert "3840x2160" in cam0["sizes"]

    cam2 = cams[1]
    assert cam2["id"] == "2"
    assert cam2["normal_fps"] == [15, 20, 24, 30]
    assert cam2["fps"] == [15, 20, 24, 30]
    assert cam2["high_speed"] == {}


def test_resolve_camera_capture_mode_selects_high_speed_and_rejects_unsupported(monkeypatch):
    parsed = cap_mod.parse_camera_list(SAMPLE_SCRCPY_LIST)
    monkeypatch.setattr(cap_mod, "cameras", lambda serial, use_cache=False: {"cameras": parsed, "details": ""})

    # Normal 30 FPS does not require high-speed mode
    assert cap_mod.resolve_camera_capture_mode("DEV", "0", "3840x2160", 30) == (False, 30, None)

    # 60 FPS on cam 0 at 1080p uses 120fps high-speed sensor decimated to max-fps=60
    assert cap_mod.resolve_camera_capture_mode("DEV", "0", "1920x1080", 60) == (True, 120, 60)
    assert cap_mod.resolve_camera_capture_mode("DEV", None, "1280x720", 60) == (True, 120, 60)

    # 60 FPS on cam 0 at unsupported 1440p raises actionable error
    with pytest.raises(ValueError, match="1920x1080"):
        cap_mod.resolve_camera_capture_mode("DEV", "0", "2560x1440", 60)

    # 60 FPS on cam 2 (no high-speed) raises actionable error
    with pytest.raises(ValueError, match="only supports up to 30 FPS"):
        cap_mod.resolve_camera_capture_mode("DEV", "2", "1920x1080", 60)


def test_demo_60fps_session_runs_and_delivers_jpegs():
    session = cap_mod.Session()
    try:
        session.configure(dict(mode="motion", method="linear", gain=10, low=0.7, high=3.0, fps=60, device="auto"))
        session.start("demo")
        deadline = time.monotonic() + 4.0
        while session.status()["frames"] < 40 and time.monotonic() < deadline:
            time.sleep(0.02)
        st = session.status()
        assert st["state"] == "running"
        assert st["frames"] >= 40
        assert st["fps"] >= 45.0
        for jpg in session.frames.values():
            assert jpg is not None and jpg.startswith(b"\xff\xd8")
    finally:
        session.stop()


def _cuda_ready() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_ready(), reason="CUDA GPU not available in this Python environment")
@pytest.mark.parametrize("mode", ["color", "motion"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_cuda_magnifier_matches_cpu_across_modes_and_orders(mode, order):
    from app.evm_cuda import CudaMagnifier

    rng = np.random.default_rng(11 + order)
    base = rng.integers(30, 220, (73, 97, 3), dtype=np.uint8)

    # Zero gain exact identity
    zproc = CudaMagnifier(mode=mode, gain=0, low=0.7, high=3.0, fps=30, order=order)
    assert np.array_equal(zproc.process(base), base)
    assert zproc.clipped == 0.0

    # Static scene exact identity
    sproc = CudaMagnifier(mode=mode, gain=30, low=0.7, high=3.0, fps=30, order=order)
    for _ in range(15):
        assert np.array_equal(sproc.process(base), base)

    # Oscillating signal matches CPU Magnifier
    gpu_proc = CudaMagnifier(mode=mode, gain=12, low=0.7, high=3.0, fps=30, order=order)
    cpu_proc = Magnifier(mode=mode, gain=12, low=0.7, high=3.0, fps=30, order=order)
    max_diff = 0
    for i in range(30):
        f = base.copy()
        delta = int(round(3.0 * np.sin(2.0 * np.pi * 1.4 * i / 30.0)))
        f[:, :, 1] = np.clip(f[:, :, 1].astype(np.int32) + delta, 0, 255).astype(np.uint8)
        og = gpu_proc.process(f)
        oc = cpu_proc.process(f)
        max_diff = max(max_diff, int(np.max(np.abs(og.astype(np.int32) - oc.astype(np.int32)))))
    assert max_diff <= 2


@pytest.mark.skipif(not _cuda_ready(), reason="CUDA GPU not available in this Python environment")
def test_riesz_cuda_triton_matches_pytorch_fallback_and_nv12_live():
    from app.riesz_cuda import RieszMagnifier

    rng = np.random.default_rng(19)
    base = rng.integers(30, 220, (73, 97, 3), dtype=np.uint8)

    tri = RieszMagnifier(mode="motion", gain=15, low=0.7, high=3.0, fps=30, order=2)
    ref = RieszMagnifier(mode="motion", gain=15, low=0.7, high=3.0, fps=30, order=2)
    ref._use_triton = False
    max_diff = 0
    for i in range(18):
        f = np.roll(base, i % 2, axis=1) if i > 0 else base
        o1 = tri.process(f)
        o2 = ref.process(f)
        max_diff = max(max_diff, int(np.max(np.abs(o1.astype(np.int32) - o2.astype(np.int32)))))
    assert max_diff <= 1

    # Live NV12 + nvJPEG path
    h, w = 128, 160
    nv12 = np.full(h * w * 3 // 2, 128, dtype=np.uint8)
    nv12[: h * w] = 140
    res = tri.process_live_nv12(nv12, h, w, need_cpu_frames=True, encode_preview=True)
    assert res["orig_bgr"].shape == (h, w, 3)
    assert res["amp_bgr"].shape == (h, w, 3)
    if res["orig_jpeg"] is not None:
        assert res["orig_jpeg"].startswith(b"\xff\xd8")
        assert res["amp_jpeg"].startswith(b"\xff\xd8")


@pytest.mark.skipif(not _cuda_ready(), reason="CUDA GPU not available in this Python environment")
def test_pulse_cuda_live_nv12_and_bgr():
    from app.pulse import CudaLivePulseMagnifier

    proc = CudaLivePulseMagnifier(
        mode="color", gain=20, low=0.7, high=3.0, fps=30, levels=3, order=2, target_roi=[0.2, 0.2, 0.5, 0.5]
    )
    h, w = 128, 160
    nv12 = np.full(h * w * 3 // 2, 128, dtype=np.uint8)
    nv12[: h * w] = 150
    res = proc.process_live_nv12(nv12, h, w, need_cpu_frames=True, encode_preview=True)
    assert res["orig_bgr"].shape == (h, w, 3)
    assert res["amp_bgr"].shape == (h, w, 3)
    if res["orig_jpeg"] is not None:
        assert res["orig_jpeg"].startswith(b"\xff\xd8")
