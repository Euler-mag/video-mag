"""Streaming Riesz phase magnification on CUDA.

Optimized for NVIDIA RTX GPUs:
- Runs the Gaussian/Laplacian pyramid on 1-channel luminance (3x less memory & compute
  than repeating luminance to 3 channels).
- Fuses Riesz central differences, phase accumulation, multi-stage SOS bandpass,
  5x5 amplitude-weighted smoothing, and phase-shift reconstruction in Triton kernels.
- Supports zero-copy GPU NV12 input and direct CUDA nvJPEG preview encoding.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda_kernels as ck
from .evm_cuda import CudaMagnifier


class RieszMagnifier(CudaMagnifier):
    def __init__(self, **settings):
        super().__init__(**settings)
        self.reference = {}
        self.phase = {}
        self.derivative_x = torch.tensor([[-0.5, 0.0, 0.5]], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 3)
        self.derivative_y = self.derivative_x.transpose(-1, -2)
        kernel_1d = torch.tensor([1, 4, 6, 4, 1], device="cuda", dtype=torch.float32) / 16.0
        self.kernel_1ch = (kernel_1d[:, None] * kernel_1d[None, :])[None, None].contiguous()

        self._riesz_coeffs_zi = [
            (
                float(b0 / a0),
                float(b1 / a0),
                float(b2 / a0),
                float(a1 / a0),
                float(a2 / a0),
                float(self.initial[i, 0]),
                float(self.initial[i, 1]),
            )
            for i, (b0, b1, b2, a0, a1, a2) in enumerate(self.sos)
        ]

        # Preallocated 1-channel Riesz workspaces
        self._riesz_ws_shape: tuple[int, int] | None = None
        self._lum_pyr: list[torch.Tensor] = []
        self._lum_lap: list[torch.Tensor] = []
        self._lum_mod: list[torch.Tensor] = []
        self._lum_tmp: list[torch.Tensor] = []
        self._riesz_state: list[dict[str, torch.Tensor]] = []
        self._hsum_fa_buf: torch.Tensor | None = None
        self._hsum_a_buf: torch.Tensor | None = None
        self._riesz_initialized: bool = False

    def _ensure_riesz_workspace(self, height: int, width: int) -> None:
        self._ensure_workspace(height, width)
        if self._riesz_ws_shape == (height, width):
            return
        self._riesz_ws_shape = (height, width)
        self._riesz_initialized = False
        self.reference.clear()
        self.phase.clear()

        shapes = [(height, width)]
        h, w = height, width
        for _ in range(self.levels):
            if min(h, w) < 8:
                break
            h, w = (h + 1) // 2, (w + 1) // 2
            shapes.append((h, w))

        self._lum_pyr = [torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda") for sh, sw in shapes]
        self._lum_lap = [torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda") for sh, sw in shapes[:-1]]
        self._lum_mod = [torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda") for sh, sw in shapes[:-1]]
        self._lum_tmp = [torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda") for sh, sw in shapes]
        self._hsum_fa_buf = torch.empty((height * width,), dtype=torch.float32, device="cuda")
        self._hsum_a_buf = torch.empty((height * width,), dtype=torch.float32, device="cuda")

        n_sec = len(self._riesz_coeffs_zi)
        self._riesz_state = []
        for sh, sw in shapes[:-1]:
            self._riesz_state.append({
                "ref_b": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "ref_rx": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "ref_ry": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "phase": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "z1": torch.empty((n_sec, 1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "z2": torch.empty((n_sec, 1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "filt_amp": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "amp": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
                "norm": torch.empty((1, 1, sh, sw), dtype=torch.float32, device="cuda"),
            })

    def _down_1ch(self, image: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(image, (2, 2, 2, 2), mode="reflect"), self.kernel_1ch, stride=2)

    def _up_1ch(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        height, width = target.shape[-2:]
        expanded = torch.zeros((1, 1, image.shape[-2] * 2, image.shape[-1] * 2),
                               device="cuda", dtype=torch.float32)
        expanded[:, :, ::2, ::2] = image
        result = F.conv2d(F.pad(expanded, (2, 2, 2, 2), mode="reflect"), self.kernel_1ch * 4)
        return result[:, :, :height, :width]

    def _run_riesz_on_gpu(self, write_bgr: bool, write_rgb: bool) -> None:
        if self._use_triton:
            n_levels = len(self._lum_pyr)
            ck.bgr_to_lum(self._gpu_bgr_f32, self._lum_pyr[0])
            for i in range(n_levels - 1):
                ck.pyr_down_5x5(self._lum_pyr[i], self._lum_pyr[i + 1])

            is_first = not self._riesz_initialized
            for index in range(n_levels - 1):
                ck.pyr_up_polyphase(
                    self._lum_pyr[index + 1],
                    self._lum_lap[index],
                    aux=self._lum_pyr[index],
                    fuse_mode=1,
                )
                st = self._riesz_state[index]
                sh, sw = self._lum_lap[index].shape[-2:]
                hsum_fa = self._hsum_fa_buf[: sh * sw].view(1, 1, sh, sw)
                hsum_a = self._hsum_a_buf[: sh * sw].view(1, 1, sh, sw)
                ck.riesz_band_step_fused(
                    self._lum_lap[index],
                    st["ref_b"],
                    st["ref_rx"],
                    st["ref_ry"],
                    st["phase"],
                    st["z1"],
                    st["z2"],
                    st["filt_amp"],
                    st["amp"],
                    st["norm"],
                    self._lum_mod[index],
                    self._riesz_coeffs_zi,
                    float(self.gain),
                    is_first=is_first,
                    hsum_fa=hsum_fa,
                    hsum_a=hsum_a,
                )
            self._riesz_initialized = True

            cur = self._lum_pyr[-1]
            for index in range(n_levels - 2, -1, -1):
                ck.pyr_up_polyphase(
                    cur,
                    self._lum_tmp[index],
                    aux=self._lum_mod[index],
                    fuse_mode=2,
                )
                cur = self._lum_tmp[index]

            ck.add_lum_delta_to_u8_clip(
                self._gpu_bgr_f32,
                cur,
                self._lum_pyr[0],
                self._clip_counter,
                bgr_u8=self._gpu_out_bgr_u8 if write_bgr else None,
                rgb_u8=self._gpu_out_rgb_u8 if write_rgb else None,
            )
            return

        # Non-Triton 1-channel PyTorch fallback
        image = self._gpu_bgr_f32
        luminance = image[:, 0:1] * 0.114 + image[:, 1:2] * 0.587 + image[:, 2:3] * 0.299
        gaussian = [luminance]
        for _ in range(self.levels):
            if min(gaussian[-1].shape[-2:]) < 8:
                break
            gaussian.append(self._down_1ch(gaussian[-1]))
        bands = []
        for index, target in enumerate(gaussian[:-1]):
            band = target - self._up_1ch(gaussian[index + 1], target)
            rx = F.conv2d(F.pad(band, (1, 1, 0, 0), mode="replicate"), self.derivative_x)
            ry = F.conv2d(F.pad(band, (0, 0, 1, 1), mode="replicate"), self.derivative_y)
            quadrature = torch.cat([band, rx, ry], dim=1)
            if index not in self.reference:
                self.reference[index] = quadrature
                self.phase[index] = torch.zeros_like(rx)
            old = self.reference[index]
            dot = (quadrature * old).sum(dim=1, keepdim=True)
            cross_x = rx * old[:, :1] - band * old[:, 1:2]
            cross_y = ry * old[:, :1] - band * old[:, 2:3]
            norm = torch.sqrt(rx * rx + ry * ry + 1e-12)
            signed_cross = (cross_x * rx + cross_y * ry) / norm
            self.phase[index] = self.phase[index] + torch.atan2(signed_cross, dot + 1e-12)
            self.reference[index] = quadrature
            filtered = self.bandpass(index, self.phase[index])
            amplitude = torch.sqrt((quadrature * quadrature).sum(dim=1, keepdim=True) + 1e-12)
            smoothed = F.avg_pool2d(filtered * amplitude, 5, stride=1, padding=2) / (
                F.avg_pool2d(amplitude, 5, stride=1, padding=2) + 1e-6
            )
            angle = self.gain * smoothed
            modified = band * torch.cos(angle) - norm * torch.sin(angle)
            bands.append(modified)
        result = gaussian[-1]
        for band in reversed(bands):
            result = self._up_1ch(result, band) + band
        out = image + (result - luminance)
        self._pack_result(out, write_bgr=write_bgr, write_rgb=write_rgb)

    @torch.inference_mode()
    def process(self, frame):
        if self.gain == 0:
            self.clipped = 0.0
            return frame.copy()
        height, width = frame.shape[:2]
        self._ensure_riesz_workspace(height, width)

        np.copyto(self._pinned_in_np, frame)
        self._gpu_u8_in.copy_(self._pinned_in, non_blocking=True)
        ck.hwc_bgr_u8_to_nchw_f32(self._gpu_u8_in, self._gpu_bgr_f32)

        self._run_riesz_on_gpu(write_bgr=True, write_rgb=False)
        self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)
        clip_total = int(self._clip_counter.item())
        self.clipped = clip_total / float(height * width * 3)
        return self._pinned_out_np.copy()

    @torch.inference_mode()
    def process_live_nv12(
        self,
        nv12_buf: np.ndarray,
        height: int,
        width: int,
        need_cpu_frames: bool = False,
        encode_preview: bool = True,
        jpeg_quality: int = 85,
    ) -> dict:
        self._ensure_nv12_workspace(height, width)
        self._ensure_riesz_workspace(height, width)
        np.copyto(self._pinned_nv12_np, nv12_buf)
        self._gpu_nv12_in.copy_(self._pinned_nv12, non_blocking=True)

        use_nvjpeg = encode_preview and ck.nvjpeg_available()
        want_orig_bgr = need_cpu_frames or (encode_preview and not use_nvjpeg)
        ck.nv12_to_bgr_f32(
            self._gpu_nv12_in,
            height,
            width,
            self._gpu_bgr_f32,
            rgb_u8=self._gpu_orig_rgb_u8 if use_nvjpeg else None,
            bgr_u8=self._gpu_orig_bgr_u8 if want_orig_bgr else None,
        )

        if self.gain == 0:
            self.clipped = 0.0
            t_prev = time.monotonic()
            orig_jpg = (
                ck.encode_jpeg_cuda(self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb)
                if use_nvjpeg
                else None
            )
            preview_ms = (time.monotonic() - t_prev) * 1000.0 if use_nvjpeg else 0.0
            orig_cpu = None
            amp_cpu = None
            if want_orig_bgr:
                self._pinned_orig_bgr.copy_(self._gpu_orig_bgr_u8, non_blocking=True)
                torch.cuda.synchronize()
                orig_cpu = self._pinned_orig_bgr_np.copy()
                amp_cpu = orig_cpu.copy()
            return {
                "orig_bgr": orig_cpu,
                "amp_bgr": amp_cpu,
                "orig_jpeg": orig_jpg,
                "amp_jpeg": orig_jpg,
                "preview_ms": preview_ms,
            }

        want_amp_bgr = need_cpu_frames or (encode_preview and not use_nvjpeg)
        self._run_riesz_on_gpu(write_bgr=want_amp_bgr, write_rgb=use_nvjpeg)

        if want_orig_bgr:
            self._pinned_orig_bgr.copy_(self._gpu_orig_bgr_u8, non_blocking=True)
        if want_amp_bgr:
            self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)

        orig_jpg = None
        amp_jpg = None
        preview_ms = 0.0
        if use_nvjpeg:
            t_prev = time.monotonic()
            orig_jpg, amp_jpg = ck.encode_jpeg_pair_cuda(
                self._gpu_orig_rgb_u8,
                self._gpu_out_rgb_u8,
                quality=jpeg_quality,
                dst_orig_buf=self._gpu_prev_orig_rgb,
                dst_amp_buf=self._gpu_prev_amp_rgb,
            )
            preview_ms = (time.monotonic() - t_prev) * 1000.0

        clip_total = int(self._clip_counter.item())
        self.clipped = clip_total / float(height * width * 3)

        return {
            "orig_bgr": self._pinned_orig_bgr_np.copy() if want_orig_bgr else None,
            "amp_bgr": self._pinned_out_np.copy() if want_amp_bgr else None,
            "orig_jpeg": orig_jpg,
            "amp_jpeg": amp_jpg,
            "preview_ms": preview_ms,
        }

    @torch.inference_mode()
    def process_live_bgr(
        self,
        frame: np.ndarray,
        need_cpu_amp: bool = True,
        encode_preview: bool = True,
        jpeg_quality: int = 85,
    ) -> dict:
        height, width = frame.shape[:2]
        self._ensure_riesz_workspace(height, width)
        use_nvjpeg = encode_preview and ck.nvjpeg_available()

        np.copyto(self._pinned_in_np, frame)
        self._gpu_u8_in.copy_(self._pinned_in, non_blocking=True)
        ck.hwc_bgr_u8_to_nchw_f32(
            self._gpu_u8_in,
            self._gpu_bgr_f32,
            rgb_u8=self._gpu_orig_rgb_u8 if use_nvjpeg else None,
        )

        if self.gain == 0:
            self.clipped = 0.0
            t_prev = time.monotonic()
            orig_jpg = (
                ck.encode_jpeg_cuda(self._gpu_orig_rgb_u8, quality=jpeg_quality, dst_buf=self._gpu_prev_orig_rgb)
                if use_nvjpeg
                else None
            )
            preview_ms = (time.monotonic() - t_prev) * 1000.0 if use_nvjpeg else 0.0
            return {
                "orig_bgr": frame,
                "amp_bgr": frame.copy() if need_cpu_amp else None,
                "orig_jpeg": orig_jpg,
                "amp_jpeg": orig_jpg,
                "preview_ms": preview_ms,
            }

        want_amp_bgr = need_cpu_amp or (encode_preview and not use_nvjpeg)
        self._run_riesz_on_gpu(write_bgr=want_amp_bgr, write_rgb=use_nvjpeg)
        if want_amp_bgr:
            self._pinned_out.copy_(self._gpu_out_bgr_u8, non_blocking=True)

        orig_jpg = None
        amp_jpg = None
        preview_ms = 0.0
        if use_nvjpeg:
            t_prev = time.monotonic()
            orig_jpg, amp_jpg = ck.encode_jpeg_pair_cuda(
                self._gpu_orig_rgb_u8,
                self._gpu_out_rgb_u8,
                quality=jpeg_quality,
                dst_orig_buf=self._gpu_prev_orig_rgb,
                dst_amp_buf=self._gpu_prev_amp_rgb,
            )
            preview_ms = (time.monotonic() - t_prev) * 1000.0

        clip_total = int(self._clip_counter.item())
        self.clipped = clip_total / float(height * width * 3)

        return {
            "orig_bgr": frame,
            "amp_bgr": self._pinned_out_np.copy() if want_amp_bgr else None,
            "orig_jpeg": orig_jpg,
            "amp_jpeg": amp_jpg,
            "preview_ms": preview_ms,
        }
