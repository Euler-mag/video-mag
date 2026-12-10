"""CUDA implementation of the classical EVM pyramid and temporal filters.

Optimized for NVIDIA RTX GPUs using preallocated workspace buffers, pinned-memory
transfers, fused Triton CUDA kernels (reflect pyrDown, polyphase pyrUp, multi-stage
SOS IIR bandpass, fused u8 pack + clip counting), and optional GPU-native NV12/nvJPEG
streaming.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfilt_zi

from . import cuda_kernels as ck
from .evm import Magnifier


class CudaMagnifier(Magnifier):
    def __init__(self, **settings):
        super().__init__(**settings)
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        torch.empty(1, device="cuda")
        torch.backends.cudnn.benchmark = True

        self.sos = butter(self.order, [self.low, self.high], btype="bandpass",
                          fs=self.fps, output="sos")
        self.initial = sosfilt_zi(self.sos)
        self._sos_coeffs = [
            (
                float(b0 / a0),
                float(b1 / a0),
                float(b2 / a0),
                float(a1 / a0),
                float(a2 / a0),
            )
            for b0, b1, b2, a0, a1, a2 in self.sos
        ]
        self._use_triton = ck.TRITON_AVAILABLE and 1 <= len(self._sos_coeffs) <= 4
        self.states = {}

        # Fallback 2D kernel for non-Triton environments
        kernel = torch.tensor([1, 4, 6, 4, 1], device="cuda", dtype=torch.float32) / 16
        self.kernel = (kernel[:, None] * kernel[None, :])[None, None].repeat(3, 1, 1, 1)

        # Preallocated per-resolution workspaces
        self._ws_shape: tuple[int, int] | None = None
        self._ws_channels: int = 3
        self._pinned_in: torch.Tensor | None = None
        self._pinned_in_np: np.ndarray | None = None
        self._pinned_nv12: torch.Tensor | None = None
        self._pinned_nv12_np: np.ndarray | None = None
        self._pinned_out: torch.Tensor | None = None
        self._pinned_out_np: np.ndarray | None = None
        self._pinned_orig_bgr: torch.Tensor | None = None
        self._pinned_orig_bgr_np: np.ndarray | None = None
        self._gpu_u8_in: torch.Tensor | None = None
        self._gpu_nv12_in: torch.Tensor | None = None
        self._gpu_bgr_f32: torch.Tensor | None = None
        self._gpu_orig_rgb_u8: torch.Tensor | None = None
        self._gpu_orig_bgr_u8: torch.Tensor | None = None
        self._gpu_out_bgr_u8: torch.Tensor | None = None
        self._gpu_out_rgb_u8: torch.Tensor | None = None
        self._gpu_prev_orig_rgb: torch.Tensor | None = None
        self._gpu_prev_amp_rgb: torch.Tensor | None = None
        self._clip_counter: torch.Tensor = torch.zeros(1, device="cuda", dtype=torch.int32)
        self._pyr_bufs: list[torch.Tensor] = []
        self._lap_bufs: list[torch.Tensor] = []
        self._tmp_bufs: list[torch.Tensor] = []
        self._sos_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _ensure_workspace(self, height: int, width: int) -> None:
        if self._ws_shape == (height, width):
            return
        self._ws_shape = (height, width)
        self.states.clear()
        self._sos_states.clear()

        self._pinned_in = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_in_np = self._pinned_in.numpy()
        self._pinned_out = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_out_np = self._pinned_out.numpy()
        self._gpu_u8_in = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._gpu_bgr_f32 = torch.empty((1, 3, height, width), dtype=torch.float32, device="cuda")
        self._gpu_orig_rgb_u8 = torch.empty((3, height, width), dtype=torch.uint8, device="cuda")
        self._gpu_out_bgr_u8 = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._gpu_out_rgb_u8 = torch.empty((3, height, width), dtype=torch.uint8, device="cuda")
        if width > 1920:
            prev_h = max(2, int(round(height * (1920.0 / float(width)))) & ~1)
            self._gpu_prev_orig_rgb = torch.empty((3, prev_h, 1920), dtype=torch.uint8, device="cuda")
            self._gpu_prev_amp_rgb = torch.empty((3, prev_h, 1920), dtype=torch.uint8, device="cuda")
        else:
            self._gpu_prev_orig_rgb = None
            self._gpu_prev_amp_rgb = None

        # Preallocate pyramid levels
        shapes = [(height, width)]
        h, w = height, width
        for _ in range(self.levels):
            if min(h, w) < 8:
                break
            h, w = (h + 1) // 2, (w + 1) // 2
            shapes.append((h, w))

        self._pyr_bufs = [self._gpu_bgr_f32] + [
            torch.empty((1, 3, sh, sw), dtype=torch.float32, device="cuda")
            for sh, sw in shapes[1:]
        ]
        self._lap_bufs = [
            torch.empty((1, 3, sh, sw), dtype=torch.float32, device="cuda")
            for sh, sw in shapes[:-1]
        ]
        self._tmp_bufs = [
            torch.empty((1, 3, sh, sw), dtype=torch.float32, device="cuda")
            for sh, sw in shapes
        ]

    def _ensure_nv12_workspace(self, height: int, width: int) -> None:
        self._ensure_workspace(height, width)
        nv12_len = height * width * 3 // 2
        if self._gpu_nv12_in is not None and self._gpu_nv12_in.numel() == nv12_len:
            return
        self._pinned_nv12 = torch.empty((nv12_len,), dtype=torch.uint8, pin_memory=True)
        self._pinned_nv12_np = self._pinned_nv12.numpy()
        self._gpu_nv12_in = torch.empty((nv12_len,), dtype=torch.uint8, device="cuda")
        self._gpu_orig_bgr_u8 = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._pinned_orig_bgr = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self._pinned_orig_bgr_np = self._pinned_orig_bgr.numpy()

    def down(self, image):
        if self._use_triton and image.is_contiguous():
            _, C, H, W = image.shape
            dst = torch.empty((1, C, (H + 1) // 2, (W + 1) // 2), device="cuda", dtype=torch.float32)
            return ck.pyr_down_5x5(image, dst)
        return F.conv2d(F.pad(image, (2, 2, 2, 2), mode="reflect"), self.kernel, stride=2, groups=3)

    def up(self, image, target):
        height, width = target.shape[-2:]
        if self._use_triton and image.is_contiguous():
            dst = torch.empty((1, image.shape[1], height, width), device="cuda", dtype=torch.float32)
            return ck.pyr_up_polyphase(image, dst)
        expanded = torch.zeros((1, 3, image.shape[-2] * 2, image.shape[-1] * 2),
                               device="cuda", dtype=torch.float32)
        expanded[:, :, ::2, ::2] = image
        result = F.conv2d(F.pad(expanded, (2, 2, 2, 2), mode="reflect"), self.kernel * 4, groups=3)
        return result[:, :, :height, :width]

    def _bandpass_fused(self, key: int, image: torch.Tensor, out: torch.Tensor, add_to_input: bool = False, gain: float = 0.0) -> torch.Tensor:
        if key not in self._sos_states:
            n_sec = len(self._sos_coeffs)
            z1 = torch.empty((n_sec, *image.shape), device="cuda", dtype=torch.float32)
            z2 = torch.empty((n_sec, *image.shape), device="cuda", dtype=torch.float32)
            for i in range(n_sec):
                z1[i].copy_(image).mul_(float(self.initial[i, 0]))
                z2[i].copy_(image).mul_(float(self.initial[i, 1]))
            self._sos_states[key] = (z1, z2)
        z1, z2 = self._sos_states[key]
        return ck.sos_bandpass_fused(image, z1, z2, out, self._sos_coeffs, add_to_input=add_to_input, gain=gain)

    def bandpass(self, key, image):
        if self._use_triton and image.is_contiguous():
            out = torch.empty_like(image)
            return self._bandpass_fused(key, image, out)
        if key not in self.states:
            self.states[key] = [
                [image * float(self.initial[i, 0]), image * float(self.initial[i, 1])]
                for i in range(len(self.sos))
            ]
        result = image
        for i, (b0, b1, b2, a0, a1, a2) in enumerate(self.sos):
            z1, z2 = self.states[key][i]
            output = result * float(b0 / a0) + z1
            self.states[key][i] = [result * float(b1 / a0) - output * float(a1 / a0) + z2,
                                   result * float(b2 / a0) - output * float(a2 / a0)]
            result = output
        return result

    def _run_evm_on_gpu(self) -> torch.Tensor:
        """Execute EVM pyramid + temporal filtering on self._gpu_bgr_f32 and return result tensor (1, 3, H, W)."""
        if self._use_triton:
            n_levels = len(self._pyr_bufs)
            for i in range(n_levels - 1):
                ck.pyr_down_5x5(self._pyr_bufs[i], self._pyr_bufs[i + 1])

            if self.mode == "color":
                top_idx = n_levels - 1
                self._bandpass_fused(0, self._pyr_bufs[top_idx], self._tmp_bufs[top_idx])
                if top_idx == 0:
                    self._tmp_bufs[0].mul_(float(self.gain)).add_(self._pyr_bufs[0])
                    return self._tmp_bufs[0]
                for i in range(top_idx - 1, 0, -1):
                    ck.pyr_up_polyphase(self._tmp_bufs[i + 1], self._tmp_bufs[i])
                # Final level fuses: result = image + gain * up(signal)
                ck.pyr_up_polyphase(
                    self._tmp_bufs[1],
                    self._tmp_bufs[0],
                    aux=self._pyr_bufs[0],
                    fuse_mode=3,
                    gain=float(self.gain),
                )
                return self._tmp_bufs[0]
            else:
                for index in range(n_levels - 1):
                    # Fused Laplacian: layer = gaussian[index] - up(gaussian[index + 1])
                    ck.pyr_up_polyphase(
                        self._pyr_bufs[index + 1],
                        self._lap_bufs[index],
                        aux=self._pyr_bufs[index],
                        fuse_mode=1,
                    )
                    if index > 0:
                        scale_gain = float(self.layer_gain(index, n_levels))
                        self._bandpass_fused(
                            index,
                            self._lap_bufs[index],
                            self._lap_bufs[index],
                            add_to_input=True,
                            gain=scale_gain,
                        )
                cur = self._pyr_bufs[-1]
                for index in range(n_levels - 2, -1, -1):
                    ck.pyr_up_polyphase(
                        cur,
                        self._tmp_bufs[index],
                        aux=self._lap_bufs[index],
                        fuse_mode=2,
                    )
                    cur = self._tmp_bufs[index]
                return cur

        # Non-Triton PyTorch fallback
        image = self._gpu_bgr_f32
        gaussian = [image]
        for _ in range(self.levels):
            if min(gaussian[-1].shape[-2:]) < 8:
                break
            gaussian.append(self.down(gaussian[-1]))
        if self.mode == "color":
            signal = self.bandpass(0, gaussian[-1])
            for target in reversed(gaussian[:-1]):
                signal = self.up(signal, target)
            return image + self.gain * signal
        layers = []
        for index, target in enumerate(gaussian[:-1]):
            layer = target - self.up(gaussian[index + 1], target)
            if index > 0:
                layer = layer + self.layer_gain(index, len(gaussian)) * self.bandpass(index, layer)
            layers.append(layer)
        result = gaussian[-1]
        for layer in reversed(layers):
            result = self.up(result, layer) + layer
        return result

    def _pack_result(
        self,
        result: torch.Tensor,
        write_bgr: bool,
        write_rgb: bool,
    ) -> None:
        if self._use_triton:
            ck.nchw_f32_to_u8_clip(
                result,
                self._clip_counter,
                bgr_u8=self._gpu_out_bgr_u8 if write_bgr else None,
                rgb_u8=self._gpu_out_rgb_u8 if write_rgb else None,
            )
            return
        self._clip_counter.fill_(int(((result < 0) | (result > 1)).sum().item()))
        u8_nchw = (result.clamp(0, 1) * 255).round().byte()[0]
        if write_bgr:
            self._gpu_out_bgr_u8.copy_(u8_nchw.permute(1, 2, 0))
        if write_rgb:
            self._gpu_out_rgb_u8[0].copy_(u8_nchw[2])
            self._gpu_out_rgb_u8[1].copy_(u8_nchw[1])
            self._gpu_out_rgb_u8[2].copy_(u8_nchw[0])

    @torch.inference_mode()
    def process(self, frame):
        if self.gain == 0:
            self.clipped = 0.0
            return frame.copy()
        height, width = frame.shape[:2]
        self._ensure_workspace(height, width)

        np.copyto(self._pinned_in_np, frame)
        self._gpu_u8_in.copy_(self._pinned_in, non_blocking=True)
        ck.hwc_bgr_u8_to_nchw_f32(self._gpu_u8_in, self._gpu_bgr_f32)

        result = self._run_evm_on_gpu()
        self._pack_result(result, write_bgr=True, write_rgb=False)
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
        """Zero-copy GPU live path: NV12 -> CUDA EVM -> nvJPEG previews (+ optional CPU BGR frames)."""
        self._ensure_nv12_workspace(height, width)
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
            amp_jpg = orig_jpg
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
                "amp_jpeg": amp_jpg,
                "preview_ms": preview_ms,
            }

        result = self._run_evm_on_gpu()
        want_amp_bgr = need_cpu_frames or (encode_preview and not use_nvjpeg)
        self._pack_result(result, write_bgr=want_amp_bgr, write_rgb=use_nvjpeg)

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
        """GPU-accelerated live path for BGR uint8 frames (e.g. demo or SW ffmpeg fallback)."""
        height, width = frame.shape[:2]
        self._ensure_workspace(height, width)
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

        result = self._run_evm_on_gpu()
        want_amp_bgr = need_cpu_amp or (encode_preview and not use_nvjpeg)
        self._pack_result(result, write_bgr=want_amp_bgr, write_rgb=use_nvjpeg)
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
