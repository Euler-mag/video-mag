"""Fused Triton CUDA kernels and GPU preview helpers optimized for NVIDIA RTX GPUs."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _tl_libdevice = None
    TRITON_AVAILABLE = False

_NVJPEG_STATUS: bool | None = None


def nvjpeg_available() -> bool:
    """Lazily check whether torchvision CUDA nvJPEG encoding works on this GPU."""
    global _NVJPEG_STATUS
    if _NVJPEG_STATUS is not None:
        return _NVJPEG_STATUS
    if not torch.cuda.is_available():
        _NVJPEG_STATUS = False
        return False
    try:
        from torchvision.io import encode_jpeg

        probe = torch.zeros((3, 16, 16), dtype=torch.uint8, device="cuda")
        encoded = encode_jpeg(probe, quality=80)
        _NVJPEG_STATUS = bool(encoded.numel() > 2)
    except Exception:
        _NVJPEG_STATUS = False
    return _NVJPEG_STATUS


def _downscale_preview_rgb_u8(
    rgb_chw_u8: torch.Tensor,
    max_width: int = 1920,
    dst_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Downscale a contiguous (3, H, W) uint8 RGB CUDA tensor when W > max_width without float32 full-res allocation."""
    _, h, w = rgb_chw_u8.shape
    if max_width <= 0 or w <= max_width:
        return rgb_chw_u8
    new_h = max(2, int(round(h * (max_width / float(w)))) & ~1)
    if TRITON_AVAILABLE and rgb_chw_u8.is_contiguous():
        dst = (
            dst_buf
            if (dst_buf is not None and dst_buf.shape == (3, new_h, max_width))
            else torch.empty((3, new_h, max_width), dtype=torch.uint8, device=rgb_chw_u8.device)
        )
        grid = (triton.cdiv(max_width, 32), triton.cdiv(new_h, 16), 3)
        _resize_rgb_chw_u8_kernel[grid](
            rgb_chw_u8,
            dst,
            h,
            w,
            new_h,
            max_width,
            float(h) / float(new_h),
            float(w) / float(max_width),
            BLOCK_X=32,
            BLOCK_Y=16,
        )
        return dst
    return (
        torch.nn.functional.interpolate(
            rgb_chw_u8[None].float(),
            size=(new_h, max_width),
            mode="bilinear",
            align_corners=False,
        )[0]
        .round_()
        .clamp_(0, 255)
        .byte()
        .contiguous()
    )


def encode_jpeg_cuda(
    rgb_chw_u8: torch.Tensor,
    quality: int = 85,
    max_width: int = 1920,
    dst_buf: torch.Tensor | None = None,
) -> bytes:
    """Encode a contiguous (3, H, W) uint8 RGB CUDA tensor directly via NVIDIA nvJPEG.

    Resolutions up to 1920px wide (including 720p and 1080p) are encoded at native
    resolution; 1440p/4K previews are downscaled on GPU to keep preview encoding and
    desktop MJPEG decoding locked at 60 FPS while processing stays at full resolution.
    """
    from torchvision.io import encode_jpeg

    tensor = _downscale_preview_rgb_u8(rgb_chw_u8, max_width=max_width, dst_buf=dst_buf)
    out = encode_jpeg(tensor, quality=quality)
    return out.cpu().numpy().tobytes()


def encode_jpeg_pair_cuda(
    orig_rgb_u8: torch.Tensor,
    amp_rgb_u8: torch.Tensor,
    quality: int = 85,
    max_width: int = 1920,
    dst_orig_buf: torch.Tensor | None = None,
    dst_amp_buf: torch.Tensor | None = None,
) -> tuple[bytes, bytes]:
    """Batch-encode original and amplified (3, H, W) uint8 CUDA tensors via nvJPEG in one call."""
    from torchvision.io import encode_jpeg

    t1 = _downscale_preview_rgb_u8(orig_rgb_u8, max_width=max_width, dst_buf=dst_orig_buf)
    t2 = _downscale_preview_rgb_u8(amp_rgb_u8, max_width=max_width, dst_buf=dst_amp_buf)
    encoded = encode_jpeg([t1, t2], quality=quality)
    return encoded[0].cpu().numpy().tobytes(), encoded[1].cpu().numpy().tobytes()


if TRITON_AVAILABLE:

    @triton.jit
    def _hwc_bgr_u8_to_nchw_f32_and_rgb_kernel(
        src_ptr,
        bgr_f32_ptr,
        rgb_u8_ptr,
        n_pixels,
        WRITE_RGB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pixels
        base = offs * 3
        b = tl.load(src_ptr + base, mask=mask, other=0)
        g = tl.load(src_ptr + base + 1, mask=mask, other=0)
        r = tl.load(src_ptr + base + 2, mask=mask, other=0)

        inv255 = 1.0 / 255.0
        tl.store(bgr_f32_ptr + offs, b.to(tl.float32) * inv255, mask=mask)
        tl.store(bgr_f32_ptr + n_pixels + offs, g.to(tl.float32) * inv255, mask=mask)
        tl.store(bgr_f32_ptr + 2 * n_pixels + offs, r.to(tl.float32) * inv255, mask=mask)

        if WRITE_RGB:
            tl.store(rgb_u8_ptr + offs, r, mask=mask)
            tl.store(rgb_u8_ptr + n_pixels + offs, g, mask=mask)
            tl.store(rgb_u8_ptr + 2 * n_pixels + offs, b, mask=mask)

    @triton.jit
    def _nv12_to_bgr_f32_and_rgb_kernel(
        nv12_ptr,
        bgr_f32_ptr,
        rgb_u8_ptr,
        bgr_u8_ptr,
        H,
        W,
        WRITE_RGB: tl.constexpr,
        WRITE_BGR_U8: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_pixels = H * W
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pixels
        y_coord = offs // W
        x_coord = offs - y_coord * W

        y_raw = tl.load(nv12_ptr + offs, mask=mask, other=16).to(tl.float32)
        uv_row = y_coord >> 1
        uv_col = (x_coord >> 1) << 1
        uv_base = n_pixels + uv_row * W + uv_col
        u_raw = tl.load(nv12_ptr + uv_base, mask=mask, other=128).to(tl.float32)
        v_raw = tl.load(nv12_ptr + uv_base + 1, mask=mask, other=128).to(tl.float32)

        # Studio/limited-range BT.709 (matches Android camera H.264 color_range=tv, color_space=bt709)
        yf = (y_raw - 16.0) * (1.0 / 219.0)
        uf = (u_raw - 128.0) * (1.0 / 224.0)
        vf = (v_raw - 128.0) * (1.0 / 224.0)

        r = tl.maximum(0.0, tl.minimum(1.0, yf + 1.5748 * vf))
        g = tl.maximum(0.0, tl.minimum(1.0, yf - 0.187324 * uf - 0.468124 * vf))
        b = tl.maximum(0.0, tl.minimum(1.0, yf + 1.8556 * uf))

        tl.store(bgr_f32_ptr + offs, b, mask=mask)
        tl.store(bgr_f32_ptr + n_pixels + offs, g, mask=mask)
        tl.store(bgr_f32_ptr + 2 * n_pixels + offs, r, mask=mask)

        if WRITE_RGB or WRITE_BGR_U8:
            ru = _tl_libdevice.rint(r * 255.0).to(tl.uint8)
            gu = _tl_libdevice.rint(g * 255.0).to(tl.uint8)
            bu = _tl_libdevice.rint(b * 255.0).to(tl.uint8)
            if WRITE_RGB:
                tl.store(rgb_u8_ptr + offs, ru, mask=mask)
                tl.store(rgb_u8_ptr + n_pixels + offs, gu, mask=mask)
                tl.store(rgb_u8_ptr + 2 * n_pixels + offs, bu, mask=mask)
            if WRITE_BGR_U8:
                base = offs * 3
                tl.store(bgr_u8_ptr + base, bu, mask=mask)
                tl.store(bgr_u8_ptr + base + 1, gu, mask=mask)
                tl.store(bgr_u8_ptr + base + 2, ru, mask=mask)

    @triton.jit
    def _pyr_down_5x5_kernel(
        src_ptr,
        dst_ptr,
        H,
        W,
        Ho,
        Wo,
        C: tl.constexpr,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        c = tl.program_id(2)

        mask_x = px < Wo
        mask_y = py < Ho
        mask = mask_y[:, None] & mask_x[None, :]

        # Reflect-padded 5-tap coordinates in input tensor
        cx = px * 2
        cy = py * 2

        # Compute 5 reflected Y coordinates
        ym2 = cy - 2
        ym2 = tl.where(ym2 < 0, -ym2, ym2)
        ym2 = tl.maximum(0, tl.minimum(ym2, H - 1))

        ym1 = cy - 1
        ym1 = tl.where(ym1 < 0, -ym1, ym1)
        ym1 = tl.maximum(0, tl.minimum(ym1, H - 1))

        y0 = tl.maximum(0, tl.minimum(cy, H - 1))

        yp1 = cy + 1
        yp1 = tl.where(yp1 >= H, 2 * (H - 1) - yp1, yp1)
        yp1 = tl.maximum(0, tl.minimum(yp1, H - 1))

        yp2 = cy + 2
        yp2 = tl.where(yp2 >= H, 2 * (H - 1) - yp2, yp2)
        yp2 = tl.maximum(0, tl.minimum(yp2, H - 1))

        # Compute 5 reflected X coordinates
        xm2 = cx - 2
        xm2 = tl.where(xm2 < 0, -xm2, xm2)
        xm2 = tl.maximum(0, tl.minimum(xm2, W - 1))

        xm1 = cx - 1
        xm1 = tl.where(xm1 < 0, -xm1, xm1)
        xm1 = tl.maximum(0, tl.minimum(xm1, W - 1))

        x0 = tl.maximum(0, tl.minimum(cx, W - 1))

        xp1 = cx + 1
        xp1 = tl.where(xp1 >= W, 2 * (W - 1) - xp1, xp1)
        xp1 = tl.maximum(0, tl.minimum(xp1, W - 1))

        xp2 = cx + 2
        xp2 = tl.where(xp2 >= W, 2 * (W - 1) - xp2, xp2)
        xp2 = tl.maximum(0, tl.minimum(xp2, W - 1))

        c_src = c * H * W
        c_dst = c * Ho * Wo

        # Separable row accumulation in registers with [1, 4, 6, 4, 1] / 256
        # Row -2 (weight 1)
        r = ym2[:, None] * W + c_src
        acc = (
            tl.load(src_ptr + r + xm2[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xm1[None, :], mask=mask, other=0.0)
            + 6.0 * tl.load(src_ptr + r + x0[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xp1[None, :], mask=mask, other=0.0)
            + tl.load(src_ptr + r + xp2[None, :], mask=mask, other=0.0)
        )

        # Row -1 (weight 4)
        r = ym1[:, None] * W + c_src
        row = (
            tl.load(src_ptr + r + xm2[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xm1[None, :], mask=mask, other=0.0)
            + 6.0 * tl.load(src_ptr + r + x0[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xp1[None, :], mask=mask, other=0.0)
            + tl.load(src_ptr + r + xp2[None, :], mask=mask, other=0.0)
        )
        acc = acc + 4.0 * row

        # Row 0 (weight 6)
        r = y0[:, None] * W + c_src
        row = (
            tl.load(src_ptr + r + xm2[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xm1[None, :], mask=mask, other=0.0)
            + 6.0 * tl.load(src_ptr + r + x0[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xp1[None, :], mask=mask, other=0.0)
            + tl.load(src_ptr + r + xp2[None, :], mask=mask, other=0.0)
        )
        acc = acc + 6.0 * row

        # Row +1 (weight 4)
        r = yp1[:, None] * W + c_src
        row = (
            tl.load(src_ptr + r + xm2[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xm1[None, :], mask=mask, other=0.0)
            + 6.0 * tl.load(src_ptr + r + x0[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xp1[None, :], mask=mask, other=0.0)
            + tl.load(src_ptr + r + xp2[None, :], mask=mask, other=0.0)
        )
        acc = acc + 4.0 * row

        # Row +2 (weight 1)
        r = yp2[:, None] * W + c_src
        row = (
            tl.load(src_ptr + r + xm2[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xm1[None, :], mask=mask, other=0.0)
            + 6.0 * tl.load(src_ptr + r + x0[None, :], mask=mask, other=0.0)
            + 4.0 * tl.load(src_ptr + r + xp1[None, :], mask=mask, other=0.0)
            + tl.load(src_ptr + r + xp2[None, :], mask=mask, other=0.0)
        )
        acc = (acc + row) * (1.0 / 256.0)

        out_offs = c_dst + py[:, None] * Wo + px[None, :]
        tl.store(dst_ptr + out_offs, acc, mask=mask)

    @triton.jit
    def _pyr_up_polyphase_kernel(
        src_ptr,
        aux_ptr,
        dst_ptr,
        Hs,
        Ws,
        Ho,
        Wo,
        gain,
        FUSE_MODE: tl.constexpr,  # 0=up, 1=aux - up, 2=up + aux, 3=aux + gain * up
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        """Polyphase 5x5 Gaussian upsampling matching zero-insert + reflect pad + 4*k2d.

        Even coord 2*i uses input taps (i-1, i, i+1) with weights (1/8, 6/8, 1/8).
        Odd  coord 2*i+1 uses input taps (i, i+1) with weights (4/8, 4/8).
        """
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        c = tl.program_id(2)

        mask = (py[:, None] < Ho) & (px[None, :] < Wo)

        ix = px >> 1
        iy = py >> 1
        odd_x = (px & 1) != 0
        odd_y = (py & 1) != 0

        # Branchless 3-tap indices & weights along X
        xm1 = tl.where(ix == 0, tl.minimum(1, Ws - 1), ix - 1)
        xm1 = tl.where(odd_x, tl.minimum(ix, Ws - 1), tl.minimum(xm1, Ws - 1))
        x0 = tl.minimum(ix, Ws - 1)
        xp1 = tl.minimum(ix + 1, Ws - 1)
        wx0 = tl.where(odd_x, 0.0, 0.125)
        wx1 = tl.where(odd_x, 0.5, 0.75)
        wx2 = tl.where(odd_x, 0.5, 0.125)

        # Branchless 3-tap indices & weights along Y
        ym1 = tl.where(iy == 0, tl.minimum(1, Hs - 1), iy - 1)
        ym1 = tl.where(odd_y, tl.minimum(iy, Hs - 1), tl.minimum(ym1, Hs - 1))
        y0 = tl.minimum(iy, Hs - 1)
        yp1 = tl.minimum(iy + 1, Hs - 1)
        wy0 = tl.where(odd_y, 0.0, 0.125)
        wy1 = tl.where(odd_y, 0.5, 0.75)
        wy2 = tl.where(odd_y, 0.5, 0.125)

        c_src = c * Hs * Ws
        c_dst = c * Ho * Wo

        r0 = c_src + ym1[:, None] * Ws
        v0 = (
            wx0[None, :] * tl.load(src_ptr + r0 + xm1[None, :], mask=mask, other=0.0)
            + wx1[None, :] * tl.load(src_ptr + r0 + x0[None, :], mask=mask, other=0.0)
            + wx2[None, :] * tl.load(src_ptr + r0 + xp1[None, :], mask=mask, other=0.0)
        )

        r1 = c_src + y0[:, None] * Ws
        v1 = (
            wx0[None, :] * tl.load(src_ptr + r1 + xm1[None, :], mask=mask, other=0.0)
            + wx1[None, :] * tl.load(src_ptr + r1 + x0[None, :], mask=mask, other=0.0)
            + wx2[None, :] * tl.load(src_ptr + r1 + xp1[None, :], mask=mask, other=0.0)
        )

        r2 = c_src + yp1[:, None] * Ws
        v2 = (
            wx0[None, :] * tl.load(src_ptr + r2 + xm1[None, :], mask=mask, other=0.0)
            + wx1[None, :] * tl.load(src_ptr + r2 + x0[None, :], mask=mask, other=0.0)
            + wx2[None, :] * tl.load(src_ptr + r2 + xp1[None, :], mask=mask, other=0.0)
        )

        up_val = wy0[:, None] * v0 + wy1[:, None] * v1 + wy2[:, None] * v2
        out_offs = c_dst + py[:, None] * Wo + px[None, :]

        if FUSE_MODE == 1:
            aux = tl.load(aux_ptr + out_offs, mask=mask, other=0.0)
            res = aux - up_val
        elif FUSE_MODE == 2:
            aux = tl.load(aux_ptr + out_offs, mask=mask, other=0.0)
            res = up_val + aux
        elif FUSE_MODE == 3:
            aux = tl.load(aux_ptr + out_offs, mask=mask, other=0.0)
            res = aux + gain * up_val
        else:
            res = up_val

        tl.store(dst_ptr + out_offs, res, mask=mask)

    @triton.jit
    def _sos_bandpass_kernel(
        x_ptr,
        z1_ptr,
        z2_ptr,
        out_ptr,
        n_elements,
        gain,
        # Up to 4 SOS sections (Butterworth bandpass order 1..4 has 1..4 sections)
        b0_0, b1_0, b2_0, a1_0, a2_0,
        b0_1, b1_1, b2_1, a1_1, a2_1,
        b0_2, b1_2, b2_2, a1_2, a2_2,
        b0_3, b1_3, b2_3, a1_3, a2_3,
        N_SECTIONS: tl.constexpr,
        ADD_TO_INPUT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        x_in = tl.load(x_ptr + offs, mask=mask, other=0.0)
        val = x_in

        # Section 0
        z1 = tl.load(z1_ptr + offs, mask=mask, other=0.0)
        z2 = tl.load(z2_ptr + offs, mask=mask, other=0.0)
        y = val * b0_0 + z1
        nz1 = val * b1_0 - y * a1_0 + z2
        nz2 = val * b2_0 - y * a2_0
        tl.store(z1_ptr + offs, nz1, mask=mask)
        tl.store(z2_ptr + offs, nz2, mask=mask)
        val = y

        if N_SECTIONS >= 2:
            s_off = n_elements + offs
            z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
            z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_1 + z1
            nz1 = val * b1_1 - y * a1_1 + z2
            nz2 = val * b2_1 - y * a2_1
            tl.store(z1_ptr + s_off, nz1, mask=mask)
            tl.store(z2_ptr + s_off, nz2, mask=mask)
            val = y

        if N_SECTIONS >= 3:
            s_off = 2 * n_elements + offs
            z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
            z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_2 + z1
            nz1 = val * b1_2 - y * a1_2 + z2
            nz2 = val * b2_2 - y * a2_2
            tl.store(z1_ptr + s_off, nz1, mask=mask)
            tl.store(z2_ptr + s_off, nz2, mask=mask)
            val = y

        if N_SECTIONS >= 4:
            s_off = 3 * n_elements + offs
            z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
            z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_3 + z1
            nz1 = val * b1_3 - y * a1_3 + z2
            nz2 = val * b2_3 - y * a2_3
            tl.store(z1_ptr + s_off, nz1, mask=mask)
            tl.store(z2_ptr + s_off, nz2, mask=mask)
            val = y

        if ADD_TO_INPUT:
            val = x_in + gain * val

        tl.store(out_ptr + offs, val, mask=mask)

    @triton.jit
    def _nchw_f32_to_u8_clip_kernel(
        src_ptr,
        bgr_u8_ptr,
        rgb_u8_ptr,
        clip_count_ptr,
        n_pixels,
        WRITE_BGR: tl.constexpr,
        WRITE_RGB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pixels

        b = tl.load(src_ptr + offs, mask=mask, other=0.0)
        g = tl.load(src_ptr + n_pixels + offs, mask=mask, other=0.0)
        r = tl.load(src_ptr + 2 * n_pixels + offs, mask=mask, other=0.0)

        clipped = (
            ((b < 0.0) | (b > 1.0)).to(tl.int32)
            + ((g < 0.0) | (g > 1.0)).to(tl.int32)
            + ((r < 0.0) | (r > 1.0)).to(tl.int32)
        )
        clipped = tl.where(mask, clipped, 0)
        block_clip = tl.sum(clipped, axis=0)
        if block_clip > 0:
            tl.atomic_add(clip_count_ptr, block_clip)

        bu = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, b)) * 255.0).to(tl.uint8)
        gu = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, g)) * 255.0).to(tl.uint8)
        ru = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, r)) * 255.0).to(tl.uint8)

        if WRITE_BGR:
            base = offs * 3
            tl.store(bgr_u8_ptr + base, bu, mask=mask)
            tl.store(bgr_u8_ptr + base + 1, gu, mask=mask)
            tl.store(bgr_u8_ptr + base + 2, ru, mask=mask)

        if WRITE_RGB:
            tl.store(rgb_u8_ptr + offs, ru, mask=mask)
            tl.store(rgb_u8_ptr + n_pixels + offs, gu, mask=mask)
            tl.store(rgb_u8_ptr + 2 * n_pixels + offs, bu, mask=mask)

    @triton.jit
    def _add_lum_delta_to_u8_clip_kernel(
        img_ptr,
        lum_new_ptr,
        lum_old_ptr,
        bgr_u8_ptr,
        rgb_u8_ptr,
        clip_count_ptr,
        n_pixels,
        WRITE_BGR: tl.constexpr,
        WRITE_RGB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pixels

        delta = tl.load(lum_new_ptr + offs, mask=mask, other=0.0) - tl.load(lum_old_ptr + offs, mask=mask, other=0.0)
        b = tl.load(img_ptr + offs, mask=mask, other=0.0) + delta
        g = tl.load(img_ptr + n_pixels + offs, mask=mask, other=0.0) + delta
        r = tl.load(img_ptr + 2 * n_pixels + offs, mask=mask, other=0.0) + delta

        clipped = (
            ((b < 0.0) | (b > 1.0)).to(tl.int32)
            + ((g < 0.0) | (g > 1.0)).to(tl.int32)
            + ((r < 0.0) | (r > 1.0)).to(tl.int32)
        )
        clipped = tl.where(mask, clipped, 0)
        block_clip = tl.sum(clipped, axis=0)
        if block_clip > 0:
            tl.atomic_add(clip_count_ptr, block_clip)

        bu = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, b)) * 255.0).to(tl.uint8)
        gu = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, g)) * 255.0).to(tl.uint8)
        ru = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(1.0, r)) * 255.0).to(tl.uint8)

        if WRITE_BGR:
            base = offs * 3
            tl.store(bgr_u8_ptr + base, bu, mask=mask)
            tl.store(bgr_u8_ptr + base + 1, gu, mask=mask)
            tl.store(bgr_u8_ptr + base + 2, ru, mask=mask)

        if WRITE_RGB:
            tl.store(rgb_u8_ptr + offs, ru, mask=mask)
            tl.store(rgb_u8_ptr + n_pixels + offs, gu, mask=mask)
            tl.store(rgb_u8_ptr + 2 * n_pixels + offs, bu, mask=mask)

    @triton.jit
    def _bgr_to_lum_kernel(
        img_ptr,
        lum_ptr,
        n_pixels,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pixels
        b = tl.load(img_ptr + offs, mask=mask, other=0.0)
        g = tl.load(img_ptr + n_pixels + offs, mask=mask, other=0.0)
        r = tl.load(img_ptr + 2 * n_pixels + offs, mask=mask, other=0.0)
        lum = b * 0.114 + g * 0.587 + r * 0.299
        tl.store(lum_ptr + offs, lum, mask=mask)

    @triton.jit
    def _riesz_phase_bandpass_kernel(
        band_ptr,
        ref_b_ptr,
        ref_rx_ptr,
        ref_ry_ptr,
        phase_ptr,
        z1_ptr,
        z2_ptr,
        filt_amp_ptr,
        amp_ptr,
        norm_ptr,
        H,
        W,
        b0_0, b1_0, b2_0, a1_0, a2_0, zi0_0, zi1_0,
        b0_1, b1_1, b2_1, a1_1, a2_1, zi0_1, zi1_1,
        b0_2, b1_2, b2_2, a1_2, a2_2, zi0_2, zi1_2,
        b0_3, b1_3, b2_3, a1_3, a2_3, zi0_3, zi1_3,
        IS_FIRST: tl.constexpr,
        N_SECTIONS: tl.constexpr,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        mask = (py[:, None] < H) & (px[None, :] < W)
        n_pixels = H * W

        xm1 = tl.maximum(0, px - 1)
        xp1 = tl.minimum(W - 1, px + 1)
        ym1 = tl.maximum(0, py - 1)
        yp1 = tl.minimum(H - 1, py + 1)

        offs = py[:, None] * W + px[None, :]
        b = tl.load(band_ptr + offs, mask=mask, other=0.0)
        b_l = tl.load(band_ptr + py[:, None] * W + xm1[None, :], mask=mask, other=0.0)
        b_r = tl.load(band_ptr + py[:, None] * W + xp1[None, :], mask=mask, other=0.0)
        b_u = tl.load(band_ptr + ym1[:, None] * W + px[None, :], mask=mask, other=0.0)
        b_d = tl.load(band_ptr + yp1[:, None] * W + px[None, :], mask=mask, other=0.0)

        rx = 0.5 * (b_r - b_l)
        ry = 0.5 * (b_d - b_u)

        norm = tl.sqrt(rx * rx + ry * ry + 1e-12)
        amp = tl.sqrt(b * b + rx * rx + ry * ry + 1e-12)

        if IS_FIRST:
            ph = tl.zeros([BLOCK_Y, BLOCK_X], dtype=tl.float32)
        else:
            ob = tl.load(ref_b_ptr + offs, mask=mask, other=0.0)
            orx = tl.load(ref_rx_ptr + offs, mask=mask, other=0.0)
            ory = tl.load(ref_ry_ptr + offs, mask=mask, other=0.0)
            dot = b * ob + rx * orx + ry * ory
            cx = rx * ob - b * orx
            cy = ry * ob - b * ory
            signed_cross = (cx * rx + cy * ry) / norm
            old_ph = tl.load(phase_ptr + offs, mask=mask, other=0.0)
            ph = old_ph + _tl_libdevice.atan2(signed_cross, dot + 1e-12)

        tl.store(ref_b_ptr + offs, b, mask=mask)
        tl.store(ref_rx_ptr + offs, rx, mask=mask)
        tl.store(ref_ry_ptr + offs, ry, mask=mask)
        tl.store(phase_ptr + offs, ph, mask=mask)

        # Fused SOS bandpass on ph
        val = ph
        if IS_FIRST:
            z1 = val * zi0_0
            z2 = val * zi1_0
        else:
            z1 = tl.load(z1_ptr + offs, mask=mask, other=0.0)
            z2 = tl.load(z2_ptr + offs, mask=mask, other=0.0)
        y = val * b0_0 + z1
        tl.store(z1_ptr + offs, val * b1_0 - y * a1_0 + z2, mask=mask)
        tl.store(z2_ptr + offs, val * b2_0 - y * a2_0, mask=mask)
        val = y

        if N_SECTIONS >= 2:
            s_off = n_pixels + offs
            if IS_FIRST:
                z1 = val * zi0_1
                z2 = val * zi1_1
            else:
                z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
                z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_1 + z1
            tl.store(z1_ptr + s_off, val * b1_1 - y * a1_1 + z2, mask=mask)
            tl.store(z2_ptr + s_off, val * b2_1 - y * a2_1, mask=mask)
            val = y

        if N_SECTIONS >= 3:
            s_off = 2 * n_pixels + offs
            if IS_FIRST:
                z1 = val * zi0_2
                z2 = val * zi1_2
            else:
                z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
                z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_2 + z1
            tl.store(z1_ptr + s_off, val * b1_2 - y * a1_2 + z2, mask=mask)
            tl.store(z2_ptr + s_off, val * b2_2 - y * a2_2, mask=mask)
            val = y

        if N_SECTIONS >= 4:
            s_off = 3 * n_pixels + offs
            if IS_FIRST:
                z1 = val * zi0_3
                z2 = val * zi1_3
            else:
                z1 = tl.load(z1_ptr + s_off, mask=mask, other=0.0)
                z2 = tl.load(z2_ptr + s_off, mask=mask, other=0.0)
            y = val * b0_3 + z1
            tl.store(z1_ptr + s_off, val * b1_3 - y * a1_3 + z2, mask=mask)
            tl.store(z2_ptr + s_off, val * b2_3 - y * a2_3, mask=mask)
            val = y

        tl.store(filt_amp_ptr + offs, val * amp, mask=mask)
        tl.store(amp_ptr + offs, amp, mask=mask)
        tl.store(norm_ptr + offs, norm, mask=mask)

    @triton.jit
    def _resize_rgb_chw_u8_kernel(
        src_ptr,
        dst_ptr,
        Hs,
        Ws,
        Ho,
        Wo,
        scale_y,
        scale_x,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        """Fused bilinear uint8 (3, Hs, Ws) -> (3, Ho, Wo) downscale for preview nvJPEG."""
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        c = tl.program_id(2)
        mask = (py[:, None] < Ho) & (px[None, :] < Wo)

        sy = (py.to(tl.float32) + 0.5) * scale_y - 0.5
        sx = (px.to(tl.float32) + 0.5) * scale_x - 0.5
        sy = tl.maximum(0.0, tl.minimum(sy, (Hs - 1).to(tl.float32)))
        sx = tl.maximum(0.0, tl.minimum(sx, (Ws - 1).to(tl.float32)))

        y0 = tl.floor(sy).to(tl.int32)
        x0 = tl.floor(sx).to(tl.int32)
        y1 = tl.minimum(y0 + 1, Hs - 1)
        x1 = tl.minimum(x0 + 1, Ws - 1)
        wy = sy - y0.to(tl.float32)
        wx = sx - x0.to(tl.float32)

        c_src = c * Hs * Ws
        c_dst = c * Ho * Wo
        r0 = c_src + y0[:, None] * Ws
        r1 = c_src + y1[:, None] * Ws

        v00 = tl.load(src_ptr + r0 + x0[None, :], mask=mask, other=0).to(tl.float32)
        v01 = tl.load(src_ptr + r0 + x1[None, :], mask=mask, other=0).to(tl.float32)
        v10 = tl.load(src_ptr + r1 + x0[None, :], mask=mask, other=0).to(tl.float32)
        v11 = tl.load(src_ptr + r1 + x1[None, :], mask=mask, other=0).to(tl.float32)

        top = v00 * (1.0 - wx[None, :]) + v01 * wx[None, :]
        bot = v10 * (1.0 - wx[None, :]) + v11 * wx[None, :]
        val = top * (1.0 - wy[:, None]) + bot * wy[:, None]
        out_u8 = _tl_libdevice.rint(tl.maximum(0.0, tl.minimum(255.0, val))).to(tl.uint8)
        tl.store(dst_ptr + c_dst + py[:, None] * Wo + px[None, :], out_u8, mask=mask)

    @triton.jit
    def _riesz_smooth_horiz_kernel(
        filt_amp_ptr,
        amp_ptr,
        hsum_fa_ptr,
        hsum_a_ptr,
        H,
        W,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        """Horizontal 5-tap zero-padded box sum for separable 5x5 Riesz smoothing."""
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        ym = py < H
        mask = ym[:, None] & (px[None, :] < W)
        row_off = tl.minimum(py, H - 1)[:, None] * W

        s_fa = tl.zeros([BLOCK_Y, BLOCK_X], dtype=tl.float32)
        s_a = tl.zeros([BLOCK_Y, BLOCK_X], dtype=tl.float32)
        for dx in tl.static_range(-2, 3):
            xx = px + dx
            m = ym[:, None] & (xx[None, :] >= 0) & (xx[None, :] < W)
            idx = row_off + tl.maximum(0, tl.minimum(W - 1, xx))[None, :]
            s_fa += tl.load(filt_amp_ptr + idx, mask=m, other=0.0)
            s_a += tl.load(amp_ptr + idx, mask=m, other=0.0)

        offs = row_off + px[None, :]
        tl.store(hsum_fa_ptr + offs, s_fa, mask=mask)
        tl.store(hsum_a_ptr + offs, s_a, mask=mask)

    @triton.jit
    def _riesz_smooth_vert_reconstruct_kernel(
        band_ptr,
        hsum_fa_ptr,
        hsum_a_ptr,
        norm_ptr,
        out_ptr,
        H,
        W,
        gain,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        """Vertical 5-tap zero-padded box sum + Riesz phase shift reconstruction."""
        px = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        py = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
        xm = px < W
        mask = (py[:, None] < H) & xm[None, :]
        x_clamped = tl.minimum(px, W - 1)[None, :]

        sum_fa = tl.zeros([BLOCK_Y, BLOCK_X], dtype=tl.float32)
        sum_a = tl.zeros([BLOCK_Y, BLOCK_X], dtype=tl.float32)
        for dy in tl.static_range(-2, 3):
            yy = py + dy
            m = (yy[:, None] >= 0) & (yy[:, None] < H) & xm[None, :]
            idx = tl.maximum(0, tl.minimum(H - 1, yy))[:, None] * W + x_clamped
            sum_fa += tl.load(hsum_fa_ptr + idx, mask=m, other=0.0)
            sum_a += tl.load(hsum_a_ptr + idx, mask=m, other=0.0)

        offs = py[:, None] * W + px[None, :]
        # avg_pool2d(count_include_pad=True) divides both by 25.0 -> 1e-6 * 25.0 = 2.5e-5
        angle = gain * (sum_fa / (sum_a + 2.5e-5))
        b = tl.load(band_ptr + offs, mask=mask, other=0.0)
        n = tl.load(norm_ptr + offs, mask=mask, other=0.0)
        modified = b * tl.cos(angle) - n * tl.sin(angle)
        tl.store(out_ptr + offs, modified, mask=mask)

    @triton.jit
    def _pulse_soft_limit_kernel(
        img_ptr,
        sig_ptr,
        mask_ptr,
        glare_ptr,
        bgr_u8_ptr,
        rgb_u8_ptr,
        clip_count_ptr,
        n_pixels,
        eff_gain,
        WRITE_BGR: tl.constexpr,
        WRITE_RGB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        valid = offs < n_pixels

        w_spatial = eff_gain * tl.load(mask_ptr + offs, mask=valid, other=0.0) * tl.load(glare_ptr + offs, mask=valid, other=0.0)

        ib = tl.load(img_ptr + offs, mask=valid, other=0.0)
        ig = tl.load(img_ptr + n_pixels + offs, mask=valid, other=0.0)
        ir = tl.load(img_ptr + 2 * n_pixels + offs, mask=valid, other=0.0)

        db = tl.load(sig_ptr + offs, mask=valid, other=0.0) * w_spatial
        dg = tl.load(sig_ptr + n_pixels + offs, mask=valid, other=0.0) * w_spatial
        dr = tl.load(sig_ptr + 2 * n_pixels + offs, mask=valid, other=0.0) * w_spatial

        rb_raw = ib + db
        rg_raw = ig + dg
        rr_raw = ir + dr
        clipped = (
            ((rb_raw < 0.0) | (rb_raw > 1.0)).to(tl.int32)
            + ((rg_raw < 0.0) | (rg_raw > 1.0)).to(tl.int32)
            + ((rr_raw < 0.0) | (rr_raw > 1.0)).to(tl.int32)
        )
        clipped = tl.where(valid, clipped, 0)
        block_clip = tl.sum(clipped, axis=0)
        if block_clip > 0:
            tl.atomic_add(clip_count_ptr, block_clip)

        rat_b = tl.where(db >= 0.0, db / tl.maximum(1.0 - ib, 1e-4), -db / tl.maximum(ib, 1e-4))
        rat_g = tl.where(dg >= 0.0, dg / tl.maximum(1.0 - ig, 1e-4), -dg / tl.maximum(ig, 1e-4))
        rat_r = tl.where(dr >= 0.0, dr / tl.maximum(1.0 - ir, 1e-4), -dr / tl.maximum(ir, 1e-4))
        max_ratio = tl.maximum(rat_b, tl.maximum(rat_g, rat_r))

        excess = tl.maximum(max_ratio - 0.65, 0.0)
        compressed = 0.65 + 0.31 * _tl_libdevice.tanh(excess * (1.0 / 0.31))
        scale = tl.where(max_ratio > 0.65, compressed / tl.maximum(max_ratio, 1e-6), 1.0)

        out_b = tl.maximum(0.0, tl.minimum(1.0, ib + db * scale))
        out_g = tl.maximum(0.0, tl.minimum(1.0, ig + dg * scale))
        out_r = tl.maximum(0.0, tl.minimum(1.0, ir + dr * scale))

        bu = _tl_libdevice.rint(out_b * 255.0).to(tl.uint8)
        gu = _tl_libdevice.rint(out_g * 255.0).to(tl.uint8)
        ru = _tl_libdevice.rint(out_r * 255.0).to(tl.uint8)

        if WRITE_BGR:
            base = offs * 3
            tl.store(bgr_u8_ptr + base, bu, mask=valid)
            tl.store(bgr_u8_ptr + base + 1, gu, mask=valid)
            tl.store(bgr_u8_ptr + base + 2, ru, mask=valid)

        if WRITE_RGB:
            tl.store(rgb_u8_ptr + offs, ru, mask=valid)
            tl.store(rgb_u8_ptr + n_pixels + offs, gu, mask=valid)
            tl.store(rgb_u8_ptr + 2 * n_pixels + offs, bu, mask=valid)


# ---------------------------------------------------------------------------
# Python Wrapper Helpers
# ---------------------------------------------------------------------------

def hwc_bgr_u8_to_nchw_f32(
    src_u8: torch.Tensor,
    bgr_f32: torch.Tensor,
    rgb_u8: torch.Tensor | None = None,
) -> None:
    """Convert contiguous (H, W, 3) uint8 BGR CUDA tensor -> (1, 3, H, W) float32 BGR (+ optional (3, H, W) uint8 RGB)."""
    n_pixels = src_u8.shape[0] * src_u8.shape[1]
    if TRITON_AVAILABLE:
        grid = (triton.cdiv(n_pixels, 1024),)
        _hwc_bgr_u8_to_nchw_f32_and_rgb_kernel[grid](
            src_u8,
            bgr_f32,
            rgb_u8 if rgb_u8 is not None else src_u8,
            n_pixels,
            WRITE_RGB=rgb_u8 is not None,
            BLOCK=1024,
        )
        return
    bgr_f32.copy_(src_u8.permute(2, 0, 1)[None].float().mul_(1.0 / 255.0))
    if rgb_u8 is not None:
        rgb_u8.copy_(src_u8.flip(-1).permute(2, 0, 1))


def nv12_to_bgr_f32(
    nv12_u8: torch.Tensor,
    height: int,
    width: int,
    bgr_f32: torch.Tensor,
    rgb_u8: torch.Tensor | None = None,
    bgr_u8: torch.Tensor | None = None,
) -> None:
    """Convert contiguous NV12 uint8 CUDA tensor -> (1, 3, H, W) float32 BGR + optional RGB/BGR uint8."""
    n_pixels = height * width
    if TRITON_AVAILABLE:
        grid = (triton.cdiv(n_pixels, 1024),)
        _nv12_to_bgr_f32_and_rgb_kernel[grid](
            nv12_u8,
            bgr_f32,
            rgb_u8 if rgb_u8 is not None else nv12_u8,
            bgr_u8 if bgr_u8 is not None else nv12_u8,
            height,
            width,
            WRITE_RGB=rgb_u8 is not None,
            WRITE_BGR_U8=bgr_u8 is not None,
            BLOCK=1024,
        )
        return
    # Pure PyTorch fallback
    y = (nv12_u8[:n_pixels].reshape(height, width).float() - 16.0) / 219.0
    uv = nv12_u8[n_pixels:].reshape(height // 2, width // 2, 2).float()
    u = (uv[:, :, 0] - 128.0) / 224.0
    v = (uv[:, :, 1] - 128.0) / 224.0
    u = u.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    v = v.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    r = (y + 1.5748 * v).clamp_(0.0, 1.0)
    g = (y - 0.187324 * u - 0.468124 * v).clamp_(0.0, 1.0)
    b = (y + 1.8556 * u).clamp_(0.0, 1.0)
    bgr_f32[0, 0] = b
    bgr_f32[0, 1] = g
    bgr_f32[0, 2] = r
    if rgb_u8 is not None:
        rgb_u8[0] = (r * 255.0).round().byte()
        rgb_u8[1] = (g * 255.0).round().byte()
        rgb_u8[2] = (b * 255.0).round().byte()
    if bgr_u8 is not None:
        bgr_u8[:, :, 0] = (b * 255.0).round().byte()
        bgr_u8[:, :, 1] = (g * 255.0).round().byte()
        bgr_u8[:, :, 2] = (r * 255.0).round().byte()


def pyr_down_5x5(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Fused 5x5 reflect-padded Gaussian downsample on contiguous (1, C, H, W) float32 tensor."""
    _, C, H, W = src.shape
    _, _, Ho, Wo = dst.shape
    grid = (triton.cdiv(Wo, 32), triton.cdiv(Ho, 16), C)
    _pyr_down_5x5_kernel[grid](src, dst, H, W, Ho, Wo, C=C, BLOCK_X=32, BLOCK_Y=16)
    return dst


def pyr_up_polyphase(
    src: torch.Tensor,
    dst: torch.Tensor,
    aux: torch.Tensor | None = None,
    fuse_mode: int = 0,
    gain: float = 0.0,
) -> torch.Tensor:
    """Fused polyphase 5x5 Gaussian upsampling with optional subtract/add/gain-add."""
    _, C, Hs, Ws = src.shape
    _, _, Ho, Wo = dst.shape
    grid = (triton.cdiv(Wo, 32), triton.cdiv(Ho, 16), C)
    _pyr_up_polyphase_kernel[grid](
        src,
        aux if aux is not None else src,
        dst,
        Hs,
        Ws,
        Ho,
        Wo,
        float(gain),
        FUSE_MODE=fuse_mode,
        BLOCK_X=32,
        BLOCK_Y=16,
    )
    return dst


def sos_bandpass_fused(
    x: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    out: torch.Tensor,
    coeffs: list[tuple[float, float, float, float, float]],
    add_to_input: bool = False,
    gain: float = 0.0,
) -> torch.Tensor:
    """Fused 1..4 section SOS IIR bandpass filter in registers."""
    n_sections = len(coeffs)
    padded = list(coeffs) + [(0.0, 0.0, 0.0, 0.0, 0.0)] * (4 - n_sections)
    flat = [v for sec in padded[:4] for v in sec]
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, 1024),)
    _sos_bandpass_kernel[grid](
        x,
        z1,
        z2,
        out,
        n_elements,
        float(gain),
        *flat,
        N_SECTIONS=n_sections,
        ADD_TO_INPUT=add_to_input,
        BLOCK=1024,
    )
    return out


def nchw_f32_to_u8_clip(
    src: torch.Tensor,
    clip_counter: torch.Tensor,
    bgr_u8: torch.Tensor | None = None,
    rgb_u8: torch.Tensor | None = None,
) -> None:
    """Fused clamp, round, clip-count, and BGR HWC / RGB CHW uint8 pack."""
    _, _, H, W = src.shape
    n_pixels = H * W
    clip_counter.zero_()
    grid = (triton.cdiv(n_pixels, 1024),)
    _nchw_f32_to_u8_clip_kernel[grid](
        src,
        bgr_u8 if bgr_u8 is not None else src,
        rgb_u8 if rgb_u8 is not None else src,
        clip_counter,
        n_pixels,
        WRITE_BGR=bgr_u8 is not None,
        WRITE_RGB=rgb_u8 is not None,
        BLOCK=1024,
    )


def bgr_to_lum(img: torch.Tensor, lum: torch.Tensor) -> torch.Tensor:
    _, _, H, W = img.shape
    n_pixels = H * W
    grid = (triton.cdiv(n_pixels, 1024),)
    _bgr_to_lum_kernel[grid](img, lum, n_pixels, BLOCK=1024)
    return lum


def add_lum_delta_to_u8_clip(
    img: torch.Tensor,
    lum_new: torch.Tensor,
    lum_old: torch.Tensor,
    clip_counter: torch.Tensor,
    bgr_u8: torch.Tensor | None = None,
    rgb_u8: torch.Tensor | None = None,
) -> None:
    _, _, H, W = img.shape
    n_pixels = H * W
    clip_counter.zero_()
    grid = (triton.cdiv(n_pixels, 1024),)
    _add_lum_delta_to_u8_clip_kernel[grid](
        img,
        lum_new,
        lum_old,
        bgr_u8 if bgr_u8 is not None else img,
        rgb_u8 if rgb_u8 is not None else img,
        clip_counter,
        n_pixels,
        WRITE_BGR=bgr_u8 is not None,
        WRITE_RGB=rgb_u8 is not None,
        BLOCK=1024,
    )


def riesz_band_step_fused(
    band: torch.Tensor,
    ref_b: torch.Tensor,
    ref_rx: torch.Tensor,
    ref_ry: torch.Tensor,
    phase: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    filt_amp: torch.Tensor,
    amp: torch.Tensor,
    norm: torch.Tensor,
    out_band: torch.Tensor,
    coeffs_with_zi: list[tuple[float, float, float, float, float, float, float]],
    gain: float,
    is_first: bool,
    hsum_fa: torch.Tensor | None = None,
    hsum_a: torch.Tensor | None = None,
) -> torch.Tensor:
    _, _, H, W = band.shape
    n_sections = len(coeffs_with_zi)
    padded = list(coeffs_with_zi) + [(0.0,) * 7] * (4 - n_sections)
    flat = [v for sec in padded[:4] for v in sec]
    grid = (triton.cdiv(W, 32), triton.cdiv(H, 16))
    _riesz_phase_bandpass_kernel[grid](
        band,
        ref_b,
        ref_rx,
        ref_ry,
        phase,
        z1,
        z2,
        filt_amp,
        amp,
        norm,
        H,
        W,
        *flat,
        IS_FIRST=is_first,
        N_SECTIONS=n_sections,
        BLOCK_X=32,
        BLOCK_Y=16,
    )
    if hsum_fa is None:
        hsum_fa = torch.empty_like(filt_amp)
    if hsum_a is None:
        hsum_a = torch.empty_like(amp)
    _riesz_smooth_horiz_kernel[grid](
        filt_amp,
        amp,
        hsum_fa,
        hsum_a,
        H,
        W,
        BLOCK_X=32,
        BLOCK_Y=16,
    )
    _riesz_smooth_vert_reconstruct_kernel[grid](
        band,
        hsum_fa,
        hsum_a,
        norm,
        out_band,
        H,
        W,
        float(gain),
        BLOCK_X=32,
        BLOCK_Y=16,
    )
    return out_band


def pulse_soft_limit_u8(
    img: torch.Tensor,
    sig: torch.Tensor,
    mask: torch.Tensor,
    glare: torch.Tensor,
    eff_gain: float,
    clip_counter: torch.Tensor,
    bgr_u8: torch.Tensor | None = None,
    rgb_u8: torch.Tensor | None = None,
) -> None:
    _, _, H, W = img.shape
    n_pixels = H * W
    clip_counter.zero_()
    grid = (triton.cdiv(n_pixels, 1024),)
    _pulse_soft_limit_kernel[grid](
        img,
        sig,
        mask,
        glare,
        bgr_u8 if bgr_u8 is not None else img,
        rgb_u8 if rgb_u8 is not None else img,
        clip_counter,
        n_pixels,
        float(eff_gain),
        WRITE_BGR=bgr_u8 is not None,
        WRITE_RGB=rgb_u8 is not None,
        BLOCK=1024,
    )
