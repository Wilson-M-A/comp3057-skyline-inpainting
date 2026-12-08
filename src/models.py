"""Unified frozen model architectures, zero-leakage prior builders, and metrics for COMP3057.

All architectures match their corresponding Colab training notebooks identically so frozen
checkpoints load with ``strict=True`` and reproduce validation metrics exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
TELEA_R = 3
BORDER = 4
CANNY_LOW = 50
CANNY_HIGH = 150
_DILATE_KERNEL = np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Shared building blocks
# ─────────────────────────────────────────────────────────────────────────────
def conv_block(in_ch: int, out_ch: int, inplace: bool = False) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.GroupNorm(4, out_ch),
        nn.ReLU(inplace=inplace),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.GroupNorm(4, out_ch),
        nn.ReLU(inplace=inplace),
    )


class AttentionGate(nn.Module):
    """Mask-aware soft attention gate adapted from Oktay et al. (MIDL 2018)."""

    def __init__(self, x_ch: int, g_ch: int, inter_ch: int):
        super().__init__()
        self.Wx = nn.Conv2d(x_ch, inter_ch, 1, bias=False)
        self.Wg = nn.Conv2d(g_ch, inter_ch, 1, bias=False)
        self.Wm = nn.Conv2d(1, inter_ch, 1, bias=False)
        self.psi = nn.Conv2d(inter_ch, 1, 1, bias=True)
        self.bn = nn.BatchNorm2d(inter_ch)

    def forward(self, x: torch.Tensor, g: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        m = mask if mask.shape[2:] == x.shape[2:] else F.interpolate(mask, size=x.shape[2:], mode="area")
        attn = torch.sigmoid(self.psi(F.relu(self.bn(self.Wx(x) + self.Wg(g) + self.Wm(m)))))
        return x * attn


class AxialStripContext(nn.Module):
    """Multi-scale axial context: 3x3, dilated 3x3 (d=2), vertical (7x1), horizontal (1x7)."""

    def __init__(self, ch: int):
        super().__init__()
        b = ch // 4
        self.b_local = nn.Sequential(nn.Conv2d(ch, b, 3, padding=1), nn.GroupNorm(4, b), nn.ReLU(inplace=True))
        self.b_dil = nn.Sequential(nn.Conv2d(ch, b, 3, padding=2, dilation=2), nn.GroupNorm(4, b), nn.ReLU(inplace=True))
        self.b_vert = nn.Sequential(nn.Conv2d(ch, b, (7, 1), padding=(3, 0)), nn.GroupNorm(4, b), nn.ReLU(inplace=True))
        self.b_horiz = nn.Sequential(nn.Conv2d(ch, b, (1, 7), padding=(0, 3)), nn.GroupNorm(4, b), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(ch, ch, 1), nn.GroupNorm(4, ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat((self.b_local(x), self.b_dil(x), self.b_vert(x), self.b_horiz(x)), dim=1)
        return x + self.fuse(cat)


class SpectralUnit(nn.Module):
    """2D Real FFT global frequency mixing unit (inspired by LaMa / Suvorov et al., WACV 2022)."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch * 2, ch * 2, 1, bias=False),
            nn.GroupNorm(4, ch * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch * 2, ch * 2, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ffted = torch.fft.rfft2(x.float().contiguous(), norm="ortho")
        cat = torch.cat((ffted.real, ffted.imag), dim=1)
        out = self.conv(cat)
        c = x.shape[1]
        spec = torch.complex(out[:, :c], out[:, c:])
        return torch.fft.irfft2(spec, s=(h, w), norm="ortho").to(x.dtype)


class FFCResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        half = ch // 2
        self.local_branch = nn.Sequential(
            nn.Conv2d(half, half, 3, padding=1),
            nn.GroupNorm(4, half),
            nn.ReLU(inplace=True),
            nn.Conv2d(half, half, 3, padding=1),
            nn.GroupNorm(4, half),
        )
        self.global_branch = SpectralUnit(ch - half)
        self.fuse = nn.Sequential(nn.Conv2d(ch, ch, 1), nn.GroupNorm(4, ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[1] // 2
        return x + self.fuse(torch.cat((self.local_branch(x[:, :half]), self.global_branch(x[:, half:])), dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Frozen model architectures
# ─────────────────────────────────────────────────────────────────────────────
class SmallUNet(nn.Module):
    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.enc1 = conv_block(in_ch, 16)
        self.enc2 = conv_block(16, 32)
        self.enc3 = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.center = conv_block(64, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = conv_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.output = nn.Conv2d(16, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        m = self.center(self.pool(c))
        v = self.dec3(torch.cat((self.up3(m), c), 1))
        v = self.dec2(torch.cat((self.up2(v), b), 1))
        v = self.dec1(torch.cat((self.up1(v), a), 1))
        return torch.sigmoid(self.output(v))


class SmallUNetEdge(SmallUNet):
    def __init__(self):
        super().__init__(in_ch=5)


class AttentionUNet(nn.Module):
    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.enc1 = conv_block(in_ch, 16)
        self.enc2 = conv_block(16, 32)
        self.enc3 = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.center = conv_block(64, 128)
        self.att3 = AttentionGate(64, 128, 32)
        self.att2 = AttentionGate(32, 64, 16)
        self.att1 = AttentionGate(16, 32, 8)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = conv_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.output = nn.Conv2d(16, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hole_mask = x[:, 3:4]
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        m = self.center(self.pool(c))
        c_ = self.att3(c, m, hole_mask)
        v = self.dec3(torch.cat((self.up3(m), c_), 1))
        b_ = self.att2(b, v, hole_mask)
        v = self.dec2(torch.cat((self.up2(v), b_), 1))
        a_ = self.att1(a, v, hole_mask)
        v = self.dec1(torch.cat((self.up1(v), a_), 1))
        return torch.sigmoid(self.output(v))


class EdgeAttentionUNet(AttentionUNet):
    def __init__(self):
        super().__init__(in_ch=5)


class SmallUNetResidual(SmallUNet):
    def __init__(self):
        super().__init__(in_ch=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, :3]
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        m = self.center(self.pool(c))
        v = self.dec3(torch.cat((self.up3(m), c), 1))
        v = self.dec2(torch.cat((self.up2(v), b), 1))
        v = self.dec1(torch.cat((self.up1(v), a), 1))
        return base + torch.tanh(self.output(v))


class TeleaResEdgeAttentionUNet(AttentionUNet):
    def __init__(self):
        super().__init__(in_ch=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, :3]
        hole_mask = x[:, 3:4]
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        m = self.center(self.pool(c))
        c_ = self.att3(c, m, hole_mask)
        v = self.dec3(torch.cat((self.up3(m), c_), 1))
        b_ = self.att2(b, v, hole_mask)
        v = self.dec2(torch.cat((self.up2(v), b_), 1))
        a_ = self.att1(a, v, hole_mask)
        v = self.dec1(torch.cat((self.up1(v), a_), 1))
        return base + torch.tanh(self.output(v))


class MultiPriorNoFFCUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(10, 16)
        self.enc2 = conv_block(16, 32)
        self.enc3 = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.center = conv_block(64, 128)
        self.att3 = AttentionGate(64, 128, 32)
        self.att2 = AttentionGate(32, 64, 16)
        self.att1 = AttentionGate(16, 32, 8)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = conv_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.gate_head = nn.Conv2d(16, 3, 1)
        self.res_head = nn.Conv2d(16, 3, 1)

    def _bottleneck(self, c: torch.Tensor) -> torch.Tensor:
        return self.center(self.pool(c))

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        p_telea, p_vert, p_horiz, hole_mask = x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:10]
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        m = self._bottleneck(c)
        c_ = self.att3(c, m, hole_mask)
        v = self.dec3(torch.cat((self.up3(m), c_), 1))
        b_ = self.att2(b, v, hole_mask)
        v = self.dec2(torch.cat((self.up2(v), b_), 1))
        a_ = self.att1(a, v, hole_mask)
        v = self.dec1(torch.cat((self.up1(v), a_), 1))
        w = torch.softmax(self.gate_head(v), dim=1)
        fused = w[:, 0:1] * p_telea + w[:, 1:2] * p_vert + w[:, 2:3] * p_horiz
        pred = fused + torch.tanh(self.res_head(v))
        return (pred, w) if return_weights else pred


class MultiPriorFFCUNet(MultiPriorNoFFCUNet):
    def __init__(self):
        super().__init__()
        self.ffc = FFCResBlock(128)

    def _bottleneck(self, c: torch.Tensor) -> torch.Tensor:
        return self.ffc(self.center(self.pool(c)))


class MultiPrior7AxialFFCUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(24, 24, inplace=True)
        self.enc2 = conv_block(24, 32, inplace=True)
        self.enc3 = conv_block(32, 64, inplace=True)
        self.enc4 = conv_block(64, 128, inplace=True)
        self.pool = nn.MaxPool2d(2)
        self.center = conv_block(128, 160, inplace=True)
        self.axial = AxialStripContext(160)
        self.ffc = FFCResBlock(160)
        self.att4 = AttentionGate(128, 160, 48)
        self.att3 = AttentionGate(64, 128, 32)
        self.att2 = AttentionGate(32, 64, 16)
        self.att1 = AttentionGate(24, 32, 12)
        self.up4 = nn.ConvTranspose2d(160, 128, 2, stride=2)
        self.dec4 = conv_block(256, 128, inplace=True)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = conv_block(128, 64, inplace=True)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32, inplace=True)
        self.up1 = nn.ConvTranspose2d(32, 24, 2, stride=2)
        self.dec1 = conv_block(48, 24, inplace=True)
        self.gate_head = nn.Conv2d(24, 7, 1)
        self.res_head = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 3, 1),
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        priors = x[:, :21].view(x.shape[0], 7, 3, x.shape[2], x.shape[3])
        hole_mask = x[:, 21:22]
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        d = self.enc4(self.pool(c))
        m = self.ffc(self.axial(self.center(self.pool(d))))
        d_ = self.att4(d, m, hole_mask)
        v = self.dec4(torch.cat((self.up4(m), d_), 1))
        c_ = self.att3(c, v, hole_mask)
        v = self.dec3(torch.cat((self.up3(v), c_), 1))
        b_ = self.att2(b, v, hole_mask)
        v = self.dec2(torch.cat((self.up2(v), b_), 1))
        a_ = self.att1(a, v, hole_mask)
        v = self.dec1(torch.cat((self.up1(v), a_), 1))
        w = torch.softmax(self.gate_head(v), dim=1)
        fused = (w.unsqueeze(2) * priors).sum(dim=1)
        pred = fused + torch.tanh(self.res_head(v))
        return (pred, w) if return_weights else pred


# ─────────────────────────────────────────────────────────────────────────────
# Zero-leakage prior & input builders
# ─────────────────────────────────────────────────────────────────────────────
def compute_telea(crop_uint8: np.ndarray, x: int, y: int, side: int) -> np.ndarray:
    h, w = crop_uint8.shape[:2]
    masked = np.ascontiguousarray(crop_uint8.copy())
    masked[y : y + side, x : x + side] = 0
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    mask_u8[y : y + side, x : x + side] = 255
    return cv2.inpaint(masked, mask_u8, TELEA_R, cv2.INPAINT_TELEA)


def compute_edge(crop_uint8: np.ndarray, x: int, y: int, side: int) -> np.ndarray:
    h, w = crop_uint8.shape[:2]
    masked = np.ascontiguousarray(crop_uint8.copy())
    masked[y : y + side, x : x + side] = 0
    gray = cv2.cvtColor(masked, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH).astype(np.float32) / 255.0
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    mask_u8[y : y + side, x : x + side] = 1
    blocked = cv2.dilate(mask_u8, _DILATE_KERNEL)
    edge[blocked == 1] = 0.0
    return edge


def compute_three_priors(
    crop_uint8: np.ndarray, x: int, y: int, side: int, pre_telea: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = crop_uint8.shape[:2]
    masked = np.ascontiguousarray(crop_uint8.copy())
    masked[y : y + side, x : x + side] = 0
    p_telea = pre_telea if pre_telea is not None else compute_telea(crop_uint8, x, y, side)

    p_vert = masked.copy()
    has_t, has_b = (y > 0), (y + side < h)
    top_row = masked[y - 1, x : x + side].astype(np.float32) if has_t else masked[y + side, x : x + side].astype(np.float32)
    bot_row = masked[y + side, x : x + side].astype(np.float32) if has_b else masked[y - 1, x : x + side].astype(np.float32)
    tv = np.linspace(1.0 / (side + 1), side / (side + 1), side, dtype=np.float32)[:, None, None]
    if not has_t:
        tv = np.ones_like(tv)
    if not has_b:
        tv = np.zeros_like(tv)
    p_vert[y : y + side, x : x + side] = np.clip(
        np.rint((1.0 - tv) * top_row[None] + tv * bot_row[None]), 0, 255
    ).astype(np.uint8)

    p_horiz = masked.copy()
    has_l, has_r = (x > 0), (x + side < w)
    l_col = masked[y : y + side, x - 1].astype(np.float32) if has_l else masked[y : y + side, x + side].astype(np.float32)
    r_col = masked[y : y + side, x + side].astype(np.float32) if has_r else masked[y : y + side, x - 1].astype(np.float32)
    th = np.linspace(1.0 / (side + 1), side / (side + 1), side, dtype=np.float32)[None, :, None]
    if not has_l:
        th = np.ones_like(th)
    if not has_r:
        th = np.zeros_like(th)
    p_horiz[y : y + side, x : x + side] = np.clip(
        np.rint((1.0 - th) * l_col[:, None] + th * r_col[:, None]), 0, 255
    ).astype(np.uint8)

    return p_telea, p_vert, p_horiz


def build_7priors_and_coords(
    crop_uint8: np.ndarray, x: int, y: int, side: int, pre_telea: np.ndarray | None = None
) -> np.ndarray:
    h, w = crop_uint8.shape[:2]
    masked = np.ascontiguousarray(crop_uint8.copy())
    masked[y : y + side, x : x + side] = 0
    p_telea = pre_telea if pre_telea is not None else compute_telea(crop_uint8, x, y, side)

    has_t, has_b = (y > 0), (y + side < h)
    top_row = masked[y - 1, x : x + side].astype(np.float32) if has_t else masked[y + side, x : x + side].astype(np.float32)
    bot_row = masked[y + side, x : x + side].astype(np.float32) if has_b else masked[y - 1, x : x + side].astype(np.float32)
    tv = np.linspace(1.0 / (side + 1), side / (side + 1), side, dtype=np.float32)[:, None, None]
    if not has_t:
        tv = np.ones_like(tv)
    if not has_b:
        tv = np.zeros_like(tv)

    has_l, has_r = (x > 0), (x + side < w)
    l_col = masked[y : y + side, x - 1].astype(np.float32) if has_l else masked[y : y + side, x + side].astype(np.float32)
    r_col = masked[y : y + side, x + side].astype(np.float32) if has_r else masked[y : y + side, x - 1].astype(np.float32)
    th = np.linspace(1.0 / (side + 1), side / (side + 1), side, dtype=np.float32)[None, :, None]
    if not has_l:
        th = np.ones_like(th)
    if not has_r:
        th = np.zeros_like(th)

    base_f = masked.astype(np.float32) / 255.0
    p_list = [p_telea.astype(np.float32) / 255.0]
    fills = [
        ((1.0 - tv) * top_row[None] + tv * bot_row[None]) / 255.0,
        ((1.0 - th) * l_col[:, None] + th * r_col[:, None]) / 255.0,
        np.broadcast_to(top_row[None] / 255.0, (side, side, 3)),
        np.broadcast_to(bot_row[None] / 255.0, (side, side, 3)),
        np.broadcast_to(l_col[:, None] / 255.0, (side, side, 3)),
        np.broadcast_to(r_col[:, None] / 255.0, (side, side, 3)),
    ]
    for patch in fills:
        arr = base_f.copy()
        arr[y : y + side, x : x + side] = patch
        p_list.append(arr)

    mask_f = np.zeros((h, w, 1), dtype=np.float32)
    mask_f[y : y + side, x : x + side, 0] = 1.0
    rel_y = np.zeros((h, w, 1), dtype=np.float32)
    rel_x = np.zeros((h, w, 1), dtype=np.float32)
    rel_y[y : y + side, x : x + side, 0] = np.linspace(0.0, 1.0, side, dtype=np.float32)[:, None]
    rel_x[y : y + side, x : x + side, 0] = np.linspace(0.0, 1.0, side, dtype=np.float32)[None, :]
    return np.concatenate(p_list + [mask_f, rel_y, rel_x], axis=2).transpose(2, 0, 1)


def build_input_tensor(
    input_mode: str,
    crop_uint8: np.ndarray,
    x: int,
    y: int,
    side: int,
    pre_telea: np.ndarray | None = None,
    pre_edge: np.ndarray | None = None,
) -> np.ndarray:
    """Return (C, 256, 256) float32 input matching the model's exact input mode."""
    h, w = crop_uint8.shape[:2]
    mask = np.zeros((1, h, w), dtype=np.float32)
    mask[0, y : y + side, x : x + side] = 1.0

    if input_mode == "masked_4ch":
        rgb = crop_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0
        rgb[:, y : y + side, x : x + side] = 0.0
        return np.concatenate((rgb, mask), axis=0)
    if input_mode == "masked_edge_5ch":
        rgb = crop_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0
        rgb[:, y : y + side, x : x + side] = 0.0
        edge = pre_edge if pre_edge is not None else compute_edge(crop_uint8, x, y, side)
        return np.concatenate((rgb, mask, edge[None]), axis=0)
    if input_mode == "telea_4ch":
        telea = pre_telea if pre_telea is not None else compute_telea(crop_uint8, x, y, side)
        rgb = telea.astype(np.float32).transpose(2, 0, 1) / 255.0
        return np.concatenate((rgb, mask), axis=0)
    if input_mode == "telea_edge_5ch":
        telea = pre_telea if pre_telea is not None else compute_telea(crop_uint8, x, y, side)
        rgb = telea.astype(np.float32).transpose(2, 0, 1) / 255.0
        edge = pre_edge if pre_edge is not None else compute_edge(crop_uint8, x, y, side)
        return np.concatenate((rgb, mask, edge[None]), axis=0)
    if input_mode == "mp3_10ch":
        pt, pv, ph = compute_three_priors(crop_uint8, x, y, side, pre_telea=pre_telea)
        return np.concatenate(
            (
                pt.astype(np.float32).transpose(2, 0, 1) / 255.0,
                pv.astype(np.float32).transpose(2, 0, 1) / 255.0,
                ph.astype(np.float32).transpose(2, 0, 1) / 255.0,
                mask,
            ),
            axis=0,
        )
    if input_mode == "mp7_24ch":
        return build_7priors_and_coords(crop_uint8, x, y, side, pre_telea=pre_telea)
    raise ValueError(f"Unknown input_mode: {input_mode}")


# ─────────────────────────────────────────────────────────────────────────────
# Metrics: MAE, MSE, PSNR, SSIM (Wang et al. 2004), Sobel sharpness, Regions
# ─────────────────────────────────────────────────────────────────────────────
def _gaussian_kernel_1d(win_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(win_size, dtype=np.float64) - win_size // 2
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


_GAUSS_1D = _gaussian_kernel_1d(11, 1.5)
_GAUSS_2D = np.outer(_GAUSS_1D, _GAUSS_1D).astype(np.float32)


def hole_metrics(pred_u8: np.ndarray, gt_u8: np.ndarray, x: int, y: int, side: int) -> dict[str, float]:
    """Compute hole-only MAE, MSE, PSNR, SSIM (patch), and Sobel gradient ratio on uint8 RGB."""
    p = pred_u8[y : y + side, x : x + side].astype(np.float64)
    g = gt_u8[y : y + side, x : x + side].astype(np.float64)
    diff = p - g
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = 100.0 if mse < 1e-12 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))

    # Wang et al. (2004) SSIM over the side x side hole patch, averaged over R/G/B
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssims = []
    for ch in range(3):
        pc = p[:, :, ch].astype(np.float32)
        gc = g[:, :, ch].astype(np.float32)
        mu_p = cv2.filter2D(pc, -1, _GAUSS_2D, borderType=cv2.BORDER_REFLECT)
        mu_g = cv2.filter2D(gc, -1, _GAUSS_2D, borderType=cv2.BORDER_REFLECT)
        sig_p2 = cv2.filter2D(pc * pc, -1, _GAUSS_2D, borderType=cv2.BORDER_REFLECT) - mu_p * mu_p
        sig_g2 = cv2.filter2D(gc * gc, -1, _GAUSS_2D, borderType=cv2.BORDER_REFLECT) - mu_g * mu_g
        sig_pg = cv2.filter2D(pc * gc, -1, _GAUSS_2D, borderType=cv2.BORDER_REFLECT) - mu_p * mu_g
        num = (2.0 * mu_p * mu_g + c1) * (2.0 * sig_pg + c2)
        den = (mu_p * mu_p + mu_g * mu_g + c1) * (sig_p2 + sig_g2 + c2)
        ssims.append(float(np.mean(num / np.maximum(den, 1e-12))))
    ssim = float(np.mean(ssims))

    # Sobel gradient magnitude on full composite image (restricted to hole)
    pg_gray = pred_u8.astype(np.float32).mean(axis=2) / 255.0
    gt_gray = gt_u8.astype(np.float32).mean(axis=2) / 255.0
    sp = np.sqrt(cv2.Sobel(pg_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(pg_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-6)
    sg = np.sqrt(cv2.Sobel(gt_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gt_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-6)
    sobel_pred_sum = float(sp[y : y + side, x : x + side].sum())
    sobel_gt_sum = float(sg[y : y + side, x : x + side].sum())

    return dict(mae=mae, mse=mse, psnr=psnr, ssim=ssim, sobel_pred_sum=sobel_pred_sum, sobel_gt_sum=sobel_gt_sum)


def classify_hole_region(gt_u8: np.ndarray, x: int, y: int, side: int) -> str:
    """Transparent 3-region classifier for skyline post-hoc analysis (uses GT patch only for analysis).

    Classes:
      - '纯天空或水面': uniformly smooth low-gradient patch (sky, clouds, calm water)
      - '楼体与天空交界': mixed smooth-sky + textured-building patch (rooftops & skyline boundary)
      - '楼体及周边': dense textured urban structures throughout the patch
    """
    gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    local_grad = cv2.blur(grad, (7, 7))[y : y + side, x : x + side]
    patch_gray = gray[y : y + side, x : x + side]

    smooth_frac = float((local_grad < 18.0).mean())
    textured_frac = float((local_grad >= 28.0).mean())
    mean_grad = float(local_grad.mean())
    std_gray = float(patch_gray.std())

    if mean_grad < 16.0 and std_gray < 18.0 and textured_frac < 0.10:
        return "纯天空或水面"
    if smooth_frac >= 0.20 and textured_frac >= 0.15:
        return "楼体与天空交界"
    # Also catch sharp high-contrast rooftop boundaries where upper strip is brighter & smoother than lower strip
    q = max(4, side // 4)
    top_g, bot_g = float(local_grad[:q].mean()), float(local_grad[-q:].mean())
    top_l, bot_l = float(patch_gray[:q].mean()), float(patch_gray[-q:].mean())
    if top_g < 20.0 and bot_g > 32.0 and (top_l - bot_l) > 20.0:
        return "楼体与天空交界"
    return "楼体及周边"


# ─────────────────────────────────────────────────────────────────────────────
# Registry of all frozen models for reproducible validation & one-shot test eval
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    group: str
    arch_cls: Callable[[], nn.Module]
    input_mode: str
    ckpt_rel: str
    supports_tta: bool = False


FROZEN_MODELS: list[ModelSpec] = [
    ModelSpec("base_ep100", "Base U-Net (ep.100)", "ablation_start", SmallUNet, "masked_4ch", "unet_baseline_resume_result 100/best.pt"),
    ModelSpec("13_base_ep200", "Base U-Net (ep.200, #13)", "ablation", SmallUNet, "masked_4ch", "unet256_baseline_continue_result 200/best.pt"),
    ModelSpec("09_edge", "+Edge M1 (#09)", "ablation", SmallUNetEdge, "masked_edge_5ch", "unet256_edge_result/best.pt"),
    ModelSpec("10_attn", "+Mask-Aware M2 (#10)", "ablation", AttentionUNet, "masked_4ch", "unet256_attention_result new10/best.pt"),
    ModelSpec("11_edge_attn", "+M1+M2 (#11)", "ablation", EdgeAttentionUNet, "masked_edge_5ch", "unet256_edge_attention_result/best.pt"),
    ModelSpec("14_telea_res", "Telea Residual (#14)", "hybrid", SmallUNetResidual, "telea_4ch", "unet256_telea_residual_result 14/best.pt"),
    ModelSpec("15_fusion", "Telea+Attn+Edge (#15)", "hybrid", TeleaResEdgeAttentionUNet, "telea_edge_5ch", "unet256_telea_res_fusion_result15/best.pt"),
    ModelSpec("16_gan_best", "Telea Res + GAN ep.23 (#16)", "gan", SmallUNetResidual, "telea_4ch", "unet256_telea_res_gan_result 16/best_mae.pt"),
    ModelSpec("16_gan_final", "Telea Res + GAN ep.30 (#16)", "gan", SmallUNetResidual, "telea_4ch", "unet256_telea_res_gan_result 16/final_gan.pt"),
    ModelSpec("18_mp3_noffc", "MultiPrior-3 no-FFC (#18)", "multiprior", MultiPriorNoFFCUNet, "mp3_10ch", "unet256_multiprior_noffc_result 18/best.pt", supports_tta=True),
    ModelSpec("17_mp3_ffc", "MultiPrior-3 + FFC (#17)", "multiprior", MultiPriorFFCUNet, "mp3_10ch", "unet256_multiprior_ffc_result 17/best.pt", supports_tta=True),
    ModelSpec("19_mp7_axial_ffc", "MultiPrior-7 + Axial + FFC (#19)", "multiprior", MultiPrior7AxialFFCUNet, "mp7_24ch", "unet256_multiprior7_axial_ffc_result 19/best.pt", supports_tta=True),
]


def load_frozen_model(spec: ModelSpec, device: torch.device) -> nn.Module:
    ckpt_path = ROOT / spec.ckpt_rel
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = spec.arch_cls().to(device, memory_format=torch.channels_last)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_hole(
    model: nn.Module,
    spec: ModelSpec,
    crop_uint8: np.ndarray,
    x: int,
    y: int,
    side: int,
    device: torch.device,
    pre_telea: np.ndarray | None = None,
    pre_edge: np.ndarray | None = None,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predict completed 256x256 uint8 RGB (preserving outside pixels byte-for-byte) + optional gate weights."""
    inp_np = build_input_tensor(spec.input_mode, crop_uint8, x, y, side, pre_telea=pre_telea, pre_edge=pre_edge)
    inp = torch.from_numpy(inp_np[None]).to(device, memory_format=torch.channels_last)
    has_w = isinstance(model, (MultiPriorNoFFCUNet, MultiPrior7AxialFFCUNet))
    if has_w:
        pred, w = model(inp, return_weights=True)
        weights_np = w[0].cpu().numpy()
    else:
        pred = model(inp)
        weights_np = None

    if use_tta:
        flip_crop = np.ascontiguousarray(crop_uint8[:, ::-1])
        fx = 256 - x - side
        inp_f_np = build_input_tensor(spec.input_mode, flip_crop, fx, y, side)
        inp_f = torch.from_numpy(inp_f_np[None]).to(device, memory_format=torch.channels_last)
        pred_f = torch.flip(model(inp_f), dims=[3])
        pred = 0.5 * (pred + pred_f)

    pred_u8 = pred[0].clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
    comp = crop_uint8.copy()
    comp[y : y + side, x : x + side] = pred_u8[y : y + side, x : x + side]
    return comp, weights_np
