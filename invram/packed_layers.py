# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Real uint8 bit-packed 2-bit / 4-bit / 8-bit Linear layers with custom autograd (zero BF16 weight caching)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def pack_weight_tensor(
    w: torch.Tensor,
    bits: int,
    group_size: int = 64,
    grid_steps: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...], int]:
    """
    Quantize and genuinely pack a 2D weight tensor into uint8:
      - bits=2: 4 values per uint8 byte  (0.25 B/param + fp16 scale/lo)
      - bits=4: 2 values per uint8 byte  (0.50 B/param + fp16 scale/lo)
      - bits=8: 1 value  per uint8 byte  (1.00 B/param + fp16 scale/lo)
    Returns (q_packed [uint8], scale [fp16], lo [fp16], orig_shape, pad).
    """
    assert bits in (2, 4, 8), f"Unsupported bits: {bits}"
    orig_shape = tuple(w.shape)
    # Chunk huge tensors (e.g. 152K-vocab lm_head) so GPU packing never spikes >0.3 GB
    if w.numel() > 40_000_000 and w.ndim == 2:
        chunk_rows = max(64, (20_000_000 // max(1, w.shape[1])))
        # Ensure chunk elements divisible by group_size
        step = max(1, (chunk_rows * w.shape[1] // group_size) * group_size // max(1, w.shape[1]))
        # Simpler: flatten and process group chunks directly
        flat_all = w.detach().reshape(-1)
        pad = (group_size - (flat_all.numel() % group_size)) % group_size
        if pad > 0:
            flat_all = torch.cat([flat_all, torch.zeros(pad, device=flat_all.device, dtype=flat_all.dtype)])
        g_all = flat_all.view(-1, group_size)
        n_groups = g_all.shape[0]
        g_chunk = 65536
        p_parts, s_parts, l_parts = [], [], []
        # Keep 8-bit CPU packing strictly on CPU (0 GB GPU!) so near-full 8GB GPUs never OOM during packing
        pack_dev = "cpu" if (bits == 8 and w.device.type == "cpu") else "cuda"
        for start in range(0, n_groups, g_chunk):
            sub = g_all[start : start + g_chunk].to(pack_dev, dtype=torch.float32)
            qp, sc, lo, _, _ = pack_weight_tensor(sub, bits=bits, group_size=group_size, grid_steps=grid_steps)
            p_parts.append(qp.cpu())
            s_parts.append(sc.cpu())
            l_parts.append(lo.cpu())
            del sub, qp, sc, lo
        return torch.cat(p_parts, dim=0).contiguous(), torch.cat(s_parts, dim=0).contiguous(), torch.cat(l_parts, dim=0).contiguous(), orig_shape, pad

    w_f = w.detach().float()
    flat = w_f.reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=torch.float32)])
    g = flat.view(-1, group_size)
    qmax = (1 << bits) - 1

    if bits == 2:
        g_min0 = g.amin(dim=1, keepdim=True)
        g_max0 = g.amax(dim=1, keepdim=True)
        center = 0.5 * (g_min0 + g_max0)
        half = 0.5 * (g_max0 - g_min0)
        best_err = torch.full((g.shape[0], 1), float("inf"), device=g.device, dtype=torch.float32)
        best_lo = g_min0.clone()
        best_scale = (g_max0 - g_min0).clamp(min=1e-8) / 3.0
        for i in range(grid_steps):
            r = 0.55 + 0.45 * (i / max(1, grid_steps - 1))
            lo = center - r * half
            hi = center + r * half
            scale = (hi - lo).clamp(min=1e-8) / 3.0
            q = torch.round((g - lo) / scale).clamp(0, 3)
            deq = q * scale + lo
            err = (g - deq).pow(2).mean(dim=1, keepdim=True)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_lo = torch.where(mask, lo, best_lo)
            best_scale = torch.where(mask, scale, best_scale)
        lo_f, scale_f = best_lo, best_scale
    else:
        lo_f = g.amin(dim=1, keepdim=True)
        hi_f = g.amax(dim=1, keepdim=True)
        scale_f = (hi_f - lo_f).clamp(min=1e-8) / float(qmax)

    # Store scale & lo in fp16 and quantize against those exact fp16 constants
    lo_h = lo_f.to(torch.float16)
    scale_h = scale_f.to(torch.float16).clamp(min=1e-6)
    q_int = torch.round((g - lo_h.float()) / scale_h.float()).clamp(0, qmax).to(torch.uint8)

    if bits == 2:
        # group_size must be divisible by 4 (64 % 4 == 0)
        q4 = q_int.view(-1, group_size // 4, 4)
        packed = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    elif bits == 4:
        q2 = q_int.view(-1, group_size // 2, 2)
        packed = q2[..., 0] | (q2[..., 1] << 4)
    else:
        packed = q_int

    return packed.contiguous(), scale_h.squeeze(1).contiguous(), lo_h.squeeze(1).contiguous(), orig_shape, pad


def unpack_weight_tensor(
    q_packed: torch.Tensor,
    scale: torch.Tensor,
    lo: torch.Tensor,
    orig_shape: Tuple[int, ...],
    pad: int,
    bits: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 packed tensor back to BF16/FP16 on-the-fly for a single layer."""
    if bits == 2:
        q0 = q_packed & 0x03
        q1 = (q_packed >> 2) & 0x03
        q2 = (q_packed >> 4) & 0x03
        q3 = (q_packed >> 6) & 0x03
        q_u8 = torch.stack([q0, q1, q2, q3], dim=-1).reshape(q_packed.shape[0], -1)
    elif bits == 4:
        q0 = q_packed & 0x0F
        q1 = (q_packed >> 4) & 0x0F
        q_u8 = torch.stack([q0, q1], dim=-1).reshape(q_packed.shape[0], -1)
    else:
        q_u8 = q_packed

    w = q_u8.to(out_dtype) * scale.to(out_dtype).unsqueeze(1) + lo.to(out_dtype).unsqueeze(1)
    flat = w.reshape(-1)
    if pad > 0:
        flat = flat[:-pad]
    return flat.view(orig_shape)


class _PackedLoRALinearFn(torch.autograd.Function):
    """Unpacks the single layer's weight on-the-fly in forward AND backward; never caches BF16 weights."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        q_packed: torch.Tensor,
        scale: torch.Tensor,
        lo: torch.Tensor,
        bias: Optional[torch.Tensor],
        lora_A: Optional[torch.Tensor],
        lora_B: Optional[torch.Tensor],
        orig_shape: Tuple[int, ...],
        pad: int,
        bits: int,
        scaling: float,
    ) -> torch.Tensor:
        w = unpack_weight_tensor(q_packed, scale, lo, orig_shape, pad, bits, out_dtype=x.dtype)
        b_c = bias.to(x.dtype) if bias is not None else None
        out = F.linear(x, w, b_c)
        del w
        if lora_A is not None and lora_B is not None:
            A_c = lora_A.to(x.dtype)
            B_c = lora_B.to(x.dtype)
            h = F.linear(x, A_c)
            out = out + scaling * F.linear(h, B_c)
            ctx.save_for_backward(x, q_packed, scale, lo, lora_A, lora_B, h)
        else:
            ctx.save_for_backward(x, q_packed, scale, lo)
        ctx.orig_shape = orig_shape
        ctx.pad = pad
        ctx.bits = bits
        ctx.scaling = scaling
        ctx.has_lora = lora_A is not None and lora_B is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            x, q_packed, scale, lo, lora_A, lora_B, h = ctx.saved_tensors
        else:
            x, q_packed, scale, lo = ctx.saved_tensors
            lora_A = lora_B = h = None

        grad_x = grad_A = grad_B = None
        if ctx.needs_input_grad[0]:
            w = unpack_weight_tensor(q_packed, scale, lo, ctx.orig_shape, ctx.pad, ctx.bits, out_dtype=grad_out.dtype)
            grad_x = torch.matmul(grad_out, w)
            del w

        if ctx.has_lora:
            g2d = grad_out.reshape(-1, grad_out.shape[-1])
            x2d = x.reshape(-1, x.shape[-1]).to(g2d.dtype)
            h2d = h.reshape(-1, h.shape[-1]).to(g2d.dtype)
            A_c = lora_A.to(g2d.dtype)
            B_c = lora_B.to(g2d.dtype)
            # grad_h = scaling * grad_out @ lora_B
            grad_h = ctx.scaling * torch.matmul(g2d, B_c)
            if ctx.needs_input_grad[0]:
                grad_x = grad_x + torch.matmul(grad_h, A_c).view_as(x)
            if ctx.needs_input_grad[5]:
                grad_A = torch.matmul(grad_h.T, x2d).to(lora_A.dtype)
            if ctx.needs_input_grad[6]:
                grad_B = (ctx.scaling * torch.matmul(g2d.T, h2d)).to(lora_B.dtype)

        return grad_x, None, None, None, None, grad_A, grad_B, None, None, None, None


class PackedLowBitLinear(nn.Module):
    """Drop-in nn.Linear replacement holding real uint8 packed 2/4/8-bit weights + optional LoRA."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        bits: int,
        group_size: int = 64,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        device: str = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.bits = bits
        self.group_size = group_size
        self.lora_rank = lora_rank
        self.scaling = (lora_alpha / lora_rank) if lora_rank > 0 else 0.0

        # Quantize on GPU (chunked automatically for huge tensors like lm_head), keep only packed uint8 + fp16 scales
        src_w = weight if weight.numel() > 40_000_000 else weight.to(device)
        q_packed, scale, lo, orig_shape, pad = pack_weight_tensor(src_w, bits=bits, group_size=group_size)
        q_packed, scale, lo = q_packed.to(device), scale.to(device), lo.to(device)
        self.orig_shape = orig_shape
        self.pad = pad
        self.register_buffer("q_packed", q_packed)
        self.register_buffer("scale", scale)
        self.register_buffer("lo", lo)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(device=device, dtype=compute_dtype).clone())
        else:
            self.bias = None

        if lora_rank > 0:
            self.lora_A = nn.Parameter(torch.empty((lora_rank, self.in_features), device=device, dtype=compute_dtype))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, lora_rank), device=device, dtype=compute_dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = None
            self.lora_B = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 2,
        group_size: int = 64,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        device: Optional[str] = None,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "PackedLowBitLinear":
        dev = device or str(linear.weight.device)
        dt = compute_dtype or (torch.float32 if dev == "cpu" else torch.bfloat16)
        return cls(
            linear.weight.detach(),
            linear.bias.detach() if linear.bias is not None else None,
            bits=bits,
            group_size=group_size,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            device=dev,
            compute_dtype=dt,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _PackedLoRALinearFn.apply(
            x,
            self.q_packed,
            self.scale,
            self.lo,
            self.bias,
            self.lora_A,
            self.lora_B,
            self.orig_shape,
            self.pad,
            self.bits,
            self.scaling,
        )

    @torch.no_grad()
    def unpack_base(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return unpack_weight_tensor(self.q_packed, self.scale, self.lo, self.orig_shape, self.pad, self.bits, out_dtype=dtype)

    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        assert self.lora_A is not None and self.lora_B is not None
        return (self.scaling * (self.lora_B.float() @ self.lora_A.float())).to(self.lora_A.dtype)

    def packed_bytes(self) -> int:
        n = self.q_packed.numel() * self.q_packed.element_size()
        n += self.scale.numel() * self.scale.element_size()
        n += self.lo.numel() * self.lo.element_size()
        if self.bias is not None:
            n += self.bias.numel() * self.bias.element_size()
        return n


if __name__ == "__main__":
    torch.manual_seed(0)
    w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(2, 16, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for b in (2, 4, 8):
        layer = PackedLowBitLinear(w, None, bits=b, group_size=64, lora_rank=16, device="cuda")
        # Compare forward & backward against unpacked explicit linear
        w_ref = layer.unpack_base(torch.bfloat16)
        x_ref = x.detach().clone().requires_grad_(True)
        A_ref = layer.lora_A.detach().clone().requires_grad_(True)
        B_ref = layer.lora_B.detach().clone().requires_grad_(True)

        y_p = layer(x)
        y_r = F.linear(x_ref, w_ref) + layer.scaling * F.linear(F.linear(x_ref, A_ref), B_ref)
        assert torch.allclose(y_p, y_r, atol=1e-2, rtol=1e-2), f"Forward mismatch for {b}-bit"

        g = torch.randn_like(y_p)
        y_p.backward(g)
        y_r.backward(g)
        assert torch.allclose(x.grad, x_ref.grad, atol=2e-2, rtol=2e-2), f"grad_x mismatch for {b}-bit"
        assert torch.allclose(layer.lora_A.grad, A_ref.grad, atol=2e-2, rtol=2e-2), f"grad_A mismatch for {b}-bit"
        assert torch.allclose(layer.lora_B.grad, B_ref.grad, atol=2e-2, rtol=2e-2), f"grad_B mismatch for {b}-bit"
        x.grad = None

        eff_bp = 8.0 * layer.packed_bytes() / w.numel()
        print(f"[PASS] {b}-bit PackedLowBitLinear: {layer.packed_bytes()/1e6:.2f} MB vs {w.numel()*2/1e6:.2f} MB BF16 ({eff_bp:.2f} real b/p incl. scales)")
