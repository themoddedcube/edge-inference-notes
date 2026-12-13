"""Simulated 4-bit weights and activations (W4A4) for a PyTorch model, as used in "4-bit π0.5, part 2".

Every nn.Linear (except `lm_head` layers) is replaced by
    y = s * (Xq @ Wqᵀ) + b
where Xq and Wq are BF16 tensors that hold the 4-bit values times their block scale exactly, the product is
accumulated and returned in FP32, and s is the product of the per-tensor scales (NVFP4) or 1 (MXFP4).

Formats:
  NVFP4  E2M1 elements in blocks of 16, an E4M3 block scale (saturated at 448), an FP32 tensor scale.
         The activation tensor scale is recomputed on every call (dynamic) or fixed from calibration
         (static: max |x| over calibration inputs / (6 * 448)).
  MXFP4  E2M1 elements in blocks of 32, a power-of-two (E8M0) block scale 2^(floor(log2 amax) - 2), as in the
         OCP Microscaling spec v1.0; values saturate at 6. Rows whose length is not a multiple of 32 are
         zero-padded.
Rounding to E2M1: nearest value; ties to the even code by default (the hardware rule). Part 2's
"NVFP4, dynamic" run used ties toward the smaller magnitude (tie="down"); they differ only at 0.75, 1.75, 3.5.
Rotation (optional): before rounding, each input row is multiplied by a fixed random ±1 sign vector and then by
an orthonormal Hadamard matrix over blocks of the largest power of two dividing its length; the weights get
the same transform, so the product is unchanged up to rounding.

Usage:
    import fp4_simulation as F
    amax = F.calibrate(model, run_calibration_inputs)            # only for static NVFP4
    F.apply(model, "nvfp4", act_amax=amax)                       # or "mxfp4", rotation="hadamard"
    ...
    F.restore(model)
"""
from __future__ import annotations

import math
import zlib

import torch

torch.backends.cuda.matmul.allow_tf32 = False                     # exact FP32 products

GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])     # E2M1 magnitudes
MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])       # midpoints between them
TIE_UP = torch.tensor([0.75, 1.75, 3.5])                         # midpoints whose even neighbour is the upper one


def e2m1(x: torch.Tensor, tie: str = "even") -> torch.Tensor:
    """Round to the nearest E2M1 value (magnitude at most 6)."""
    a = x.abs().clamp(max=6.0)
    idx = torch.bucketize(a, MID.to(x.device))                   # a == MID[i] -> lower neighbour
    if tie == "even":
        idx = idx + torch.isin(a, TIE_UP.to(x.device)).to(idx.dtype)
    elif tie != "down":
        raise ValueError(tie)
    return GRID.to(x.device)[idx] * x.sign()


def nvfp4(t: torch.Tensor, sg: torch.Tensor | None = None, tie: str = "even"):
    """t (..., K) FP32, K % 16 == 0 -> (BF16 values x block scale, FP32 tensor scale)."""
    if sg is None:
        sg = (t.abs().amax() / (448.0 * 6.0)).clamp_min(1e-12)
    sh = t.shape
    b = t.reshape(*sh[:-1], sh[-1] // 16, 16)
    sb = (b.abs().amax(-1, keepdim=True) / 6.0 / sg).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    x = (b / (sb * sg).clamp_min(1e-30)).clamp(-6, 6)
    v = torch.where(sb == 0, torch.zeros_like(x), e2m1(x, tie) * sb)
    return v.reshape(sh).to(torch.bfloat16), sg


def mxfp4(t: torch.Tensor, tie: str = "even"):
    """t (..., K) FP32, K % 32 == 0 -> (BF16 values x power-of-two block scale, scale 1)."""
    sh = t.shape
    b = t.reshape(*sh[:-1], sh[-1] // 32, 32)
    amax = b.abs().amax(-1, keepdim=True)
    scale = torch.exp2((torch.floor(torch.log2(amax.clamp_min(2.0 ** -126))) - 2).clamp(-127, 127))
    v = torch.where(amax == 0, torch.zeros_like(b), e2m1(b / scale, tie) * scale)
    return v.reshape(sh).to(torch.bfloat16), torch.tensor(1.0, device=t.device)


def matmul_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a (..., K) BF16 @ b (O, K)ᵀ BF16, accumulated and returned in FP32."""
    sh = a.shape
    y = torch.mm(a.reshape(-1, sh[-1]).float(), b.float().t())
    return y.reshape(*sh[:-1], b.shape[0])


_H: dict = {}


def hadamard(n: int, device) -> torch.Tensor:
    if (n, device) not in _H:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[(n, device)] = (h / math.sqrt(n)).float().to(device)
    return _H[(n, device)]


def rotate(t: torch.Tensor, blk: int, signs: torch.Tensor) -> torch.Tensor:
    t = t * signs
    sh = t.shape
    return (t.reshape(*sh[:-1], sh[-1] // blk, blk) @ hadamard(blk, t.device)).reshape(sh)


def layer_signs(name: str, k: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(f"{seed}|{name}".encode()))
    return (torch.randint(0, 2, (k,), generator=g) * 2 - 1).float().to(device)


def linears(model: torch.nn.Module):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")]


def restore(model: torch.nn.Module) -> None:
    for _, m in linears(model):
        if "forward" in m.__dict__:
            del m.forward


@torch.no_grad()
def calibrate(model: torch.nn.Module, run_fn, rotation: str = "none", seed: int = 0) -> dict:
    """Run run_fn() on the unquantized model; return {layer: max |input|} (after rotation, if any)."""
    restore(model)
    amax: dict = {}
    for n, m in linears(model):
        k = m.weight.shape[1]
        blk, s = (k & -k, layer_signs(n, k, seed, m.weight.device)) if rotation == "hadamard" else (None, None)
        orig = m.forward

        def fwd(x, n=n, orig=orig, blk=blk, s=s):
            xf = x.float()
            xf = rotate(xf, blk, s) if blk else xf
            amax[n] = max(amax.get(n, 0.0), float(xf.abs().amax()))
            return orig(x)
        m.forward = fwd
    run_fn()
    restore(model)
    return amax


@torch.no_grad()
def apply(model: torch.nn.Module, fmt: str, rotation: str = "none", act_amax: dict | None = None,
          seed: int = 0, tie: str = "even") -> None:
    """fmt: 'nvfp4' or 'mxfp4'. act_amax (from calibrate) gives NVFP4 a static activation tensor scale."""
    restore(model)
    for n, m in linears(model):
        k = m.weight.shape[1]
        assert k % 16 == 0, (n, k)
        blk, s = (k & -k, layer_signs(n, k, seed, m.weight.device)) if rotation == "hadamard" else (None, None)
        w = m.weight.float()
        w = rotate(w, blk, s) if blk else w
        pad = (-k) % 32 if fmt == "mxfp4" else 0
        if pad:
            w = torch.nn.functional.pad(w, (0, pad))
        if fmt == "nvfp4":
            wq, sw = nvfp4(w, tie=tie)
            sgx = None
            if act_amax is not None:
                sgx = torch.tensor(max(act_amax[n], 1e-30) / (448.0 * 6.0), device=w.device).clamp_min(1e-12)
            quant_x = lambda xf, sgx=sgx: nvfp4(xf, sgx, tie)
        elif fmt == "mxfp4":
            wq, sw = mxfp4(w, tie)
            quant_x = lambda xf: mxfp4(xf, tie)
        else:
            raise ValueError(fmt)
        bias = m.bias

        def fwd(x, wq=wq, sw=sw, blk=blk, s=s, bias=bias, quant_x=quant_x, pad=pad):
            xf = x.float()
            xf = rotate(xf, blk, s) if blk else xf
            if pad:
                xf = torch.nn.functional.pad(xf, (0, pad))
            xq, sx = quant_x(xf)
            y = matmul_fp32(xq, wq) * (sx * sw)
            if bias is not None:
                y = y + bias.float()
            return y.to(x.dtype)
        m.forward = fwd
