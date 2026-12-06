"""E8 weight-only quantization by simulation: each nn.Linear weight is rounded to the
target format and written back in its original dtype (activations untouched).
Formats: fp8 (E4M3, per-output-channel absmax), nvfp4 (E2M1, 16-blocks along the input,
E4M3 block scales, FP32 tensor scale), int4 (symmetric RTN, 128-groups, BF16 scales)."""
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def _blocks(w, g):
    o, i = w.shape; pad = (-i) % g
    if pad: w = torch.nn.functional.pad(w, (0, pad))
    return w.view(o, -1, g), i

def q_fp8(w):
    s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.0
    return (w / s).to(torch.float8_e4m3fn).float() * s

def q_nvfp4(w):
    sg = (w.abs().max() / (448.0 * 6.0)).clamp_min(1e-12)
    b, i = _blocks(w, 16)
    sb = (b.abs().amax(-1, keepdim=True) / 6.0 / sg).to(torch.float8_e4m3fn).float() * sg
    x = (b / sb.clamp_min(1e-30)).clamp(-6, 6)
    grid = E2M1.to(w.device)
    idx = (x.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    q = grid[idx] * x.sign() * sb
    q = torch.where(sb == 0, torch.zeros_like(q), q)
    return q.view(w.shape[0], -1)[:, :i]

def q_int4(w):
    b, i = _blocks(w, 128)
    s = (b.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-12).to(torch.bfloat16).float()
    return ((b / s).round().clamp(-8, 7) * s).view(w.shape[0], -1)[:, :i]

QUANT = {"fp8": q_fp8, "nvfp4": q_nvfp4, "int4": q_int4}
# storage bytes per weight (values + scales)
def nbytes(fmt, o, i, orig_bytes):
    n = o * i
    if fmt == "bf16": return n * orig_bytes
    if fmt == "fp8": return n + o * 4
    if fmt == "nvfp4": return n // 2 + o * -(-i // 16) + 4
    if fmt == "int4": return n // 2 + o * -(-i // 128) * 2
    raise ValueError(fmt)

def linears(model):
    # lm_head layers are excluded: PaliGemma's is tied to the token-embedding table (kept BF16 by the
    # pre-registration) and the action expert's is unused at inference.
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")]

@torch.no_grad()
def apply(model, plan):
    """plan: dict layer name -> format ('bf16' leaves it). Returns per-layer report."""
    rep = []
    for n, m in linears(model):
        fmt = plan.get(n, "bf16"); w = m.weight
        if fmt != "bf16":
            w.copy_(QUANT[fmt](w.float()).to(w.dtype))
        rep.append({"layer": n, "fmt": fmt, "shape": list(w.shape), "dtype": str(w.dtype),
                    "bytes": nbytes(fmt, *w.shape, w.element_size())})
    return rep
