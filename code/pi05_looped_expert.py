"""Looped and pruned action experts for π0.5, distilled from the shipped expert with the VLM frozen.
Used in "Shrinking π0.5's action expert".

Students. The 18 expert layers keep their own adaptive RMS norms, so each pass stays conditioned on the flow time
and keeps its place in the stack; pass i still reads VLM layer i's prefix key-value cache.
  looped        3 shared blocks cycled 6 times (layer i uses block i % 3). Each block's q/k/v/o/gate/up/down
                weights start as the average of the 6 original layers it replaces. Per-pass LoRA of rank 64 on
                q/k/v/o (B zero-initialised, scale 1).
  pruned        original layers 5, 11 and 17 only. They keep their layer index, so they read VLM layers 5, 11 and
                17's cache. All their weights are trainable.
  loop{B}_r{R}  the general looped form: B shared blocks, per-pass LoRA of rank R (R = 0: strict sharing).
                "looped" is loop3_r64. Suffix _sn ties each block's two adaptive norms across its passes (their
                parameters averaged over the block's members).
  full          no change (for the checks; trains every expert weight).
Frozen in every student: the VLM, the action/time/state projections and the expert's final norm. Trainable: the
expert's linears (FP32 master weights, run in BF16, shared where the student shares them), LoRA, and the
per-layer adaptive-norm projections.

Loss per sample: ||v_s - v_t||^2 + lam * ||v_s - (noise - actions)||^2, where v_t is the shipped expert's velocity
at the same (x_t, t). K time samples per prefix: the VLM prefix and its cache are computed once per batch, without
gradients, and serve K velocity targets.

Modes:
  check  exactness checks on a training batch of 4 (exit 2 on failure), then parameter counts per student:
           G1 the 'full' student, built through the same wrapper, equals the shipped expert (max abs 0);
           G2 the cached-prefix velocity equals openpi's PI0Pytorch.denoise_step (max abs 0);
           G3 two calls on the same cache agree (the cache is not mutated);
           G4 the _sn student has exactly 6 distinct norm modules (3 blocks x 2 norms).
  time   100 optimizer steps per student: median seconds per step (steps 20-100), peak CUDA memory.
  train  STEPS steps per student; saves the trainable state every 2,000 steps and at the end, plus the loss log.
  serve  openpi's websocket policy server with the expert replaced by a trained student (strict load), and noise
         drawn as a deterministic function of each observation (obs_noise), so every expert sees the same noise
         for the same observation.

Settings used in the post: batch 32, K 4, lam 0.1, AdamW at 5e-5 (weight decay 1e-10), gradient clip 1.0,
5,000 steps; both students trained in one process ("looped,pruned"), so they draw consecutive batches from one
shuffled data stream. Torch seed 0 and openpi's data seed (42). TRAIN_SEED=k replaces the data seed and sets
torch's and numpy's seeds to k after the policy is loaded (the second-seed students used TRAIN_SEED=1).

Requirements: openpi (https://github.com/Physical-Intelligence/openpi), tested at commit 15a9616 with its PyTorch
setup (the patched transformers files from models_pytorch/transformers_replace installed), plus four small
compatibility edits for our environment that do not change the computation: lerobot's newer import path
(lerobot.datasets.lerobot_dataset) in training/data_loader.py; strict=False in BaseModelConfig.load_pytorch;
an explicit head count in GemmaAttention's output reshape; and a GemmaRMSNorm.extra_repr that tolerates a missing
weight. The pi05_libero checkpoint converted to PyTorch with openpi's examples/convert_jax_model_to_pytorch.py, and
the public physical-intelligence/libero dataset in the LeRobot cache. Run with TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0.

    python pi05_looped_expert.py check  --checkpoint CKPT --out DIR
    python pi05_looped_expert.py time   --checkpoint CKPT --out DIR --students looped,pruned
    python pi05_looped_expert.py train  --checkpoint CKPT --out DIR --students looped,pruned --steps 5000
    python pi05_looped_expert.py serve  --checkpoint CKPT --out DIR --students looped --weights DIR/looped-final.pt

Parts of prefix_cache follow PI0Pytorch.sample_actions in openpi (Apache License 2.0); see THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import statistics
import sys
import time
import zlib

import jax
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from openpi.models_pytorch import pi0_pytorch as P0
from openpi.policies import policy_config
from openpi.training import config as _config
from openpi.training import data_loader as _data

torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_tf32 = False

SEED = int(os.environ["TRAIN_SEED"]) if os.environ.get("TRAIN_SEED") else None
PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
LORA_ON = PROJ[:4]
ALIASES = {"looped": "loop3_r64"}
PRUNED = {"pruned": [5, 11, 17]}


def getm(root, path):
    for p in path.split("."):
        root = getattr(root, p)
    return root


def setm(root, path, mod):
    *a, b = path.split(".")
    for p in a:
        root = getattr(root, p)
    setattr(root, b, mod)


class SharedLinear(nn.Module):
    """y = x Wᵀ (+ x Aᵀ Bᵀ). W is an FP32 Parameter that may be shared across layers; computed in x's dtype."""

    def __init__(self, w: nn.Parameter, rank=0):
        super().__init__()
        self.w = w
        out_f, in_f = w.shape
        self.A = nn.Parameter(torch.randn(rank, in_f, device=w.device) / in_f ** 0.5) if rank else None
        self.B = nn.Parameter(torch.zeros(out_f, rank, device=w.device)) if rank else None

    @property
    def weight(self):
        # openpi's Gemma casts the hidden states to BF16 only if layer 0's q_proj.weight is BF16.
        return self.w.detach().to(torch.bfloat16)

    def forward(self, x):
        y = F.linear(x, self.w.to(x.dtype))
        if self.A is not None:
            y = y + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y


def build_student(model, student):
    """Returns (student expert module, list of trainable params, info). The shipped expert stays in the model."""
    variant = ALIASES.get(student, student)
    st = copy.deepcopy(model.paligemma_with_expert.gemma_expert)
    for p in st.parameters():
        p.requires_grad_(False)
    layers = st.model.layers
    L = len(layers)
    info = {"student": student}
    if variant == "full":
        for i in range(L):
            for path in PROJ:
                setm(layers[i], path, SharedLinear(nn.Parameter(getm(layers[i], path).weight.detach().float().clone())))
    elif variant.startswith("loop"):
        nb = int(variant[4:].split("_")[0])
        rank = int(variant.split("_r")[1].split("_")[0]) if "_r" in variant else 0
        assert L % nb == 0
        for b in range(nb):
            members = [i for i in range(L) if i % nb == b]
            for path in PROJ:
                w = nn.Parameter(torch.stack([getm(layers[i], path).weight.detach().float() for i in members]).mean(0))
                for i in members:
                    setm(layers[i], path, SharedLinear(w, rank if path in LORA_ON else 0))
        if variant.endswith("_sn"):
            for b in range(nb):
                members = [i for i in range(L) if i % nb == b]
                for nm in ("input_layernorm", "post_attention_layernorm"):
                    shared = copy.deepcopy(getattr(layers[members[0]], nm))
                    with torch.no_grad():
                        for (k, p), *rest in zip(shared.named_parameters(),
                                                 *[getattr(layers[i], nm).parameters() for i in members]):
                            p.copy_(torch.stack([q.float() for q in rest]).mean(0).to(p.dtype))
                    for i in members:
                        setattr(layers[i], nm, shared)
        info.update(blocks=nb, lora_rank=rank, shared_norms=variant.endswith("_sn"))
    elif variant in PRUNED:
        keep = PRUNED[variant]
        st.model.layers = nn.ModuleList([layers[i] for i in keep])
        st.model.config.num_hidden_layers = len(keep)
        for layer in st.model.layers:
            for path in PROJ:
                setm(layer, path, SharedLinear(nn.Parameter(getm(layer, path).weight.detach().float().clone())))
        info.update(kept_layers=keep, layer_idx=[layer.self_attn.layer_idx for layer in st.model.layers])
    else:
        raise ValueError(student)
    for layer in st.model.layers:
        for m in layer.modules():
            if isinstance(m, SharedLinear):
                for p in m.parameters():
                    p.requires_grad_(True)
        for p in list(layer.input_layernorm.parameters()) + list(layer.post_attention_layernorm.parameters()):
            p.requires_grad_(True)
    uniq = {id(p): p for p in st.parameters() if p.requires_grad}
    train = list(uniq.values())
    lin = {id(m.w): m.w for m in st.model.layers.modules() if isinstance(m, SharedLinear)}
    info["unique_linear_params"] = int(sum(p.numel() for p in lin.values()))
    info["lora_params"] = int(sum(m.A.numel() + m.B.numel() for m in st.model.layers.modules()
                                  if isinstance(m, SharedLinear) and m.A is not None))
    info["trainable_params"] = int(sum(p.numel() for p in train))
    return st, train, info


def swap_expert(model, expert):
    old = model.paligemma_with_expert.gemma_expert
    model.paligemma_with_expert.gemma_expert = expert
    return old


@torch.no_grad()
def prefix_cache(model, obs, train=True):
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(obs, train=train)
    pe, pm, pa = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    m4 = model._prepare_attention_masks_4d(P0.make_att_2d_masks(pm, pa))
    pos = torch.cumsum(pm, dim=1) - 1
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, kv = model.paligemma_with_expert.forward(attention_mask=m4, position_ids=pos, past_key_values=None,
                                                inputs_embeds=[pe, None], use_cache=True)
    return state, pm, kv


def velocity(model, expert, state, pm, kv, x_t, t):
    old = swap_expert(model, expert)
    try:
        return model.denoise_step(state, pm, kv, x_t, t)
    finally:
        swap_expert(model, old)


def load_policy(ckpt):
    torch.manual_seed(0)
    cfg = _config.get_config("pi05_libero")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    return cfg, policy_config.create_trained_policy(cfg, ckpt, pytorch_device="cuda")


def obs_noise(obs, shape):
    """Noise as a deterministic function of the observation (CRC32 of its images, state and prompt)."""
    h = zlib.crc32(np.ascontiguousarray(obs["observation/image"]).tobytes())
    h = zlib.crc32(np.ascontiguousarray(obs["observation/wrist_image"]).tobytes(), h)
    h = zlib.crc32(np.asarray(obs["observation/state"], dtype=np.float32).tobytes(), h)
    h = zlib.crc32(str(obs.get("prompt", "")).encode(), h)
    return np.random.default_rng(h).standard_normal(shape).astype(np.float32)


def loader(cfg, ckpt, batch):
    data = dataclasses.replace(cfg.data, assets=_config.AssetsConfig(assets_dir=f"{ckpt}/assets",
                                                                     asset_id="physical-intelligence/libero"))
    c = dataclasses.replace(cfg, data=data, batch_size=batch, num_workers=4)
    if SEED is not None:
        c = dataclasses.replace(c, seed=SEED)
    return _data.create_data_loader(c, framework="pytorch", shuffle=True)


def batches(ld):
    while True:
        for obs, act in ld:
            yield jax.tree.map(lambda x: x.to("cuda"), obs), act.to(torch.float32).to("cuda")


def step_loss(model, teacher, student, obs, act, K, lam):
    state, pm, kv = prefix_cache(model, obs)
    tot, parts = 0.0, {"distill": 0.0, "flow": 0.0}
    for _ in range(K):
        noise = model.sample_noise(act.shape, act.device)
        t = model.sample_time(act.shape[0], act.device)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * act
        with torch.no_grad():
            vt = velocity(model, teacher, state, pm, kv, x_t, t)
        vs = velocity(model, student, state, pm, kv, x_t, t)
        ld = F.mse_loss(vs, vt)
        lf = F.mse_loss(vs, noise - act)
        tot = tot + (ld + lam * lf) / K
        parts["distill"] += ld.item() / K
        parts["flow"] += lf.item() / K
    return tot, parts


def check(model, teacher, it, out, res):
    g = {}
    obs, act = next(it)
    st, _, info = build_student(model, "full")
    g["full_info"] = info
    state, pm, kv = prefix_cache(model, obs, train=False)
    noise = torch.randn_like(act)
    t = torch.full((act.shape[0],), 0.6, device="cuda")
    x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * act
    with torch.no_grad():
        v_ref = model.denoise_step(state, pm, kv, x_t, t)
        v_t = velocity(model, teacher, state, pm, kv, x_t, t)
        v_t2 = velocity(model, teacher, state, pm, kv, x_t, t)
        v_s = velocity(model, st, state, pm, kv, x_t, t)
    g["G2_cached_vs_denoise_step_max_abs"] = float((v_t - v_ref).abs().max())
    g["G3_repeat_max_abs"] = float((v_t2 - v_t).abs().max())
    g["G1_full_student_vs_teacher_max_abs"] = float((v_s - v_t).abs().max())
    del st
    torch.cuda.empty_cache()
    for v in ("loop3_r0", "loop3_r16", "looped", "pruned", "loop3_r0_sn"):
        st, _, info = build_student(model, v)
        info["distinct_norm_modules"] = len({id(getattr(layer, nm)) for layer in st.model.layers
                                             for nm in ("input_layernorm", "post_attention_layernorm")})
        with torch.no_grad():
            vs = velocity(model, st, state, pm, kv, x_t, t)
        info["init_distill_mse"] = float(F.mse_loss(vs, v_t))
        info["teacher_flow_mse"] = float(F.mse_loss(v_t, noise - act))
        g[v] = info
        del st
        torch.cuda.empty_cache()
    g["G4_sn_norm_modules"] = g["loop3_r0_sn"]["distinct_norm_modules"]
    g["pass"] = (g["G4_sn_norm_modules"] == 6 and g["G1_full_student_vs_teacher_max_abs"] == 0
                 and g["G2_cached_vs_denoise_step_max_abs"] == 0 and g["G3_repeat_max_abs"] == 0)
    res["gates"] = g
    print("gates", json.dumps(g), flush=True)
    json.dump(res, open(f"{out}/check.json", "w"), indent=1)
    sys.exit(0 if g["pass"] else 2)


def train(model, teacher, it, out, res, mode, students, steps, K, lam):
    for v in students:
        st, params, info = build_student(model, v)
        st.train()
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=1e-10)
        torch.cuda.reset_peak_memory_stats()
        times, log = [], []
        n = steps if mode == "train" else 100
        for s in range(n):
            torch.cuda.synchronize()
            t0 = time.time()
            obs, act = next(it)
            torch.cuda.synchronize()
            t1 = time.time()
            loss, parts = step_loss(model, teacher, st, obs, act, K, lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            torch.cuda.synchronize()
            t2 = time.time()
            times.append((t1 - t0, t2 - t1))
            log.append({"step": s, "loss": float(loss), **parts, "grad_norm": gn})
            if s % 10 == 0:
                print(v, s, log[-1], f"data {t1 - t0:.2f}s compute {t2 - t1:.2f}s", flush=True)
            if mode == "train" and (s + 1) % 2000 == 0:
                torch.save({k: p.detach().cpu() for k, p in st.state_dict().items()}, f"{out}/{v}-step{s + 1}.pt")
        info.update(seconds_per_step_median=statistics.median(a + b for a, b in times[20:]) if len(times) > 20 else None,
                    data_seconds_median=statistics.median(a for a, _ in times[20:]) if len(times) > 20 else None,
                    peak_cuda_gb=torch.cuda.max_memory_allocated() / 1e9,
                    loss_first10=float(np.mean([entry["loss"] for entry in log[:10]])),
                    loss_last10=float(np.mean([entry["loss"] for entry in log[-10:]])))
        res[v] = info
        res[v + "_log"] = log
        print(v, info, flush=True)
        json.dump(res, open(f"{out}/{mode}.json", "w"), indent=1)
        if mode == "train":
            torch.save({k: p.detach().cpu() for k, p in st.state_dict().items()}, f"{out}/{v}-final.pt")
        del st, opt, params
        torch.cuda.empty_cache()


def serve(cfg, policy, student, weights, out, port):
    from openpi.serving import websocket_policy_server

    model = policy._model
    st, _, info = build_student(model, student)
    st.load_state_dict(torch.load(weights, map_location="cuda"), strict=True)
    st.eval()
    for p in st.parameters():
        p.requires_grad_(False)
    swap_expert(model, st)
    wd = hashlib.sha256(open(weights, "rb").read()).hexdigest()[:16]
    json.dump({"student": student, "weights": os.path.basename(weights), "weights_sha256_16": wd, "info": info},
              open(f"{out}/student-report.json", "w"), indent=1)
    print(f"student {student} loaded, weights sha {wd}", flush=True)
    H, A = cfg.model.action_horizon, cfg.model.action_dim

    class Seeded:
        def __init__(self, p):
            self.p, self.k = p, 0

        metadata = property(lambda s: s.p.metadata)

        def infer(self, obs):
            res = self.p.infer(obs, noise=obs_noise(obs, (H, A)))
            if self.k == 0:
                print("first action chunk sha256",
                      hashlib.sha256(np.asarray(res["actions"], dtype=np.float32).tobytes()).hexdigest()[:16],
                      flush=True)
            self.k += 1
            return res

        def reset(self):
            pass

    websocket_policy_server.WebsocketPolicyServer(policy=Seeded(policy), host="0.0.0.0", port=port,
                                                  metadata=policy.metadata).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "time", "train", "serve"])
    ap.add_argument("--checkpoint", required=True, help="pi05_libero converted to PyTorch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--students", default="looped", help="comma-separated; serve takes one")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--weights", help="serve: a trained student's -final.pt")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "serve":
        cfg, policy = load_policy(a.checkpoint)
        serve(cfg, policy, a.students, a.weights, a.out, a.port)
        return
    # Order as in the runs behind the posts: seed, then load the policy. load_policy reseeds torch with 0; with
    # TRAIN_SEED set, torch and numpy are reseeded after it (as for the seed-1 students), without it they stay at 0.
    torch.manual_seed(0 if SEED is None else SEED)
    np.random.seed(0 if SEED is None else SEED)
    cfg, policy = load_policy(a.checkpoint)
    if SEED is not None:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
    model = policy._model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    teacher = model.paligemma_with_expert.gemma_expert
    it = batches(loader(cfg, a.checkpoint, a.batch if a.mode != "check" else 4))
    res = {"mode": a.mode, "students": a.students, "batch": a.batch, "K": a.K, "lam": a.lam}
    if a.mode == "check":
        check(model, teacher, it, a.out, res)
    train(model, teacher, it, a.out, res, a.mode, a.students.split(","), a.steps, a.K, a.lam)


if __name__ == "__main__":
    main()
