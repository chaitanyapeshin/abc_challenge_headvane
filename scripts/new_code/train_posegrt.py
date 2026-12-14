#!/usr/bin/env python
"""
train_posegrt.py — 9th ABC Challenge: PoseGRT, a GRT-inspired transformer for head-pose prediction.

    python train_posegrt.py --team MYTEAM --data data/headvane --smoke                     # quick check first
    python train_posegrt.py --team MYTEAM --data data/headvane --device cuda:0             # full run (40k steps)
    python train_posegrt.py ... --d-model 192 --enc-layers 6 --heads 6 --steps 80000 --out runs/posegrt_big

Design lessons taken from Huang et al. 2025, "Towards Foundational Models for Single-Chip Radar" (GRT):
  1. lossless input beats lossy summaries  → the encoder sees the full relative orientation path AND
     angular velocity / acceleration / speed / tilt (14 channels per 10 ms step), all heading-independent;
  2. transformers do not learn FFTs, and frequency (Doppler) was worth >10× data → explicit spectral tokens:
     a fixed Hann-windowed DFT of the angular velocity (constant matrices, exported as MatMul);
  3. patch along the informative axis → 50 ms time patches carrying all channels;
  4. Perceiver-IO decoder → the [OUT] token is tiled into 20 horizon queries (+ sinusoidal encodings) that
     cross-attend to the encoder; one query per predicted sample;
  5. pre-norm, GeLU, expansion 4, dropout 0.1, sinusoidal encodings normalised by axis length, warm-up;
  6. augmentations: speed scale (resample the motion faster/slower) and mirror (left↔right), applied to
     inputs and targets together;
  7. train long, keep the best validation checkpoint (EMA weights), stop early when validation stalls.
Loss: challenge metric at the 20th sample + aux × all horizons (dense supervision, as GRT's dense targets).

Same data cache, user-disjoint split, benchmark, TensorBoard, ONNX export and tested ZIP as the other trainers.
Output folder (default runs/posegrt) is picked up by compare_all.py.
"""
import argparse, copy, hashlib, json, math, os, random, shutil, subprocess, sys, textwrap, time, zipfile
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FS, DT = 100, 0.01
CONTEXT, HORIZON = 400, 20                       # challenge: 400 samples in, 20 out (200 ms)
DATASET = "chaitanyapeshin/headvane-boxrr23-preprocessed"


# ════════════════════════════════════ 1. data ════════════════════════════════════
VAL_FRACTION, TEST_FRACTION = 0.10, 0.10
SPLITS = ("train", "val", "test")


def split_of(user):
    """User-level split by a stable hash: every user goes to exactly one split.
    val = the same users as in the EDA notebook (h < 0.1)."""
    h = int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) / 16 ** 8
    return "val" if h < VAL_FRACTION else "test" if h < VAL_FRACTION + TEST_FRACTION else "train"


def find_segments(f):
    groups = []
    f.visititems(lambda n, o: groups.append(o) if isinstance(o, h5py.Group) and "quaternions" in o else None)
    return groups


def cut_file(job):
    """Random non-overlapping pieces from every segment of one file → [(user, split, (n, L, 4))]."""
    path, seed, train_len, caps = job
    rng, out = np.random.default_rng(seed), []
    try:
        with h5py.File(path, "r") as f:
            for g in find_segments(f):
                user = str(g.attrs.get("user_id", Path(path).parent.name))
                split = split_of(user)
                L = train_len if split == "train" else CONTEXT + HORIZON
                q = g["quaternions"][:].astype(np.float32)          # (N, 4) w,x,y,z
                n = len(q) // L
                if n == 0:
                    continue
                start = rng.integers(0, len(q) - n * L + 1)
                pieces = q[start:start + n * L].reshape(n, L, 4)
                out.append((user, split, pieces[rng.permutation(n)[:caps[split]]]))
    except Exception as e:
        print(f"  skip {path}: {e}", flush=True)
    return out


def build_cache(files, cache, train_len, caps, workers, seed):
    """One parallel pass over all files → train.bin / val.bin / test.bin + meta.json (reused if present)."""
    meta_path = cache / "meta.json"
    if meta_path.exists():
        print(f"using cache {cache}")
        return json.loads(meta_path.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    count = {s: {} for s in SPLITS}
    users, owner = {}, {s: [] for s in SPLITS}
    fh = {s: open(cache / f"{s}.bin", "wb") for s in SPLITS}
    order = random.Random(seed).sample(files, len(files))
    jobs = [(str(p), seed + i, train_len, caps) for i, p in enumerate(order)]
    t0 = time.time()
    ctx = mp.get_context("fork") if sys.platform != "win32" else mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(cut_file, jobs, chunksize=4), 1):
            for user, split, pieces in res:
                room = caps[split] - count[split].get(user, 0)
                if room <= 0:
                    continue
                take = np.ascontiguousarray(pieces[:room])
                fh[split].write(take.tobytes())
                count[split][user] = count[split].get(user, 0) + len(take)
                owner[split] += [users.setdefault(user, len(users))] * len(take)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i:,}/{len(jobs):,} files ({time.time() - t0:.0f}s) | " +
                      " | ".join(f"{s} {len(owner[s]):,}" for s in SPLITS), flush=True)
    for f in fh.values():
        f.close()
    meta = {"train_len": train_len, "users": list(users)}
    for s in SPLITS:
        meta[f"n_{s}"], meta[f"{s}_users"] = len(owner[s]), len(count[s])
        meta[f"owner_{s}"] = owner[s]
    assert not (set(count["train"]) & set(count["val"]) or set(count["train"]) & set(count["test"])
                or set(count["val"]) & set(count["test"])), "user overlap between splits"
    meta_path.write_text(json.dumps(meta))
    return meta


def find_root(base):
    for pattern in ["users", "*/users", "*/*/users", "*/*/*/users", "*/*/*/*/users", "*/*/*/*/*/users"]:
        hit = next(Path(base).glob(pattern), None)
        if hit is not None and hit.is_dir():
            return hit.parent
    return None


def connect(args):
    if args.data:
        root = find_root(args.data)
        assert root, f"no users/ folder under {args.data}"
        return root
    if Path("/kaggle/input").exists() and (root := find_root("/kaggle/input")):
        return root
    if Path(args.download_dir).exists() and (root := find_root(args.download_dir)):
        return root
    import kagglehub
    try:
        kagglehub.whoami()
    except Exception:
        kagglehub.login()
    Path(args.download_dir).mkdir(parents=True, exist_ok=True)
    print("downloading the corpus (~26 GB, first run only) …", flush=True)
    try:
        path = kagglehub.dataset_download(DATASET, output_dir=args.download_dir)
    except TypeError:
        path = kagglehub.dataset_download(DATASET)
    root = find_root(path)
    assert root, f"no users/ folder under {path}"
    return root


# ════════════════════════════════════ 2. quaternions & metric ════════════════════════════════════
def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                        aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], -1)


def qconj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def small_log(dq):
    """Rotation vector of a small rotation (sign-safe)."""
    return 2 * dq[..., :1] * dq[..., 1:]


def qexp(phi):
    """Quaternion of rotation vector phi, 4th-order polynomial (0.0014° error at 60°)."""
    a = (phi * phi).sum(-1, keepdim=True)
    return torch.cat([1 - a / 8 + a * a / 384, phi * (0.5 - a / 48 + a * a / 3840)], -1)


def angular_velocity(q_prev, q_now):
    return small_log(qmul(qconj(q_prev), q_now)) * FS                 # rad/s, head frame


def loss_angle_deg(q_pred, q_true):
    """Same value as the challenge metric, written with atan2 so the gradient is finite at 0."""
    rel = qmul(qconj(q_pred), q_true)
    v = torch.sqrt((rel[..., 1:] ** 2).sum(-1) + 1e-12)
    return torch.rad2deg(2 * torch.atan2(v, rel[..., 0].abs()))


@torch.no_grad()
def challenge_error(q_pred, q_true):
    """OFFICIAL metric: θ = 2·acos(|q̂·q|) in degrees, both unit-normalised."""
    q_pred = q_pred / q_pred.norm(dim=-1, keepdim=True)
    q_true = q_true / q_true.norm(dim=-1, keepdim=True)
    return torch.rad2deg(2 * torch.acos((q_pred * q_true).sum(-1).abs().clamp(max=1.0)))


# ════════════════════════════════════ 3. models ════════════════════════════════════
@torch.no_grad()
def damped_cv(ctx, beta=1.0, k=1):
    """Baselines: beta=1,k=1 → constant velocity. Returns (B, 20, 4)."""
    q, w = ctx[:, -1], angular_velocity(ctx[:, -1 - k], ctx[:, -1]) / k
    out = []
    for _ in range(HORIZON):
        w = w * beta
        q = qmul(q, qexp(w * DT)); out.append(q)
    return torch.stack(out, 1)


def last_observation(ctx):
    return ctx[:, -1:].expand(-1, HORIZON, -1).clone()


VEL_SCALE = 1 / 3.0        # rad/s → network units (typical head speed 0.5–3 rad/s)
FEATURE_SETS = {"motion": 6, "raw": 4, "relative": 4}
FEATURE_TEXT = {
    "motion": "per-step features that do not depend on the player's heading: head-frame angular velocity (from "
              "consecutive quaternions) and the world 'up' direction seen from the head",
    "raw": "the raw orientation quaternions (w, x, y, z) as recorded, without any transformation",
    "relative": "every orientation expressed relative to the newest one, q_newest⁻¹ ⊗ q_t (sign-canonical, w ≥ 0)",
}


def motion_features(seq):
    """(B, L, 4) → (B, L-1, 6): head-frame angular velocity (scaled) + world 'up' (+Y) seen from the head.
    Both are independent of where the player happens to face (yaw), so the network cannot overfit to it."""
    w = angular_velocity(seq[:, :-1], seq[:, 1:]) * VEL_SCALE
    q = seq[:, 1:]
    up_world = torch.zeros_like(q); up_world[..., 2] = 1.0                  # pure quaternion (0, 0, 1, 0)
    up_head = qmul(qmul(qconj(q), up_world), q)[..., 1:]
    return torch.cat([w, up_head], -1)


def input_features(seq, kind):
    """The encoder input, (B, L, 4) → (B, L-1, F). All variants drop the oldest sample so lengths match.
      motion   : ω (3) + tilt (3)                       — heading-independent (default)
      raw      : the quaternions themselves (4)          — ablation: no feature engineering
      relative : q_newest⁻¹ ⊗ q_t, sign so that w ≥ 0 (4) — heading-independent, keeps the path shape"""
    if kind == "motion":
        return motion_features(seq)
    if kind == "raw":
        return seq[:, 1:]
    if kind == "relative":
        rel = qmul(qconj(seq[:, -1:]).expand_as(seq[:, 1:]), seq[:, 1:])
        return rel * torch.where(rel[..., :1] < 0, -1.0, 1.0)
    raise ValueError(kind)


class Forecaster(nn.Module):
    """Shared input/output for every sequence model.
    in : the last `context` orientations → per-step motion features
    out: 20 cumulative rotation vectors relative to the last orientation,
         = (learned per-horizon gain × last angular velocity) + network correction,
         so training starts from a sensible constant-velocity-like forecast."""
    def __init__(self, context, d, features="motion"):
        super().__init__()
        self.context, self.features, self.n_feat = context, features, FEATURE_SETS[features]
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, HORIZON * 3))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.cv_gain = nn.Parameter(torch.arange(1, HORIZON + 1).float() * DT * 0.7)

    def forward(self, seq):
        seq = seq[:, -self.context:]
        z = self.encode(input_features(seq, self.features))                   # (B, d): summary of the motion
        w_last = angular_velocity(seq[:, -2], seq[:, -1])
        rot = self.cv_gain[None, :, None] * w_last[:, None] + 0.1 * self.head(z).view(-1, HORIZON, 3)
        q_last = seq[:, -1:].expand(-1, HORIZON, -1)
        pred = qmul(q_last, qexp(rot))
        return pred / pred.norm(dim=-1, keepdim=True)                         # (B, 20, 4)


# ─────────────────────────── PoseGRT: a GRT-style transformer for head orientation ───────────────────────────
def sinusoidal_table(n, d):
    """Fixed sinusoidal positions for n positions, normalised by n (as in GRT, App. B.1), shape (n, d)."""
    pos = torch.arange(n).float()[:, None] / max(n, 1)
    i = torch.arange(d // 2).float()[None]
    ang = pos * (2 * math.pi) * torch.exp(math.log(max(n, 2)) * i / max(d // 2 - 1, 1))
    return torch.cat([torch.sin(ang), torch.cos(ang)], -1)


class MHA(nn.Module):
    """Multi-head attention written with MatMul + Softmax only (clean ONNX export)."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, ctx):
        B, T, D = x.shape; S = ctx.shape[1]; dh = D // self.h
        q = self.q(x).reshape(B, T, self.h, dh).transpose(1, 2)
        k, v = self.kv(ctx).reshape(B, S, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        a = torch.softmax((q @ k.transpose(-1, -2)) * dh ** -0.5, dim=-1)
        return self.o((a @ v).transpose(1, 2).reshape(B, T, D))


def ffn(d, mult, dropout):
    return nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(mult * d, d))


class EncoderBlock(nn.Module):
    """Pre-norm self-attention block (GRT: pre-norm, GeLU, expansion 4, dropout 0.1)."""
    def __init__(self, d, heads, mult=4, dropout=0.1):
        super().__init__()
        self.n1, self.n2, self.attn, self.ff = nn.LayerNorm(d), nn.LayerNorm(d), MHA(d, heads), ffn(d, mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderBlock(nn.Module):
    """Pre-norm decoder block: self-attention among the 20 horizon queries, cross-attention to the encoder."""
    def __init__(self, d, heads, mult=4, dropout=0.1):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn, self.cross, self.ff = MHA(d, heads), MHA(d, heads), ffn(d, mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h))
        x = x + self.drop(self.cross(self.n2(x), memory))
        return x + self.drop(self.ff(self.n3(x)))


class PoseGRT(nn.Module):
    """Head-pose transformer following the design lessons of GRT (Huang et al. 2025, "Towards Foundational Models
    for Single-Chip Radar"):
      • keep information lossless — the encoder sees the full orientation path (relative quaternions) AND its
        derivatives, not a lossy summary;
      • give the transformer the frequency domain explicitly — GRT found transformers cannot learn FFTs, and
        Doppler (frequency) was worth >10× data; here a fixed DFT of the angular velocity becomes spectral tokens;
      • patch along the most informative axis — time patches carry all channels (like range-Doppler patching);
      • Perceiver-IO-style decoder — an [OUT] token is tiled into 20 horizon queries with positional encodings,
        which cross-attend to the encoder: one query per predicted sample;
      • pre-norm, GeLU, expansion 4, dropout 0.1, sinusoidal encodings normalised by axis length.
    Output: 20 cumulative rotation vectors relative to the newest orientation, added to a learned
    constant-velocity prior, composed onto the newest quaternion."""
    NAME = "PoseGRT"
    N_STEP = 14                       # per-step channels: relative quaternion 4, ω 3, tilt 3, Δω 3, |ω| 1

    def __init__(self, context, d=128, heads=4, enc_layers=4, dec_layers=2, patch=5, n_fft=64, dropout=0.1):
        super().__init__()
        self.context, self.patch = context, patch
        L = context - 1
        self.n_tok = L // patch
        self.n_fft = min(n_fft, L)
        self.n_bins = self.n_fft // 2 + 1
        # time tokens
        self.step_norm = nn.LayerNorm(self.N_STEP)
        self.patch_embed = nn.Conv1d(self.N_STEP, d, kernel_size=patch, stride=patch)
        # spectral tokens: Hann-windowed DFT of the angular velocity (constant matrices → MatMul in ONNX)
        t = torch.arange(self.n_fft).float()
        f = torch.arange(self.n_bins).float()
        hann = 0.5 - 0.5 * torch.cos(2 * math.pi * t / max(self.n_fft - 1, 1))
        ang = 2 * math.pi * t[:, None] * f[None] / self.n_fft
        self.register_buffer("dft_cos", (hann[:, None] * torch.cos(ang)) / self.n_fft)
        self.register_buffer("dft_sin", (hann[:, None] * -torch.sin(ang)) / self.n_fft)
        self.spec_norm = nn.LayerNorm(9)
        self.spec_embed = nn.Linear(9, d)
        # positions + token types
        self.register_buffer("pos_time", sinusoidal_table(self.n_tok, d))
        self.register_buffer("pos_freq", sinusoidal_table(self.n_bins, d))
        self.register_buffer("pos_horizon", sinusoidal_table(HORIZON, d))
        self.type_emb = nn.Parameter(torch.zeros(3, d))            # time / frequency / [OUT]
        self.horizon_emb = nn.Parameter(torch.zeros(HORIZON, d))
        self.out_embed = nn.Linear(self.N_STEP, d)                  # [OUT] token starts from the newest step
        self.encoder = nn.ModuleList([EncoderBlock(d, heads, dropout=dropout) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.decoder = nn.ModuleList([DecoderBlock(d, heads, dropout=dropout) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.cv_gain = nn.Parameter(torch.arange(1, HORIZON + 1).float() * DT * 0.7)

    def step_features(self, seq):
        """(B, C, 4) → (B, C-1, 14): lossless relative path + derivatives, all independent of heading."""
        q = seq[:, 1:]
        rel = qmul(qconj(seq[:, -1:]).expand_as(q), q)
        rel = rel * torch.where(rel[..., :1] < 0, -1.0, 1.0)
        w = angular_velocity(seq[:, :-1], q) * VEL_SCALE
        up = torch.zeros_like(q); up[..., 2] = 1.0
        tilt = qmul(qmul(qconj(q), up), q)[..., 1:]
        dw = torch.cat([torch.zeros_like(w[:, :1]), w[:, 1:] - w[:, :-1]], 1) * 10.0
        speed = torch.sqrt((w * w).sum(-1, keepdim=True) + 1e-8)
        return torch.cat([rel, w, tilt, dw, speed], -1), w

    def forward(self, seq):
        seq = seq[:, -self.context:]
        f, w = self.step_features(seq)
        f = self.step_norm(f)
        B = f.shape[0]
        # time tokens (newest full patches)
        fp = f[:, f.shape[1] - self.n_tok * self.patch:]
        tok_t = self.patch_embed(fp.transpose(1, 2)).transpose(1, 2) + self.pos_time + self.type_emb[0]
        # spectral tokens from the last n_fft angular velocities
        wf = w[:, -self.n_fft:].transpose(1, 2)                                    # (B, 3, n_fft)
        re, im = wf @ self.dft_cos, wf @ self.dft_sin                              # (B, 3, bins)
        mag = torch.sqrt(re * re + im * im + 1e-12)
        spec = torch.cat([re, im, mag], 1).transpose(1, 2) * 10.0                  # (B, bins, 9)
        tok_f = self.spec_embed(self.spec_norm(spec)) + self.pos_freq + self.type_emb[1]
        # [OUT] token
        tok_o = self.out_embed(f[:, -1:]) + self.type_emb[2]
        x = torch.cat([tok_t, tok_f, tok_o], 1)
        for blk in self.encoder:
            x = blk(x)
        memory = self.enc_norm(x)
        # Perceiver-IO-style decoding: tile [OUT] into one query per future sample
        qry = memory[:, -1:].expand(B, HORIZON, -1) + self.pos_horizon + self.horizon_emb
        for blk in self.decoder:
            qry = blk(qry, memory)
        corr = self.head(self.dec_norm(qry))                                       # (B, 20, 3)
        w_last = angular_velocity(seq[:, -2], seq[:, -1])
        rot = self.cv_gain[None, :, None] * w_last[:, None] + 0.1 * corr
        pred = qmul(seq[:, -1:].expand(-1, HORIZON, -1), qexp(rot))
        return pred / pred.norm(dim=-1, keepdim=True)


MODELS = {"posegrt": PoseGRT}


def count_macs(model, context):
    """MACs of one prediction: all Linear/Conv layers (hooks) + attention products + DFT + quaternion maths."""
    total = [0]
    def lin(m, i, o): total[0] += m.in_features * m.out_features * (o.numel() // o.shape[-1])
    def conv(m, i, o): total[0] += (m.in_channels // m.groups) * m.out_channels * m.kernel_size[0] * o.shape[-1]
    hooks = [mod.register_forward_hook(lin if isinstance(mod, nn.Linear) else conv)
             for mod in model.modules() if isinstance(mod, (nn.Linear, nn.Conv1d))]
    with torch.no_grad():
        model(torch.tensor([[[1.0, 0, 0, 0]]]).expand(1, context, 4).clone())
    for h in hooks: h.remove()
    T, d = model.n_tok + model.n_bins + 1, model.dec_norm.normalized_shape[0]
    attn = len(model.encoder) * 2 * T * T * d + len(model.decoder) * 2 * (HORIZON * HORIZON + HORIZON * T) * d
    dft = 2 * 3 * model.n_fft * model.n_bins
    return total[0] + attn + dft + (context - 1) * 16 * 4 + HORIZON * 30


# ─────────────────────────── training-time augmentations (GRT App. B.2, adapted) ───────────────────────────
def augment(chunk, out_len, mirror_p=0.5, speed_range=(0.85, 1.15), gen=None):
    """chunk (B, L, 4) on any device → (B, out_len, 4) windows.
      • speed scale (GRT 'speed scale'): resample the motion s× faster/slower (s ~ U(speed_range)) by
        interpolating the quaternion path — the same window seen at a different head speed;
      • random crop: the window ends at a random position;
      • mirror (GRT 'azimuth flip'): reflect the motion left↔right, (w,x,y,z) → (w,x,−y,−z).
    Inputs and targets are transformed together, so labels stay correct."""
    B, L, _ = chunk.shape
    dev = chunk.device
    s = torch.empty(B, device=dev).uniform_(*speed_range, generator=gen) if speed_range else torch.ones(B, device=dev)
    s = torch.minimum(s, torch.full_like(s, (L - 1) / (out_len - 1)))
    lo = s * (out_len - 1)
    end = lo + torch.rand(B, device=dev, generator=gen) * ((L - 1) - lo)
    pos = end[:, None] - s[:, None] * torch.arange(out_len - 1, -1, -1, device=dev).float()[None]   # (B, out_len)
    pos = pos.clamp(0, L - 1 - 1e-4)
    i0 = pos.floor().long(); fr = (pos - i0.float())[..., None]
    a = torch.gather(chunk, 1, i0[..., None].expand(-1, -1, 4))
    b = torch.gather(chunk, 1, (i0 + 1)[..., None].expand(-1, -1, 4))
    b = b * torch.where((a * b).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    q = a * (1 - fr) + b * fr
    q = q / q.norm(dim=-1, keepdim=True)
    if mirror_p > 0:
        flip = torch.rand(B, device=dev, generator=gen) < mirror_p
        q = torch.where(flip[:, None, None], q * q.new_tensor([1.0, 1.0, -1.0, -1.0]), q)
    return q



# ════════════════════════════════════ 4. evaluation ════════════════════════════════════
@torch.no_grad()
def predict_windows(fn, windows, context, device, batch=4096):
    out = []
    for i in range(0, len(windows), batch):
        ctx = windows[i:i + batch, CONTEXT - context:CONTEXT].to(device)
        out.append(fn(ctx).cpu())
    return torch.cat(out)


def user_bootstrap(err_a, err_b, users, n=1000, seed=0):
    """95 % CI of mean(b) − mean(a), resampling whole users."""
    d = pd.Series((err_b - err_a).numpy()).groupby(users).agg(["sum", "count"])
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        diffs.append(s["sum"].sum() / s["count"].sum())
    return np.percentile(diffs, [2.5, 97.5])



# ════════════════════════════════════ 5. export & package ════════════════════════════════════
def export_onnx(module, inputs, path, input_names, output_names):
    kw = dict(input_names=input_names, output_names=output_names, opset_version=17)
    try:
        torch.onnx.export(module, inputs, str(path), dynamo=False, **kw)      # classic exporter
    except Exception as e:
        print(f"  classic ONNX exporter unavailable ({type(e).__name__}); using dynamo exporter", flush=True)
        torch.onnx.export(module, inputs, str(path), dynamo=True, **kw)


RUN_INFERENCE = '''\
"""run_inference.py — {team} head-pose prediction (9th ABC Challenge).

    python run_inference.py --model_dir . --input sample.npy --output pred.npy

Input  context: float32 [400, 4] unit quaternions, scalar-first (w, x, y, z), oldest first.
Output prediction: float32 [20, 4] unit quaternions (w, x, y, z) for the next 20 samples (10 ms apart).
The model is stateless: each call reads the last {k} context samples. No network access.
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def load_model(model_dir: str) -> object:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(Path(model_dir) / "model_fp32.onnx"), opts,
                                providers=["CPUExecutionProvider"])


def predict(model, context: np.ndarray) -> np.ndarray:
    ctx = np.asarray(context, dtype=np.float32)
    if ctx.shape != (400, 4):
        raise ValueError(f"context must be [400, 4], got {{ctx.shape}}")
    ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(ctx, axis=1, keepdims=True)
    ctx = np.where(norm > 1e-6, ctx / np.maximum(norm, 1e-6), np.array([1, 0, 0, 0], np.float32))
    pred = model.run(None, {{"context": ctx[None]}})[0][0]
    return pred.astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=".")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    np.save(a.output, predict(load_model(a.model_dir), np.load(a.input)))
'''


DESCRIPTIONS = {
    "PoseGRT": "GRT-style encoder–decoder transformer: 50 ms time-patch tokens of 14 lossless, heading-independent "
               "channels (relative orientation path, angular velocity, acceleration, speed, tilt), spectral tokens "
               "from a fixed DFT of the angular velocity, and an [OUT] token; a Perceiver-IO-style decoder tiles [OUT] "
               "into 20 horizon queries that cross-attend to the encoder.",
}


def write_package(args, out, model, k, metrics, eff, ops, cfg):
    name = model.NAME
    pkg = out / f"{args.team}_headpose"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    shutil.copy(out / "model_fp32.onnx", pkg / "model_fp32.onnx")
    (pkg / "run_inference.py").write_text(RUN_INFERENCE.format(team=args.team, k=k))
    import onnxruntime
    (pkg / "requirements.txt").write_text(f"numpy=={np.__version__}\nonnxruntime=={onnxruntime.__version__}\n")
    res = metrics["results"]["test"]
    main = res[cfg["main_name"]]
    rows = "\n".join(f"        | {n} | {res[n]['mean_200ms']:.3f} | {res[n]['median_200ms']:.3f} | {res[n]['p95_200ms']:.3f} |"
                     for n in ["constant velocity", "last observation", "damped CV"])
    (pkg / "model_card.md").write_text(textwrap.dedent(f"""\
        # Model card — {args.team}: {name} head-pose predictor

        **Task.** 400 past head orientations (unit quaternions, w,x,y,z, 100 Hz) → next 20 orientations (200 ms).

        ## Architecture
        Inputs: the last {k} orientations, as heading-independent time-patch tokens and spectral (DFT) tokens.
        Encoder: {DESCRIPTIONS[name]}
        Output: 20 rotation vectors relative to the last orientation = learned per-horizon multiple of the last
        angular velocity + network correction, composed onto the last orientation and unit-normalised.

        | item | value |
        |---|---|
        | trainable parameters | {eff['parameters']:,} |
        | MACs per prediction (one call, {k}-sample context) | {eff['macs_per_call']:,} |
        | context length used | {k} samples (the last {k} of the 400 provided) |
        | state tensors | none (stateless: every call reads the context window) |
        | quantisation / pruning / distillation | none (FP32) |

        File: `model_fp32.onnx` — input `context` [1, 400, 4] → output `prediction` [1, 20, 4].
        ONNX operators: {', '.join(ops)}.

        ## Training data and preprocessing
        BOXRR-23 (Nair et al., IEEE TVCG 2024), Beat Saber head tracking, filtered and cleaned by the team's
        preprocessing (challenge filters; unit quaternions; hemisphere-aligned; 100 Hz grid; gaps split, not
        interpolated). Users split 80/10/10 (train/val/test) by a hash of the user ID; no user appears in two splits.
        {metrics['data']['train_users']:,} training users ({metrics['data']['train_hours']:.0f} h, random crops),
        {metrics['data']['val_users']:,} validation users (checkpoint selection), {metrics['data']['test_users']:,}
        test users (reported once). Loss: mean geodesic error at the 20th predicted sample
        (+{cfg['aux']} × mean over all horizons). AdamW, one-cycle LR {cfg['lr']}, batch {cfg['batch']}, {cfg['steps']} steps.

        ## Test results (held-out test users, {metrics['data']['test_windows']:,} windows)
        | model | mean error @20th sample (°) | median (°) | p95 (°) |
        |---|---|---|---|
{rows}
        | **{name} (this model)** | **{main['mean_200ms']:.3f}** | {main['median_200ms']:.3f} | {main['p95_200ms']:.3f} |

        CPU latency (onnxruntime, 1 thread): {eff['onnx_ms_context_call']:.3f} ms per call.

        ## Known failure modes
        * Largest errors at motion onsets and abrupt reversals (see by_regime_test.csv): nothing in the past
          {k / FS:.1f} s announces a movement that has not started.
        * Trained and validated on Beat Saber only; other applications may move differently.
        * Assumes clean, uniformly sampled 100 Hz input; gaps or duplicated samples appear as sudden velocity changes.
        """))
    (pkg / "README.md").write_text(textwrap.dedent(f"""\
        # {args.team} — head-pose prediction (9th ABC Challenge)

        ```bash
        pip install -r requirements.txt
        python run_inference.py --model_dir . --input sample.npy --output pred.npy
        ```

        ```python
        from run_inference import load_model, predict
        model = load_model(".")
        prediction = predict(model, context)      # context float32 [400, 4] (w,x,y,z) → float32 [20, 4]
        ```

        `model_fp32.onnx` is the submitted {name} model (stateless). Details and metrics: `model_card.md`.
        """))
    np.save(pkg / "sample.npy", metrics.pop("_sample_context"))
    return pkg


def zip_package(out, pkg):
    zpath = out / f"{pkg.name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if p.name != "__pycache__" and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(out))
    return zpath


def resolve_device(name):
    """'auto' → first GPU if available, else CPU; otherwise validate 'cpu', 'cuda', 'cuda:N'."""
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit(f"--device {name}: CUDA is not available on this machine")
        idx = 0 if dev.index is None else dev.index
        if idx >= torch.cuda.device_count():
            sys.exit(f"--device {name}: only {torch.cuda.device_count()} GPU(s) visible (cuda:0 … cuda:{torch.cuda.device_count() - 1})")
        torch.cuda.set_device(idx)                     # so any implicit 'cuda' tensor lands on the same GPU
        return f"cuda:{idx}"
    return str(dev)


# ════════════════════════════════════ main ════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d-model", type=int, default=128, help="token width")
    ap.add_argument("--heads", type=int, default=4, help="attention heads (must divide --d-model)")
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--patch", type=int, default=5, help="samples per time token (5 = 50 ms)")
    ap.add_argument("--n-fft", type=int, default=64, help="samples in the DFT window for spectral tokens")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of evaluated/saved weights (0 = off)")
    ap.add_argument("--patience", type=int, default=8, help="stop after this many evaluations without improvement")
    ap.add_argument("--no-augment", action="store_true", help="disable speed-scale and mirror augmentation")
    ap.add_argument("--mirror-p", type=float, default=0.5)
    ap.add_argument("--speed-min", type=float, default=0.85)
    ap.add_argument("--speed-max", type=float, default=1.15)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps for LR warm-up")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--team", default="TEAMNAME", help="registered team name (used for the ZIP)")
    ap.add_argument("--data", help="folder containing users/ (skips detection / download)")
    ap.add_argument("--download-dir", default="data/headvane", help="where kagglehub downloads the corpus")
    ap.add_argument("--work", default="work", help="cache folder (fast local disk)")
    ap.add_argument("--out", default="runs/posegrt", help="output folder")
    ap.add_argument("--context", type=int, default=200, help="samples the model reads (≤ 400)")
    ap.add_argument("--span", type=int, default=100, help="random-crop range inside each training chunk")
    ap.add_argument("--chunks-per-user", type=int, default=300)
    ap.add_argument("--val-windows-per-user", type=int, default=40, help="also used for test users")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--aux", type=float, default=0.2, help="weight of all-horizon error (0 = pure challenge metric)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | cuda | cuda:0 | cuda:1 | … (auto = first GPU if available)")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run to check the pipeline")
    args = ap.parse_args()

    device = resolve_device(args.device)
    args.model = "posegrt"
    assert args.d_model % args.heads == 0, "--heads must divide --d-model"
    model_kw = dict(d=args.d_model, heads=args.heads, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                    patch=args.patch, n_fft=args.n_fft, dropout=args.dropout)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    k = args.context
    assert 8 <= k <= CONTEXT
    assert (k - 1) // args.patch >= 2, "context too short for this patch size"
    train_len = k + args.span + HORIZON                      # each chunk gives span+1 possible windows (random crop)

    # ── data (same cache format and user-level split as the other trainers) ──
    root = connect(args)
    files = sorted(root.rglob("*.h5"))
    if args.smoke:
        files = random.Random(args.seed).sample(files, min(150, len(files)))
        args.chunks_per_user, args.val_windows_per_user = 50, 10
        args.steps, args.eval_every, args.log_every, args.batch, args.patience = 30, 10, 5, 32, 100
    print(f"model {args.model} | device {device} | corpus {root} | {len(files):,} files", flush=True)
    caps = {"train": args.chunks_per_user, "val": args.val_windows_per_user, "test": args.val_windows_per_user}
    tag = f"{'smoke' if args.smoke else 'full'}_L{train_len}_c{args.chunks_per_user}_v{args.val_windows_per_user}_s{args.seed}"
    cache = work / f"cache_{tag}"
    meta = build_cache(files, cache, train_len, caps, args.workers, args.seed)
    for s in SPLITS:
        assert meta[f"n_{s}"], f"empty {s} split — use more files"
    TRAIN = np.memmap(cache / "train.bin", dtype=np.float32, mode="r", shape=(meta["n_train"], train_len, 4))
    load = lambda s: torch.from_numpy(np.array(np.memmap(cache / f"{s}.bin", dtype=np.float32, mode="r",
                                                         shape=(meta[f"n_{s}"], CONTEXT + HORIZON, 4))))
    WIN = {"val": load("val"), "test": load("test")}
    USERS = {s: np.array(meta[f"owner_{s}"]) for s in ("val", "test")}
    data_info = {"files": len(files), "train_chunks": meta["n_train"],
                 "train_hours": meta["n_train"] * train_len / FS / 3600,
                 **{f"{s}_users": meta[f"{s}_users"] for s in SPLITS},
                 **{f"{s}_windows": meta[f"n_{s}"] for s in ("val", "test")}}
    print(" | ".join(f"{s}: {meta[f'{s}_users']:,} users" for s in SPLITS) +
          f" | train {data_info['train_hours']:.0f} h | val {meta['n_val']:,} / test {meta['n_test']:,} windows", flush=True)

    rng = np.random.default_rng(args.seed)
    offs = torch.arange(k + HORIZON)
    def train_batch():
        idx = np.sort(rng.choice(len(TRAIN), args.batch, replace=False))
        chunk = torch.from_numpy(np.array(TRAIN[idx])).to(device, non_blocking=True)   # (B, train_len, 4)
        if args.no_augment:                                                     # plain random crop
            start = torch.from_numpy(rng.integers(0, args.span + 1, args.batch)).to(device)
            return torch.gather(chunk, 1, (start[:, None] + offs.to(device))[..., None].expand(-1, -1, 4))
        return augment(chunk, k + HORIZON, args.mirror_p, (args.speed_min, args.speed_max))
    val_small = WIN["val"][np.random.default_rng(1).choice(len(WIN["val"]), min(3000, len(WIN["val"])), replace=False)]

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(out / "tensorboard")
    tb.add_text("data", "\n".join(f"* **{k_}**: {v}" for k_, v in data_info.items()))
    tb.add_text("config", "```\n" + json.dumps(vars(args), indent=2) + "\n```")

    # ── baselines (damped CV tuned on training users) ──
    tune = torch.from_numpy(np.array(TRAIN[np.sort(rng.choice(len(TRAIN), min(5000, len(TRAIN)), replace=False))]))
    t_ctx, t_true = tune[:, :train_len - HORIZON], tune[:, -1]
    grid = [(b, kk) for b in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 1.0) for kk in (1, 2, 3, 5)]
    beta, kv = min(grid, key=lambda g: challenge_error(damped_cv(t_ctx, *g)[:, -1], t_true).mean().item())
    print(f"damped CV tuned on train users: beta={beta}, k={kv}", flush=True)
    baseline_fns = {"last observation": last_observation,
                    "constant velocity": lambda c: damped_cv(c, 1.0, 1),
                    "damped CV": lambda c: damped_cv(c, beta, kv)}
    base_val_small = {n: challenge_error(predict_windows(fn, val_small, CONTEXT, device), val_small[:, CONTEXT:])[:, -1].mean().item()
                      for n, fn in baseline_fns.items()}

    # ── train ──
    net = MODELS[args.model](k, **model_kw).to(device)
    NAME = net.NAME
    decay, no_decay = [], []
    for n_, p_ in net.named_parameters():                                       # no weight decay on norms/biases/embeddings
        (no_decay if p_.ndim < 2 or "emb" in n_ or "cv_gain" in n_ else decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=args.warmup)
    ckpt, best, hist, t0 = out / f"{args.model}_best.pt", float("inf"), [], time.time()
    ema = copy.deepcopy(net).eval() if args.ema > 0 else None
    if ema is not None:
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    eval_net = ema if ema is not None else net
    bad_evals = 0

    def net_errors(windows):
        was = eval_net.training; eval_net.eval()
        e = challenge_error(predict_windows(eval_net, windows, k, device), windows[:, CONTEXT:])
        eval_net.train(was) if eval_net is net else None
        return e

    print(f"{NAME}: {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    for step in range(1, args.steps + 1):
        w = train_batch()
        err = loss_angle_deg(net(w[:, :k]), w[:, k:])
        loss = err[:, -1].mean() + args.aux * err.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, p_ in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p_, 1 - args.ema)
        if step % args.log_every == 0 or step == 1:
            tb.add_scalar("train/loss", loss.item(), step)
            tb.add_scalar("train/err_20th_sample_deg", err[:, -1].mean().item(), step)
            tb.add_scalar("train/err_10th_sample_deg", err[:, 9].mean().item(), step)
            tb.add_scalar("train/err_all_horizons_deg", err.mean().item(), step)
            tb.add_scalar("train/learning_rate", sched.get_last_lr()[0], step)
            tb.add_scalar("train/grad_norm", float(grad_norm), step)
            tb.add_scalar("train/steps_per_second", step / (time.time() - t0), step)
        if step % args.eval_every == 0 or step == args.steps:
            e = net_errors(val_small)
            v = e[:, -1].mean().item()
            if v < best - 1e-4:
                best, bad_evals = v, 0
                torch.save(eval_net.state_dict(), ckpt)
            else:
                bad_evals += 1
            tb.add_scalar("val/err_20th_sample_deg", v, step)
            tb.add_scalar("val/err_10th_sample_deg", e[:, 9].mean().item(), step)
            tb.add_scalar("val/best_err_20th_sample_deg", best, step)
            tb.add_scalars("val/compare_err_20th_sample_deg", {NAME: v, **base_val_small}, step)
            hist.append({"step": step, "train_loss": loss.item(), "val_err20": v, "seconds": time.time() - t0})
            print(f"step {step:5d}/{args.steps} | train {loss.item():.3f}° | val@20 {v:.3f}° | best {best:.3f}° "
                  f"| {time.time() - t0:.0f}s", flush=True)
            tb.flush()
            if bad_evals >= args.patience:
                print(f"early stop: no validation improvement for {args.patience} evaluations", flush=True)
                break
    net.load_state_dict(torch.load(ckpt, map_location=device)); net.eval()
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    # ── benchmark: validation and TEST (used once) ──
    print("benchmarking on all validation and test windows …", flush=True)
    main_name = f"{NAME} (context {k})"
    errors, preds_test, results = {}, {}, {}
    for split in ("val", "test"):
        W = WIN[split]
        preds = {n: predict_windows(fn, W, CONTEXT, device) for n, fn in baseline_fns.items()}
        with torch.no_grad():
            preds[main_name] = predict_windows(net, W, k, device)
        errors[split] = {n: challenge_error(p, W[:, CONTEXT:]) for n, p in preds.items()}
        if split == "test":
            preds_test = preds
        res = {n: {"mean_200ms": e[:, -1].mean().item(), "mean_100ms": e[:, 9].mean().item(),
                   "median_200ms": e[:, -1].median().item(), "p95_200ms": e[:, -1].quantile(0.95).item(),
                   "mean_all_horizons": e.mean().item()} for n, e in errors[split].items()}
        ref = res["constant velocity"]["mean_200ms"]
        for r in res.values():
            r["vs_constant_velocity_pct"] = (r["mean_200ms"] / ref - 1) * 100
        results[split] = res
        pd.DataFrame(res).T.sort_values("mean_200ms").to_csv(out / f"results_{split}.csv")
        pd.DataFrame({n: e.mean(0).numpy() for n, e in errors[split].items()},
                     index=pd.Index(np.arange(1, HORIZON + 1) * 10, name="horizon_ms")).to_csv(out / f"per_horizon_{split}.csv")

    compare = ["last observation", "constant velocity", "damped CV", main_name]
    E = errors["test"]
    speed = torch.rad2deg(angular_velocity(WIN["test"][:, CONTEXT - 2], WIN["test"][:, CONTEXT - 1]).norm(dim=-1)).numpy()
    bands = pd.cut(speed, [0, 5, 50, 150, np.inf], labels=["still <5°/s", "slow 5–50", "moving 50–150", "fast >150"], right=False)
    by_regime = pd.DataFrame({n: E[n][:, -1].numpy() for n in compare}).groupby(bands, observed=False).mean()
    by_regime.insert(0, "share_%", pd.Series(bands).value_counts(normalize=True, sort=False).values * 100)
    by_regime.to_csv(out / "by_regime_test.csv")

    boot = []
    for other in ["last observation", "constant velocity", "damped CV"]:
        lo, hi = user_bootstrap(E[main_name][:, -1], E[other][:, -1], USERS["test"])
        boot.append({"comparison": f"{other} − {NAME} (test)", "ci95_low_deg": lo, "ci95_high_deg": hi,
                     "significant": bool(lo > 0)})
    pd.DataFrame(boot).to_csv(out / "bootstrap_test.csv", index=False)

    for split in ("val", "test"):
        for n, r in results[split].items():
            tb.add_scalar(f"final_{split}/{n.replace(' ', '_')}_err_20th_sample_deg", r["mean_200ms"], args.steps)
        for h in range(HORIZON):
            tb.add_scalars(f"final_{split}/error_vs_horizon_deg",
                           {n.replace(" ", "_"): errors[split][n][:, h].mean().item() for n in compare}, (h + 1) * 10)
        table = pd.DataFrame(results[split]).T.round(3)
        try:
            tb.add_text(f"final_{split}/results", table.to_markdown())
        except ImportError:
            tb.add_text(f"final_{split}/results", "```\n" + table.to_string() + "\n```")
    tb.add_text("final_test/by_regime", "```\n" + by_regime.round(3).to_string() + "\n```")
    tb.add_text("final_test/bootstrap", "\n".join(f"* {b['comparison']}: [{b['ci95_low_deg']:+.3f}, "
                                                   f"{b['ci95_high_deg']:+.3f}]°" for b in boot))

    # ── export ONNX + check ──
    print("exporting ONNX …", flush=True)
    import onnx, onnxruntime as ort
    TEST = WIN["test"]
    cpu_net = MODELS[args.model](k, **model_kw); cpu_net.load_state_dict(net.state_dict()); cpu_net.eval()
    if hasattr(cpu_net, "freeze"):
        cpu_net.freeze()
    with torch.no_grad():
        export_onnx(cpu_net, (TEST[:1, :CONTEXT].clone(),), out / "model_fp32.onnx", ["context"], ["prediction"])
    ops = sorted({nd.op_type for nd in onnx.load(out / "model_fp32.onnx").graph.node})
    safe = {"Conv", "MatMul", "Gemm", "LayerNormalization", "BatchNormalization", "Relu", "Gelu", "Add", "Mul",
            "Concat", "Slice", "Reshape"}
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s_ctx = ort.InferenceSession(str(out / "model_fp32.onnx"), so, providers=["CPUExecutionProvider"])
    n_chk = min(200, len(TEST))
    onnx_pred = np.concatenate([s_ctx.run(None, {"context": TEST[i:i + 1, :CONTEXT].numpy()})[0] for i in range(n_chk)])
    torch_pred = preds_test[main_name][:n_chk].numpy()
    checks = {"max_abs_diff_onnx_vs_torch": float(np.abs(onnx_pred - torch_pred).max()),
              "onnx_mean_err20_first_test_windows": challenge_error(torch.from_numpy(onnx_pred), TEST[:n_chk, CONTEXT:])[:, -1].mean().item(),
              "torch_mean_err20_first_test_windows": E[main_name][:n_chk, -1].mean().item(),
              "nan_or_inf": bool(not np.isfinite(onnx_pred).all()), "output_shape": list(onnx_pred.shape[1:])}

    def timeit(fn, n=300):
        for _ in range(20): fn()
        ts = []
        for _ in range(n):
            s0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - s0)
        return float(np.median(ts) * 1e3)

    x_ctx = TEST[:1, :CONTEXT].numpy()
    eff = {"parameters": sum(p.numel() for p in cpu_net.parameters() if p.requires_grad),
           "macs_per_call": count_macs(cpu_net, k), "context_samples": k,
           "onnx_ms_context_call": timeit(lambda: s_ctx.run(None, {"context": x_ctx})),
           "onnx_size_kb": (out / "model_fp32.onnx").stat().st_size / 1024,
           "onnx_ops": ops, "onnx_ops_outside_planning_doc_safe_list": [o for o in ops if o not in safe]}
    eff["macs_context_call"] = eff["macs_per_call"]                 # same key as the other trainers
    pd.Series({k_: v for k_, v in eff.items() if not isinstance(v, list)}).to_csv(out / "efficiency.csv")
    for k_ in ("parameters", "macs_per_call", "onnx_ms_context_call"):
        tb.add_scalar(f"efficiency/{k_}", eff[k_], args.steps)

    # ── metrics.json, config, package ──
    cfg = {**vars(args), "model_kwargs": model_kw, "train_len": train_len, "main_name": main_name, "damped_cv": {"beta": beta, "k": kv},
           "device": device, "torch": torch.__version__, "context": k}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    metrics = {"model": NAME, "data": data_info, "results": results, "bootstrap_test": boot,
               "by_regime_test": by_regime.round(4).to_dict(), "efficiency": eff, "onnx_checks": checks,
               "best_val_err20_small": best, "_sample_context": TEST[0, :CONTEXT].numpy()}
    pkg = write_package(args, out, cpu_net, k, metrics, eff, ops, cfg)
    r = subprocess.run([sys.executable, "run_inference.py", "--model_dir", ".", "--input", "sample.npy",
                        "--output", "pred_test.npy"], cwd=pkg, capture_output=True, text=True)
    ok = r.returncode == 0 and (pkg / "pred_test.npy").exists()
    if ok:
        p = np.load(pkg / "pred_test.npy")
        ok = p.shape == (20, 4) and p.dtype == np.float32 and bool(np.isfinite(p).all())
        (pkg / "pred_test.npy").unlink()
    if not ok:
        print("run_inference.py test FAILED:\n", r.stdout, r.stderr)
    (pkg / "sample.npy").unlink(missing_ok=True)
    zpath = zip_package(out, pkg)
    checks["package_run_inference_ok"] = bool(ok)
    checks["zip_size_mb"] = round(zpath.stat().st_size / 1024 ** 2, 2)
    assert checks["zip_size_mb"] < 500, "ZIP exceeds the 500 MB limit"
    metrics.pop("_sample_context", None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    # ── figures, hparams, report ──
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 4))
        h = pd.DataFrame(hist); ax[0].plot(h.step, h.val_err20, marker="o", label=f"{NAME} (val)")
        for n, ls in (("damped CV", ":"), ("last observation", "--")):
            ax[0].axhline(base_val_small[n], color="gray", ls=ls, label=n)
        ax[0].set(xlabel="step", ylabel="val error @20th (°)", title="Training"); ax[0].legend()
        for n in compare:
            ax[1].plot(np.arange(1, HORIZON + 1) * 10, E[n].mean(0), marker=".", label=n)
        ax[1].set(xlabel="horizon (ms)", ylabel="mean error (°)", title="Test: error vs horizon"); ax[1].legend(fontsize=8)
        by_regime.drop(columns="share_%").plot.bar(ax=ax[2], rot=0)
        ax[2].set(ylabel="mean error @200 ms (°)", title="Test: by motion regime"); ax[2].legend(fontsize=7)
        plt.tight_layout(); fig.savefig(out / "fig_benchmark.png", dpi=130)
        tb.add_figure("final_test/benchmark", fig, args.steps)
    except Exception as e:
        print("figures skipped:", e)
    hp = {k_: v for k_, v in vars(args).items() if isinstance(v, (int, float, str, bool)) and k_ not in ("team",)}
    tb.add_hparams(hp, {"hparam/val_err20": results["val"][main_name]["mean_200ms"],
                        "hparam/test_err20": results["test"][main_name]["mean_200ms"],
                        "hparam/parameters": eff["parameters"]}, run_name="hparams")
    tb.close()

    lines = [f"# {NAME} benchmark — {args.team}", "",
             f"Train {data_info['train_users']:,} users ({data_info['train_hours']:.0f} h) · validation "
             f"{data_info['val_users']:,} users · test {data_info['test_users']:,} users ({data_info['test_windows']:,} "
             "windows, reported once). Splits are user-disjoint. Metric: mean 2·acos(|q̂·q|) at the 20th sample.", ""]
    for split in ("test", "val"):
        t = pd.DataFrame(results[split]).T.sort_values("mean_200ms")
        lines += [f"## {split.upper()}", "", "| model | mean @200 ms (°) | mean @100 ms (°) | median (°) | p95 (°) | vs CV |",
                  "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {n} | {r.mean_200ms:.3f} | {r.mean_100ms:.3f} | {r.median_200ms:.3f} | {r.p95_200ms:.3f} | "
                  f"{r.vs_constant_velocity_pct:+.1f} % |" for n, r in t.iterrows()]
        lines += [""]
    lines += ["Per-user bootstrap on TEST (95 % CI of baseline − model; > 0 means the model is better):", ""]
    lines += [f"* {b['comparison']}: [{b['ci95_low_deg']:+.3f}, {b['ci95_high_deg']:+.3f}]° "
              f"{'✓ significant' if b['significant'] else '· not significant'}" for b in boot]
    lines += ["", f"Parameters {eff['parameters']:,} · MACs/call {eff['macs_per_call']:,} · "
                  f"ONNX {eff['onnx_ms_context_call']:.3f} ms/call ({k}-sample context, CPU, 1 thread)",
              f"Operators outside the planning doc's safe list: {eff['onnx_ops_outside_planning_doc_safe_list']}",
              f"ONNX checks: {checks}", "", f"Package: `{zpath}`", "",
              f"TensorBoard: `tensorboard --logdir {out / 'tensorboard'}`", "", "![](fig_benchmark.png)"]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    t = pd.DataFrame(results["test"]).T.sort_values("mean_200ms")
    print("\nTEST (held-out users):")
    print(t[["mean_200ms", "mean_100ms", "median_200ms", "p95_200ms", "vs_constant_velocity_pct"]].round(3).to_string())
    print("\nbootstrap:", *[f"{b['comparison']}: [{b['ci95_low_deg']:+.3f}, {b['ci95_high_deg']:+.3f}]" for b in boot], sep="\n  ")
    print(f"\n{NAME}: params {eff['parameters']:,} | ONNX {eff['onnx_ms_context_call']:.3f} ms/call | "
          f"package test {'OK' if checks['package_run_inference_ok'] else 'FAILED'}")
    print(f"everything saved in {out.resolve()}  |  submission: {zpath}")


if __name__ == "__main__":
    main()