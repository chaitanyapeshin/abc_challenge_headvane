#!/usr/bin/env python
"""
train_eskf.py — 9th ABC Challenge: tune, benchmark and package a HIGH-ORDER ERROR-STATE KALMAN FILTER
for head-pose prediction, after Zhong et al., "Predictability-Aware Motion Prediction for Edge XR via
High-Order Error-State Kalman Filtering" (VRST '25, arXiv:2507.13179).

    python train_eskf.py --team MYTEAM --smoke                       # quick end-to-end check first
    python train_eskf.py --team MYTEAM --data data/headvane          # full run

What it does
  1. Data      same as train_kalmannet.py (and the SAME cache): every user, user-disjoint 80/10/10 split.
  2. Tune      for every configuration — angular derivative order (1: ω, 2: +α, 3: +jerk), Butterworth
               pre-filter cut-off, constant-jerk vs. learned decay — start from the paper's Q = R = I and
               tune the noise levels on TRAIN users with the challenge loss; select on VALIDATION.
  3. Benchmark on all val and TEST users: last observation, constant velocity, damped CV, the paper's
               untuned setting, the tuned filter (steady-state gain = packaged model, and full time-varying
               covariance), several context lengths; per-horizon curves, motion regimes, the paper's
               entropy-based PREDICTABILITY classes (easy / medium / hard), per-user bootstrap intervals.
  4. Package   ONNX (stateless + streaming), run_inference.py, requirements, model card, README, ZIP — tested.

Everything lands in --out (default runs/eskf):
  tensorboard/  metrics.json  results_{val,test}.csv  per_horizon_{val,test}.csv  ablation_val.csv
  by_regime_test.csv  by_predictability_test.csv  bootstrap_test.csv  efficiency.csv  config.json
  report.md  fig_benchmark.png  eskf_best.pt  TEAMNAME_headpose/  TEAMNAME_headpose.zip
  assess_model.py works on this folder too:  python assess_model.py --run runs/eskf
"""
import argparse, hashlib, json, math, os, random, shutil, subprocess, sys, textwrap, time, zipfile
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
def _hamilton_table():
    """(16, 4) table T so that a ⊗ b = vec(a bᵀ) · T  (w,x,y,z order)."""
    T = torch.zeros(4, 4, 4)
    for (j, k, i, sgn) in [(0, 0, 0, 1), (1, 1, 0, -1), (2, 2, 0, -1), (3, 3, 0, -1),
                           (0, 1, 1, 1), (1, 0, 1, 1), (2, 3, 1, 1), (3, 2, 1, -1),
                           (0, 2, 2, 1), (1, 3, 2, -1), (2, 0, 2, 1), (3, 1, 2, 1),
                           (0, 3, 3, 1), (1, 2, 3, 1), (2, 1, 3, -1), (3, 0, 3, 1)]:
        T[j, k, i] = sgn
    return T.reshape(16, 4)


_HAMILTON = {}


def qmul(a, b):
    """Hamilton product as one outer product + one matrix multiply (few ONNX nodes, fast on any backend)."""
    key = (a.device, a.dtype)
    if key not in _HAMILTON:
        _HAMILTON[key] = _hamilton_table().to(a.device, a.dtype)
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2) @ _HAMILTON[key]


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


_I1, _I2 = [1, 2, 0], [2, 0, 1]


def cross(a, b):
    """a × b with two index permutations (few ONNX nodes)."""
    return a[..., _I1] * b[..., _I2] - a[..., _I2] * b[..., _I1]


def skew(v):
    x, y, z = v.unbind(-1); o = torch.zeros_like(x)
    return torch.stack([torch.stack([o, -z, y], -1), torch.stack([z, o, -x], -1), torch.stack([-y, x, o], -1)], -2)


class HighOrderESKF(nn.Module):
    """High-order error-state Kalman filter for head orientation, after
    Zhong, Landfeldt, Alce & Caltenco, "Predictability-Aware Motion Prediction for Edge XR via High-Order
    Error-State Kalman Filtering", VRST '25 (arXiv:2507.13179) — orientation part ("PsudoESKF").

      nominal state  q (unit quaternion) and `order` angular derivatives d = [ω, α, j] (head frame;
                     order 1: ω · order 2: ω, α · order 3: ω, α, jerk)
      error state    δx = [δθ, δω, δα, δj] (3·(order+1)), δθ on the SO(3) tangent space (Solà 2017)
      pre-filter     causal 2nd-order Butterworth low-pass on incoming poses (paper: 5 Hz)
      measurements   orientation + PSEUDO-measurements of the derivatives from the (filtered) poses:
                     ω_m = Log(q_{t-1}⁻¹ q_t)/Δt, α_m = Δω_m/Δt, j_m = Δα_m/Δt   →  H = I
      propagation    q ← q ⊗ Exp(Zed): Zed12 = ωh + αh²/2 ; Zed23 adds jh³/6 + (ω×α)h³/12 (Zupan & Zupan 2014)
                     ω ← ω + αh + jh²/2, α ← α + jh, j ← j   (constant jerk, as in the paper)
      update         δx = K·(z − h(x̂)), injected into the nominal state, error reset to 0
      prediction     propagate the nominal state 20 steps (200 ms) without updates

    Paper setting: Q = R = I, P0 = I, 5 Hz pre-filter, time-varying covariance (`full=True`).
    What we learn (trainable parameters): the diagonal noise levels per block (log std of Q and R) and,
    optionally (`damping`), a decay per derivative — a small extension for the 200 ms horizon (the paper
    evaluates ≤ 100 ms). For deployment the gain is the filter's steady-state gain (H = I, constant Q/R):
    a fixed matrix, so the ONNX graph needs no matrix inverse."""

    def __init__(self, order=3, lowpass_hz=5.0, damping=False, log_q=0.0, log_r=0.0):
        super().__init__()
        assert order in (1, 2, 3)
        self.order, self.lowpass_hz, self.damping = order, float(lowpass_hz), bool(damping)
        self.nb = order + 1                          # error-state blocks: θ, ω, (α), (j)
        self.n = 3 * self.nb
        self.log_q = nn.Parameter(torch.full((self.nb,), float(log_q)))
        self.log_r = nn.Parameter(torch.full((self.nb,), float(log_r)))
        self.decay_logit = nn.Parameter(torch.full((order,), 4.0), requires_grad=self.damping)
        if self.lowpass_hz > 0:
            from scipy.signal import butter, lfilter_zi
            b, a = butter(2, self.lowpass_hz, fs=FS)
            zi = lfilter_zi(b, a)
            lp = [b[0], b[1], b[2], a[1], a[2], zi[0], zi[1]]
        else:
            lp = [1.0, 0, 0, 0, 0, 0, 0]
        self.register_buffer("lp", torch.tensor(lp, dtype=torch.float32))
        self.register_buffer("K_fixed", torch.zeros(self.n, self.n))
        self.frozen = False
        self.layout = {"lp_z": 8, "q_prev": 4, "q": 4, "d": 3 * order, "m_prev": 3 * (order - 1), "count": 1}
        self.state_size = sum(self.layout.values())

    # ── model matrices ──
    def decay(self):
        dev = self.log_q.device
        return torch.sigmoid(self.decay_logit) if self.damping else torch.ones(self.order, device=dev)

    def deriv_matrix(self):
        """A (order×order): d_i ← a_i · Σ_{j≥i} h^{j−i}/(j−i)! d_j  (Taylor chain, constant top derivative)."""
        a, o = self.decay(), self.order
        rows = []
        for i in range(o):
            rows.append(torch.stack([a[i] * (DT ** (j - i) / math.factorial(j - i)) if j >= i else a[i] * 0
                                     for j in range(o)]))
        return torch.stack(rows)

    def kron3(self, M):
        """M ⊗ I3 written as broadcast + reshape (ONNX has no kron)."""
        o = M.shape[0]
        return (M[:, None, :, None] * torch.eye(3, device=M.device)[None, :, None, :]).reshape(3 * o, 3 * o)

    def error_transition(self, w=None):
        """Error-state F. Without w: linearised at rest (δθ ← δθ + …); with w (B,3): δθ ← Exp(−ωh)·δθ + …"""
        o, dev = self.order, self.log_q.device
        coef = torch.tensor([DT ** (k + 1) / math.factorial(k + 1) for k in range(o)], device=dev)   # θ ← h, h²/2, h³/6
        top = torch.cat([torch.eye(3, device=dev)] + [c * torch.eye(3, device=dev) for c in coef], 1)
        bottom = torch.cat([torch.zeros(3 * o, 3, device=dev), self.kron3(self.deriv_matrix())], 1)
        F = torch.cat([top, bottom], 0)
        if w is None:
            return F
        F = F.expand(w.shape[0], -1, -1).clone()
        F[:, :3, :3] = torch.eye(3, device=dev) - skew(w * DT)       # first-order Exp(−ωh)
        return F

    LOG_STD_RANGE = (-15.0, 15.0)        # keeps variances finite and the Riccati recursion well conditioned

    def noise(self, dtype=None):
        lo, hi = self.LOG_STD_RANGE
        lq, lr = self.log_q.clamp(lo, hi), self.log_r.clamp(lo, hi)
        if dtype is not None:
            lq, lr = lq.to(dtype), lr.to(dtype)
        Q = torch.diag(torch.repeat_interleave(torch.exp(2 * lq), 3))
        R = torch.diag(torch.repeat_interleave(torch.exp(2 * lr), 3))
        return Q, R

    def gain(self, iters=300):
        """Steady-state Kalman gain (H = I): Riccati recursion from P0 = I, in float64 for stability."""
        if self.frozen:
            return self.K_fixed
        F = self.error_transition().double(); Q, R = self.noise(torch.float64)
        I = torch.eye(self.n, device=F.device, dtype=torch.float64); P = I.clone()
        for _ in range(iters):
            P = F @ P @ F.T + Q
            P = 0.5 * (P + P.T)                                            # keep it symmetric
            S = P + R + 1e-12 * I
            K = torch.linalg.solve(S, P).T                                 # P S⁻¹ (P, S symmetric)
            P = (I - K) @ P
        return K.to(self.log_q.dtype)

    def freeze(self):
        """Store the steady-state gain and the derivative transition as constants (export / fast inference)."""
        with torch.no_grad():
            self.K_fixed.copy_(self.gain())
            self._D_fixed = self.kron3(self.deriv_matrix()).T.contiguous()
            self.frozen = True
            self._fc = None
            self.frozen = False
            fc = self.forecast_matrices()
            self.frozen = True
            self._fc = tuple(m.detach().clone() for m in fc)
        return self

    def derivative_step_matrix(self):
        return self._D_fixed if self.frozen else self.kron3(self.deriv_matrix()).T

    # ── one filter step ──
    def propagate(self, q, d):
        """Nominal kinematics over one sample: Zed12 / Zed23 orientation increment + derivative chain."""
        w = d[..., 0:3]
        phi = w * DT
        if self.order >= 2:
            acc = d[..., 3:6]
            phi = phi + acc * (DT * DT / 2)
        if self.order == 3:
            jerk = d[..., 6:9]
            phi = phi + jerk * (DT ** 3 / 6) + cross(w, acc) * (DT ** 3 / 12)
        q = qmul(q, qexp(phi))
        d = d @ self.derivative_step_matrix()
        return q, d

    def step(self, q_meas, state, K=None, P=None):
        """q_meas (B,4) newest pose → (q̂, d̂, new_state, P). K: steady gain (n×n); or P (B,n,n) for the
        time-varying (paper) covariance."""
        s, i = {}, 0
        for key, size in self.layout.items():
            s[key] = state[:, i:i + size]; i += size
        c = s["count"]
        v1, v2, v3 = c.clamp(0, 1), (c - 1).clamp(0, 1), (c - 2).clamp(0, 1)   # have 1 / 2 / 3 previous samples
        first = 1 - v1

        # hemisphere alignment + causal Butterworth low-pass (state-space form, starts in steady state)
        x = q_meas * torch.where((q_meas * s["q_prev"]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        b0, b1, b2, a1, a2, zi0, zi1 = self.lp.unbind(0)
        z1 = s["lp_z"][:, :4] * v1 + first * zi0 * x
        z2 = s["lp_z"][:, 4:] * v1 + first * zi1 * x
        y = b0 * x + z1
        lp_new = torch.cat([b1 * x - a1 * y + z2, b2 * x - a2 * y], 1)
        qf = y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-12)

        # pseudo-measurements of the derivatives from the filtered poses
        wm = angular_velocity(s["q_prev"], qf) * v1
        meas, masks, m_prev = [wm], [v1, v1], [wm]
        if self.order >= 2:
            am = (wm - s["m_prev"][:, 0:3]) * FS * v2
            meas.append(am); masks.append(v2); m_prev.append(am)
        if self.order == 3:
            jm = (am - s["m_prev"][:, 3:6]) * FS * v3
            meas.append(jm); masks.append(v3)
        m_prev = torch.cat(m_prev[: self.order - 1], 1) if self.order > 1 else s["m_prev"]

        # predict, then correct with z − h(x̂)
        q_pred, d_pred = self.propagate(s["q"], s["d"])
        r = torch.cat([small_log(qmul(qconj(q_pred), qf))] + [m - d_pred[:, 3 * k:3 * k + 3] for k, m in enumerate(meas)], 1)
        mask = torch.cat([m.expand(-1, 3) for m in masks], 1)
        r = r * mask
        if P is not None:                                             # time-varying covariance (paper)
            Q, R = self.noise()
            F = self.error_transition(s["d"][:, 0:3])
            P = F @ P @ F.transpose(1, 2) + Q
            S = P + R + torch.diag_embed((1 - mask) * 1e6 + 1e-9)     # unavailable pseudo-measurements: ignored
            K = torch.linalg.solve(S, P).transpose(1, 2)              # P S⁻¹ (S, P symmetric)
            dx = (K @ r.unsqueeze(-1)).squeeze(-1)
            P = (torch.eye(self.n, device=P.device) - K) @ P
        else:
            dx = r @ K.T
        q_new = qmul(q_pred, qexp(dx[:, 0:3]))
        q_new = q_new * torch.rsqrt((q_new * q_new).sum(-1, keepdim=True) + 1e-12)
        d_new = d_pred + dx[:, 3:]
        q_new = first * qf + v1 * q_new                               # first sample initialises the nominal state
        d_new = d_new * v1
        state = torch.cat([lp_new, qf, q_new, d_new, m_prev, (c + 1).clamp(max=self.order + 2.0)], 1)
        return q_new, d_new, state, P

    def forecast_matrices(self):
        """The derivatives evolve linearly (d_h = d·D^h), so every future rotation increment is a fixed linear
        map of today's derivatives. Returns (Φ, W, A): d @ Φ → Zed increments of all 20 steps (without the
        commutator), d @ W / d @ A → ω_h / α_h for the commutator term (order 3)."""
        if self.frozen:
            return self._fc
        D, n3 = self.derivative_step_matrix(), 3 * self.order
        Pw = torch.eye(n3, device=D.device)
        phis, ws, accs = [], [], []
        for _ in range(HORIZON):
            phi = Pw[:, 0:3] * DT
            if self.order >= 2:
                phi = phi + Pw[:, 3:6] * (DT * DT / 2)
            if self.order == 3:
                phi = phi + Pw[:, 6:9] * (DT ** 3 / 6)
            phis.append(phi); ws.append(Pw[:, 0:3]); accs.append(Pw[:, 3:6] if self.order >= 2 else Pw[:, 0:3] * 0)
            Pw = Pw @ D
        return torch.cat(phis, 1), torch.cat(ws, 1), torch.cat(accs, 1)

    def predict(self, q, d):
        """20-step nominal propagation (same result as calling propagate() 20 times), vectorised."""
        Phi, W, A = self.forecast_matrices()
        shape = d.shape[:-1] + (HORIZON, 3)
        phi = (d @ Phi).reshape(shape)
        if self.order == 3:
            phi = phi + cross((d @ W).reshape(shape), (d @ A).reshape(shape)) * (DT ** 3 / 12)
        inc = qexp(phi)
        out = []
        for h in range(HORIZON):
            q = qmul(q, inc[..., h, :])
            out.append(q)
        return torch.stack(out, -2)

    def init_state(self, b, device="cpu"):
        return torch.zeros(b, self.state_size, device=device)

    def forward(self, seq, positions=None, full=False):
        """seq (B, L, 4) from a zero state → forecasts (B, P, 20, 4) after seq[:, t] for t in positions.
        full=True: time-varying covariance as in the paper (P0 = I); otherwise the steady-state gain."""
        positions = positions if positions is not None else [seq.shape[1] - 1]
        keep, B = set(positions), seq.shape[0]
        state = self.init_state(B, seq.device)
        K = None if full else self.gain()
        P = torch.eye(self.n, device=seq.device).expand(B, -1, -1).clone() if full else None
        qs, ds = [], []
        for t in range(max(positions) + 1):
            q, d, state, P = self.step(seq[:, t], state, K, P)
            if t in keep:
                qs.append(q); ds.append(d)
        return self.predict(torch.stack(qs, 1), torch.stack(ds, 1))

    def describe(self):
        return f"order {self.order} ({['ω', 'ω,α', 'ω,α,jerk'][self.order - 1]}), low-pass " + \
               (f"{self.lowpass_hz:g} Hz" if self.lowpass_hz > 0 else "off") + (", damped" if self.damping else "")


# ── predictability (entropy) classifier, as in the paper (Rossi et al. 2023, Lempel-Ziv estimator) ──
def lz_entropy(symbols):
    """Paper eq. (1): H = (1/T) Σ_t log2(T / λ_t), λ_t = length of the shortest substring starting at t
    that does not appear earlier in the sequence."""
    s = bytes(symbols); T = len(s); total = 0.0
    for t in range(T):
        lam = 1
        while t + lam <= T and s[t:t + lam] in s[:t]:
            lam += 1
        total += math.log2(T / lam)
    return total / T


def window_entropy(job):
    """Entropy of one context: head direction (yaw/pitch) on a grid of `bin_deg`, sampled every `stride`."""
    q, bin_deg = job                                      # already sub-sampled
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy, fz = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)     # forward (+Z) vector
    yaw = np.degrees(np.unwrap(np.arctan2(fx, fz)))
    pitch = np.degrees(np.arcsin(np.clip(fy, -1, 1)))
    cells = list(zip(np.floor((yaw - yaw[0]) / bin_deg).astype(int), np.floor(pitch / bin_deg).astype(int)))
    ids = {}
    return lz_entropy([ids.setdefault(c, len(ids) % 256) for c in cells])


def entropies(windows, workers, bin_deg=5.0, stride=4):
    ctx = mp.get_context("fork") if sys.platform != "win32" else mp.get_context("spawn")
    jobs = [(w, bin_deg) for w in windows[:, :CONTEXT:stride].numpy().astype(np.float64)]
    with ctx.Pool(workers) as pool:
        return np.array(pool.map(window_entropy, jobs, chunksize=256))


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


def count_macs(f):
    """Approximate MACs of one streaming step and of the 20-step forecast (all ops counted, no matrices skipped)."""
    o, n = f.order, f.n
    prop = 12 + (6 if o >= 2 else 0) + (12 if o == 3 else 0) + 14 + 16 + 9 * o * o   # Zed + exp + q⊗ + derivative chain
    step = 4 * 5 + 8 + 16 + 6 + 3 * o + prop + 16 + 6 + n * n + 14 + 16 + 8         # low-pass, pseudo-meas., residual, K·r, inject
    return step, HORIZON * prop


# ════════════════════════════════════ 5. export & package ════════════════════════════════════
class ContextModel(nn.Module):
    """Stateless challenge model: context [1, 400, 4] (w,x,y,z) → prediction [1, 20, 4].
    Runs the filter over the last k samples from a zero state (unrolled), with the fixed steady-state gain."""
    def __init__(self, f, k):
        super().__init__(); self.f, self.k = f, k

    def forward(self, context):
        seq, K = context[:, -self.k:], self.f.gain()
        state = torch.zeros(1, self.f.state_size)
        for t in range(self.k):
            q, d, state, _ = self.f.step(seq[:, t], state, K)
        pred = self.f.predict(q, d)
        return pred / pred.norm(dim=-1, keepdim=True)


class StreamingModel(nn.Module):
    """Stateful model: one new sample + state → prediction [1, 20, 4] + new state. Zero state = new session."""
    def __init__(self, f):
        super().__init__(); self.f = f

    def forward(self, q_now, state):
        q, d, new_state, _ = self.f.step(q_now, state, self.f.gain())
        pred = self.f.predict(q, d)
        return pred / pred.norm(dim=-1, keepdim=True), new_state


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
The model is stateless: each call reads the last {k} context samples from a zero state. No network access.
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


def write_package(args, out, f, k, metrics, eff, ops, cfg):
    pkg = out / f"{args.team}_headpose"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    shutil.copy(out / "model_fp32.onnx", pkg / "model_fp32.onnx")
    shutil.copy(out / "model_streaming_fp32.onnx", pkg / "model_streaming_fp32.onnx")
    (pkg / "run_inference.py").write_text(RUN_INFERENCE.format(team=args.team, k=k))
    import onnxruntime
    (pkg / "requirements.txt").write_text(f"numpy=={np.__version__}\nonnxruntime=={onnxruntime.__version__}\n")
    res = metrics["results"]["test"]
    main = res[cfg["main_name"]]
    rows = "\n".join(f"        | {n} | {res[n]['mean_200ms']:.3f} | {res[n]['median_200ms']:.3f} | {res[n]['p95_200ms']:.3f} |"
                     for n in ["constant velocity", "last observation", "damped CV", "ESKF paper setup"])
    (pkg / "model_card.md").write_text(textwrap.dedent(f"""\
        # Model card — {args.team}: high-order error-state Kalman filter for head-pose prediction

        **Task.** 400 past head orientations (unit quaternions, w,x,y,z, 100 Hz) → next 20 orientations (200 ms).

        ## Architecture
        Orientation part of the predictability-aware high-order ESKF ("PsudoESKF") of Zhong et al., VRST '25
        (arXiv:2507.13179), with error-state kinematics on SO(3) after Solà (2017):
        * causal 2nd-order Butterworth pre-filter on incoming poses ({f.lowpass_hz:g} Hz; 0 = off);
        * nominal state: orientation + {f.order} angular derivative(s) ({['ω', 'ω, α', 'ω, α, jerk'][f.order - 1]}),
          propagated with Zed{'12' if f.order < 3 else '23'} quaternion integration (Zupan & Zupan 2014) and a
          constant-highest-derivative model{' with a learned decay per derivative' if f.damping else ''};
        * error state of size {f.n} on the tangent space; pseudo-measurements of the derivatives from consecutive
          poses (H = I); the error is injected into the nominal state and reset after each update;
        * prediction: 20 steps of nominal propagation.

        Training tunes only the diagonal process/measurement noise levels{' and the decays' if f.damping else ''} on
        the challenge loss (gradient descent through the filter). The deployed filter uses its steady-state Kalman
        gain, a fixed {f.n}×{f.n} matrix computed from those noise levels, so the ONNX graph needs no matrix inverse.

        | item | value |
        |---|---|
        | trainable parameters | {eff['parameters']:,} |
        | constants in the graph (steady-state gain, filter coefficients) | {eff['graph_constants']:,} |
        | MACs per streaming step (filter update + 20-step forecast) | {eff['macs_step'] + eff['macs_forecast']:,} |
        | MACs per call of model_fp32.onnx ({k} steps + forecast) | {eff['macs_context_call']:,} |
        | context length used | {k} samples (the last {k} of the 400 provided) |
        | state (model_streaming_fp32.onnx) | `state` float32 [1, {f.state_size}], zeros at session start; never carried across sessions |
        | quantisation / pruning / distillation | none (FP32) |

        Files: `model_fp32.onnx` — stateless, input `context` [1, 400, 4] → output `prediction` [1, 20, 4].
        `model_streaming_fp32.onnx` — stateful alternative: inputs `q_now` [1, 4], `state` [1, {f.state_size}] →
        outputs `prediction` [1, 20, 4], `state_out` [1, {f.state_size}].

        ONNX operators: {', '.join(ops)}.

        ## Training data and preprocessing
        BOXRR-23 (Nair et al., IEEE TVCG 2024), Beat Saber head tracking, filtered and cleaned by the team's
        preprocessing (challenge filters; unit quaternions; hemisphere-aligned; 100 Hz grid; gaps split, not
        interpolated). Users split 80/10/10 (train/val/test) by a hash of the user ID; no user appears in two splits.
        {metrics['data']['train_users']:,} training users ({metrics['data']['train_hours']:.0f} h),
        {metrics['data']['val_users']:,} validation users (configuration and checkpoint selection) and
        {metrics['data']['test_users']:,} test users (reported once). Loss: mean geodesic error at the 20th sample.
        Configuration chosen on validation among derivative orders {cfg['orders']}, pre-filter cut-offs
        {cfg['cutoffs']} Hz and damping {cfg['damping']} (see ablation_val.csv).

        ## Test results (held-out test users, {metrics['data']['test_windows']:,} windows)
        | model | mean error @20th sample (°) | median (°) | p95 (°) |
        |---|---|---|---|
{rows}
        | **ESKF, tuned (this model)** | **{main['mean_200ms']:.3f}** | {main['median_200ms']:.3f} | {main['p95_200ms']:.3f} |

        "ESKF paper setup": same filter with the paper's settings (Q = R = I, P0 = I, 5 Hz pre-filter, order
        {cfg['paper_order']}, time-varying covariance), not tuned.

        CPU latency (onnxruntime, 1 thread): {eff['onnx_ms_context_call']:.3f} ms per call of model_fp32.onnx,
        {eff['onnx_ms_streaming_step']:.3f} ms per streaming step.

        ## Known failure modes
        * The forecast extrapolates the current derivatives; it cannot anticipate a movement that has not started,
          so errors are largest at motion onsets, reversals and in high-entropy (low-predictability) segments
          (by_predictability_test.csv, by_regime_test.csv).
        * A causal low-pass pre-filter delays the signal; a high-order model amplifies noise. Both are traded off
          by the tuned settings above.
        * Trained and validated on Beat Saber only; accuracy assumes clean, uniformly sampled 100 Hz input.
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

        `model_fp32.onnx` is the submitted model (stateless). `model_streaming_fp32.onnx` is the same filter as a
        stateful one-sample-per-call model. Details and metrics: `model_card.md`.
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
    ap.add_argument("--team", default="TEAMNAME", help="registered team name (used for the ZIP)")
    ap.add_argument("--data", help="folder containing users/ (skips detection / download)")
    ap.add_argument("--download-dir", default="data/headvane", help="where kagglehub downloads the corpus")
    ap.add_argument("--work", default="work", help="cache folder (fast local disk)")
    ap.add_argument("--out", default="runs/eskf")
    # filter configurations searched on validation (the paper's ablation + pre-filter + damping)
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3], help="angular derivatives in the state")
    ap.add_argument("--cutoffs", type=float, nargs="+", default=[0, 5, 10], help="Butterworth cut-offs in Hz (0 = off)")
    ap.add_argument("--damping", choices=["off", "on", "both"], default="both",
                    help="learned decay of the derivatives in the forecast (off = paper's constant-jerk model)")
    ap.add_argument("--paper-order", type=int, default=3, help="order of the untuned 'paper setup' reference")
    # data / training
    ap.add_argument("--context", type=int, default=100, help="context used during tuning (≤ 400)")
    ap.add_argument("--contexts", type=int, nargs="+", default=[25, 50, 100, 200, 400],
                    help="candidate inference contexts; the shortest within --context-tol of the best (validation) is packaged")
    ap.add_argument("--context-tol", type=float, default=0.005, help="relative tolerance for choosing a shorter context")
    ap.add_argument("--span", type=int, default=100, help="training positions per chunk")
    ap.add_argument("--chunks-per-user", type=int, default=300)
    ap.add_argument("--val-windows-per-user", type=int, default=40, help="also used for test users")
    ap.add_argument("--steps", type=int, default=200, help="tuning steps per configuration")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--aux", type=float, default=0.0, help="weight of all-horizon error (0 = pure challenge metric)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--entropy-bin-deg", type=float, default=5.0, help="grid size for the predictability entropy")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | cuda | cuda:0 | cuda:1 | … (auto = first GPU if available)")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run to check the pipeline")
    args = ap.parse_args()

    device = resolve_device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    k = args.context
    assert 4 <= k <= CONTEXT
    first = max(4, k - args.span // 2)
    positions = list(range(first, first + args.span))
    train_len = positions[-1] + 1 + HORIZON

    # ── data (identical to the KalmanNet trainer: same cache, same user-level split) ──
    root = connect(args)
    files = sorted(root.rglob("*.h5"))
    if args.smoke:
        files = random.Random(args.seed).sample(files, min(150, len(files)))
        args.chunks_per_user, args.val_windows_per_user = 50, 10
        args.steps, args.eval_every, args.log_every, args.batch = 6, 3, 2, 32
        args.orders, args.cutoffs = args.orders[-1:], args.cutoffs[:2]
    print(f"device {device} | corpus {root} | {len(files):,} files", flush=True)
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
    def train_batch():
        idx = np.sort(rng.choice(len(TRAIN), args.batch, replace=False))
        return torch.from_numpy(np.array(TRAIN[idx]))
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

    def val_errors(f, windows, context=k, full=False):
        f.eval()
        e = challenge_error(predict_windows(lambda c: f(c, full=full)[:, -1], windows, context, device), windows[:, CONTEXT:])
        f.train()
        return e

    # ── tune every configuration on TRAIN users, select on VALIDATION ──
    damping_opts = {"off": [False], "on": [True], "both": [False, True]}[args.damping]
    configs = [(o, c, dmp) for o in args.orders for c in args.cutoffs for dmp in damping_opts]
    tgt = (torch.tensor(positions)[:, None] + torch.arange(1, HORIZON + 1)).to(device)
    ablation, best_global, t_all = [], None, time.time()
    for ci, (order, cutoff, dmp) in enumerate(configs, 1):
        name = f"o{order}_lp{cutoff:g}{'_damped' if dmp else ''}"
        f = HighOrderESKF(order, cutoff, dmp).to(device)            # starts from the paper: Q = R = I
        params = [p for p in f.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=args.lr)
        ckpt, best, t0 = out / f"eskf_{name}.pt", float("inf"), time.time()
        done = out / f"eskf_{name}.json"
        if done.exists() and ckpt.exists():                           # finished in an earlier run → reuse
            row = json.loads(done.read_text())
            ablation.append(row)
            print(f"[{ci}/{len(configs)}] {name:18s} val@20 {row['val_err20_deg']:.3f}°  (reused)", flush=True)
            if best_global is None or row["val_err20_deg"] < best_global[0]:
                best_global = (row["val_err20_deg"], order, cutoff, dmp, ckpt)
            continue
        steps_to_run = args.steps
        if ckpt.exists():                                              # checkpoint from an interrupted run
            print(f"  [{name}] found {ckpt.name} from an earlier run → evaluating it instead of re-tuning "
                  f"(delete it to re-tune)", flush=True)
            steps_to_run = 0
        for step in range(1, steps_to_run + 1):
            chunk = train_batch().to(device, non_blocking=True)
            try:
                err = loss_angle_deg(f(chunk, positions), chunk[:, tgt])
            except RuntimeError as e:                                     # e.g. a singular matrix in the filter
                print(f"  [{name}] numerical failure at step {step} ({str(e)[:80]}); keeping the best so far", flush=True)
                break
            loss = err[..., -1].mean() + args.aux * err.mean()
            if not torch.isfinite(loss):
                print(f"  [{name}] non-finite loss at step {step}; keeping the best so far", flush=True)
                break
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % args.log_every == 0 or step == 1:
                tb.add_scalar(f"tune_{name}/train_err_20th_sample_deg", err[..., -1].mean().item(), step)
                for b, (lq, lr_) in enumerate(zip(f.log_q.tolist(), f.log_r.tolist())):
                    tb.add_scalar(f"tune_{name}/log_std_Q_block{b}", lq, step)
                    tb.add_scalar(f"tune_{name}/log_std_R_block{b}", lr_, step)
                if dmp:
                    for b, a in enumerate(f.decay().tolist()):
                        tb.add_scalar(f"tune_{name}/decay_deriv{b + 1}", a, step)
            if step % args.eval_every == 0 or step == args.steps:
                v = val_errors(f, val_small)[:, -1].mean().item()
                if v < best:
                    best = v; torch.save(f.state_dict(), ckpt)
                tb.add_scalar(f"tune_{name}/val_err_20th_sample_deg", v, step)
                tb.add_scalars("val/compare_err_20th_sample_deg", {name: v, **base_val_small}, ci * args.steps + step)
        if not ckpt.exists():
            continue
        f.load_state_dict(torch.load(ckpt, map_location=device))
        v_full = val_errors(f, WIN["val"])[:, -1].mean().item()
        row = {"config": name, "order": order, "lowpass_hz": cutoff, "damping": dmp, "val_err20_deg": v_full,
               "tune_seconds": round(time.time() - t0, 1), **{f"log_std_Q{b}": x for b, x in enumerate(f.log_q.tolist())},
               **{f"log_std_R{b}": x for b, x in enumerate(f.log_r.tolist())}}
        ablation.append(row)
        done.write_text(json.dumps(row))
        tb.add_scalar("ablation/val_err_20th_sample_deg", v_full, ci)
        print(f"[{ci}/{len(configs)}] {name:18s} val@20 {v_full:.3f}°  ({time.time() - t0:.0f}s)", flush=True)
        if best_global is None or v_full < best_global[0]:
            best_global = (v_full, order, cutoff, dmp, ckpt)
    assert best_global, "no configuration trained successfully"
    abl = pd.DataFrame(ablation).sort_values("val_err20_deg")
    abl.to_csv(out / "ablation_val.csv", index=False)
    _, order, cutoff, dmp, ckpt = best_global
    f = HighOrderESKF(order, cutoff, dmp).to(device)
    f.load_state_dict(torch.load(ckpt, map_location=device)); f.eval()
    shutil.copy(ckpt, out / "eskf_best.pt")
    print(f"selected on validation: {f.describe()}  ({time.time() - t_all:.0f}s total tuning)", flush=True)
    paper = HighOrderESKF(args.paper_order, 5.0, False).to(device).eval()      # paper's untuned setting

    # inference context: shortest one within tolerance of the best on VALIDATION (latency ∝ context)
    ctx_val = {c: val_errors(f, WIN["val"], context=c)[:, -1].mean().item() for c in sorted(set(args.contexts))}
    best_c = min(ctx_val.values())
    k = min(c for c, v in ctx_val.items() if v <= best_c * (1 + args.context_tol))
    print("validation error by context: " + ", ".join(f"{c}: {v:.3f}°" for c, v in ctx_val.items()) +
          f"  → packaged context {k}", flush=True)
    for c, v in ctx_val.items():
        tb.add_scalar("context_selection/val_err_20th_sample_deg", v, c)

    # ── benchmark: validation and TEST (used once) ──
    print("benchmarking on all validation and test windows …", flush=True)
    main_name = f"ESKF tuned (context {k})"
    errors, preds_test, results = {}, {}, {}
    for split in ("val", "test"):
        W = WIN[split]
        preds = {n: predict_windows(fn, W, CONTEXT, device) for n, fn in baseline_fns.items()}
        with torch.no_grad():
            preds["ESKF paper setup"] = predict_windows(lambda c: paper(c, full=True)[:, -1], W, k, device)
            preds["ESKF tuned, full covariance"] = predict_windows(lambda c: f(c, full=True)[:, -1], W, k, device)
            for c in sorted(set(args.contexts) | {k}):
                preds[f"ESKF tuned (context {c})"] = predict_windows(lambda x: f(x)[:, -1], W, c, device)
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

    compare = ["last observation", "constant velocity", "damped CV", "ESKF paper setup", main_name]
    E = errors["test"]
    speed = torch.rad2deg(angular_velocity(WIN["test"][:, CONTEXT - 2], WIN["test"][:, CONTEXT - 1]).norm(dim=-1)).numpy()
    bands = pd.cut(speed, [0, 5, 50, 150, np.inf], labels=["still <5°/s", "slow 5–50", "moving 50–150", "fast >150"], right=False)
    by_regime = pd.DataFrame({n: E[n][:, -1].numpy() for n in compare}).groupby(bands, observed=False).mean()
    by_regime.insert(0, "share_%", pd.Series(bands).value_counts(normalize=True, sort=False).values * 100)
    by_regime.to_csv(out / "by_regime_test.csv")

    # predictability classes (paper section 4.1): entropy tertiles fixed on VALIDATION, applied to TEST
    print("computing motion entropy (predictability classes) …", flush=True)
    ent_val = entropies(WIN["val"], args.workers, args.entropy_bin_deg)
    ent_test = entropies(WIN["test"], args.workers, args.entropy_bin_deg)
    lo_t, hi_t = np.quantile(ent_val, [1 / 3, 2 / 3])
    cls = pd.Categorical(np.where(ent_test <= lo_t, "easy", np.where(ent_test <= hi_t, "medium", "hard")),
                         categories=["easy", "medium", "hard"], ordered=True)
    by_pred = pd.DataFrame({n: E[n][:, -1].numpy() for n in compare}).groupby(cls, observed=False).agg(["mean", "median"])
    by_pred.columns = [f"{a} ({b})" for a, b in by_pred.columns]
    by_pred.insert(0, "share_%", pd.Series(cls).value_counts(normalize=True, sort=False).values * 100)
    by_pred.to_csv(out / "by_predictability_test.csv")
    ent_corr = float(pd.Series(ent_test).corr(pd.Series(E[main_name][:, -1].numpy()), method="spearman"))

    boot = []
    for other in ["last observation", "constant velocity", "damped CV", "ESKF paper setup"]:
        lo, hi = user_bootstrap(E[main_name][:, -1], E[other][:, -1], USERS["test"])
        boot.append({"comparison": f"{other} − ESKF tuned (test)", "ci95_low_deg": lo, "ci95_high_deg": hi,
                     "significant": bool(lo > 0)})
    pd.DataFrame(boot).to_csv(out / "bootstrap_test.csv", index=False)

    for split in ("val", "test"):
        for n, r in results[split].items():
            tb.add_scalar(f"final_{split}/{n.replace(' ', '_').replace(',', '')}_err_20th_sample_deg", r["mean_200ms"], 0)
        for h in range(HORIZON):
            tb.add_scalars(f"final_{split}/error_vs_horizon_deg",
                           {n.replace(" ", "_"): errors[split][n][:, h].mean().item() for n in compare}, (h + 1) * 10)
        table = pd.DataFrame(results[split]).T.round(3)
        try:
            tb.add_text(f"final_{split}/results", table.to_markdown())
        except ImportError:
            tb.add_text(f"final_{split}/results", "```\n" + table.to_string() + "\n```")
    tb.add_text("final_test/by_regime", "```\n" + by_regime.round(3).to_string() + "\n```")
    tb.add_text("final_test/by_predictability", "```\n" + by_pred.round(3).to_string() + "\n```")
    tb.add_text("ablation_val", "```\n" + abl.round(4).to_string() + "\n```")
    tb.add_text("final_test/bootstrap", "\n".join(f"* {b['comparison']}: [{b['ci95_low_deg']:+.3f}, "
                                                   f"{b['ci95_high_deg']:+.3f}]°" for b in boot))

    # ── export ONNX (steady-state gain frozen into the graph) + checks ──
    print("exporting ONNX …", flush=True)
    import onnx, onnxruntime as ort
    TEST = WIN["test"]
    cpu_f = HighOrderESKF(order, cutoff, dmp); cpu_f.load_state_dict(f.state_dict()); cpu_f.eval(); cpu_f.freeze()
    ctx_model, stream_model = ContextModel(cpu_f, k).eval(), StreamingModel(cpu_f).eval()
    with torch.no_grad():
        export_onnx(ctx_model, (TEST[:1, :CONTEXT].clone(),), out / "model_fp32.onnx", ["context"], ["prediction"])
        export_onnx(stream_model, (TEST[:1, 0].clone(), torch.zeros(1, cpu_f.state_size)),
                    out / "model_streaming_fp32.onnx", ["q_now", "state"], ["prediction", "state_out"])
    ops = sorted({nd.op_type for nd in onnx.load(out / "model_fp32.onnx").graph.node} |
                 {nd.op_type for nd in onnx.load(out / "model_streaming_fp32.onnx").graph.node})
    safe = {"Conv", "MatMul", "Gemm", "LayerNormalization", "BatchNormalization", "Relu", "Gelu", "Add", "Mul",
            "Concat", "Slice", "Reshape"}
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s_ctx = ort.InferenceSession(str(out / "model_fp32.onnx"), so, providers=["CPUExecutionProvider"])
    s_str = ort.InferenceSession(str(out / "model_streaming_fp32.onnx"), so, providers=["CPUExecutionProvider"])
    n_chk = min(200, len(TEST))
    onnx_pred = np.concatenate([s_ctx.run(None, {"context": TEST[i:i + 1, :CONTEXT].numpy()})[0] for i in range(n_chk)])
    torch_pred = preds_test[main_name][:n_chk]
    torch_pred = (torch_pred / torch_pred.norm(dim=-1, keepdim=True)).numpy()
    state = np.zeros((1, cpu_f.state_size), np.float32)
    for t in range(CONTEXT - k, CONTEXT):
        p_stream, state = s_str.run(None, {"q_now": TEST[:1, t].numpy(), "state": state})
    checks = {"max_abs_diff_onnx_vs_torch": float(np.abs(onnx_pred - torch_pred).max()),
              "max_abs_diff_streaming_vs_context": float(np.abs(p_stream - onnx_pred[:1]).max()),
              "onnx_mean_err20_first_test_windows": challenge_error(torch.from_numpy(onnx_pred), TEST[:n_chk, CONTEXT:])[:, -1].mean().item(),
              "torch_mean_err20_first_test_windows": E[main_name][:n_chk, -1].mean().item(),
              "nan_or_inf": bool(not np.isfinite(onnx_pred).all()), "output_shape": list(onnx_pred.shape[1:])}

    def timeit(fn, n=500):
        for _ in range(20): fn()
        ts = []
        for _ in range(n):
            s0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - s0)
        return float(np.median(ts) * 1e3)

    x_ctx, q1 = TEST[:1, :CONTEXT].numpy(), TEST[:1, 0].numpy()
    macs_step, macs_fc = count_macs(cpu_f)
    with torch.no_grad():
        K0, st0, qq = cpu_f.gain(), cpu_f.init_state(1), TEST[:1, 0]
        torch_step_ms = timeit(lambda: cpu_f.predict(*cpu_f.step(qq, st0, K0)[:2]))
    eff = {"parameters": sum(p.numel() for p in cpu_f.parameters() if p.requires_grad),
           "graph_constants": cpu_f.n * cpu_f.n + 7,
           "macs_step": macs_step, "macs_forecast": macs_fc, "macs_context_call": k * macs_step + macs_fc,
           "context_samples": k, "state_size": cpu_f.state_size,
           "onnx_ms_context_call": timeit(lambda: s_ctx.run(None, {"context": x_ctx}), 200),
           "onnx_ms_streaming_step": timeit(lambda: s_str.run(None, {"q_now": q1, "state": state})),
           "torch_ms_streaming_step": torch_step_ms,
           "onnx_size_kb": (out / "model_fp32.onnx").stat().st_size / 1024,
           "onnx_ops": ops, "onnx_ops_outside_planning_doc_safe_list": [o for o in ops if o not in safe]}
    pd.Series({k_: v for k_, v in eff.items() if not isinstance(v, list)}).to_csv(out / "efficiency.csv")
    for k_ in ("parameters", "macs_step", "macs_context_call", "onnx_ms_context_call", "onnx_ms_streaming_step"):
        tb.add_scalar(f"efficiency/{k_}", eff[k_], 0)

    # ── metrics.json, config, package ──
    cfg = {**vars(args), "train_len": train_len, "train_positions": [positions[0], positions[-1]],
           "selected": {"order": order, "lowpass_hz": cutoff, "damping": dmp, "description": cpu_f.describe()},
           "main_name": main_name, "damped_cv": {"beta": beta, "k": kv}, "device": device, "torch": torch.__version__,
           "entropy_thresholds_val": [float(lo_t), float(hi_t)], "context_val": ctx_val, "context": k}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    metrics = {"model": "high-order ESKF", "data": data_info, "results": results, "bootstrap_test": boot,
               "by_regime_test": by_regime.round(4).to_dict(), "by_predictability_test": by_pred.round(4).to_dict(),
               "entropy_error_spearman_test": ent_corr, "ablation_val": abl.round(5).to_dict("records"),
               "efficiency": eff, "onnx_checks": checks,
               "_sample_context": TEST[0, :CONTEXT].numpy()}
    pkg = write_package(args, out, cpu_f, k, metrics, eff, ops, cfg)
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
        lab = abl.config.tolist()
        ax[0].barh(lab, abl.val_err20_deg, color=["#2a7"] + ["#bbb"] * (len(lab) - 1)); ax[0].invert_yaxis()
        ax[0].axvline(base_val_small["damped CV"], color="k", ls=":", label="damped CV (val subset)")
        ax[0].set(xlabel="val error @20th (°)", title="Configurations (validation)"); ax[0].legend(fontsize=8)
        for n in compare:
            ax[1].plot(np.arange(1, HORIZON + 1) * 10, E[n].mean(0), marker=".", label=n)
        ax[1].set(xlabel="horizon (ms)", ylabel="mean error (°)", title="Test: error vs horizon"); ax[1].legend(fontsize=7)
        by_pred[[f"{n} (mean)" for n in compare]].plot.bar(ax=ax[2], rot=0)
        ax[2].set(ylabel="mean error @200 ms (°)", title="Test: by predictability (entropy)"); ax[2].legend(fontsize=6)
        plt.tight_layout(); fig.savefig(out / "fig_benchmark.png", dpi=130)
        tb.add_figure("final_test/benchmark", fig, 0)
    except Exception as e:
        print("figures skipped:", e)
    hp = {k_: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k_, v in vars(args).items() if k_ != "team"}
    tb.add_hparams(hp, {"hparam/val_err20": results["val"][main_name]["mean_200ms"],
                        "hparam/test_err20": results["test"][main_name]["mean_200ms"],
                        "hparam/parameters": eff["parameters"]}, run_name="hparams")
    tb.close()

    lines = [f"# High-order ESKF benchmark — {args.team}", "",
             f"Selected on validation: **{cpu_f.describe()}**. Train {data_info['train_users']:,} users "
             f"({data_info['train_hours']:.0f} h) · validation {data_info['val_users']:,} users · test "
             f"{data_info['test_users']:,} users ({data_info['test_windows']:,} windows, reported once). "
             "Splits are user-disjoint. Metric: mean 2·acos(|q̂·q|) at the 20th sample (200 ms).", ""]
    for split in ("test", "val"):
        t = pd.DataFrame(results[split]).T.sort_values("mean_200ms")
        lines += [f"## {split.upper()}", "", "| model | mean @200 ms (°) | mean @100 ms (°) | median (°) | p95 (°) | vs CV |",
                  "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {n} | {r.mean_200ms:.3f} | {r.mean_100ms:.3f} | {r.median_200ms:.3f} | {r.p95_200ms:.3f} | "
                  f"{r.vs_constant_velocity_pct:+.1f} % |" for n, r in t.iterrows()]
        lines += [""]
    lines += ["## Ablation on validation (paper: derivative order; plus pre-filter and damping)", "",
              "```", abl[["config", "val_err20_deg"]].round(4).to_string(index=False), "```", "",
              "## By predictability (entropy classes, thresholds from validation)", "",
              "```", by_pred.round(3).to_string(), "```",
              f"Spearman correlation entropy ↔ error (test): {ent_corr:.3f}", "",
              "Per-user bootstrap on TEST (95 % CI of other − ESKF tuned; > 0 means ours is better):", ""]
    lines += [f"* {b['comparison']}: [{b['ci95_low_deg']:+.3f}, {b['ci95_high_deg']:+.3f}]° "
              f"{'✓ significant' if b['significant'] else '· not significant'}" for b in boot]
    lines += ["", f"Trainable parameters {eff['parameters']:,} (+{eff['graph_constants']} constants) · "
                  f"MACs/streaming step {eff['macs_step'] + eff['macs_forecast']:,} · "
                  f"ONNX {eff['onnx_ms_context_call']:.3f} ms/call ({k}-sample context), "
                  f"{eff['onnx_ms_streaming_step']:.4f} ms/streaming step (CPU, 1 thread)",
              f"Operators outside the planning doc's safe list: {eff['onnx_ops_outside_planning_doc_safe_list']}",
              f"ONNX checks: {checks}", "", f"Package: `{zpath}`", "",
              f"TensorBoard: `tensorboard --logdir {out / 'tensorboard'}`", "", "![](fig_benchmark.png)"]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    t = pd.DataFrame(results["test"]).T.sort_values("mean_200ms")
    print("\nTEST (held-out users):")
    print(t[["mean_200ms", "mean_100ms", "median_200ms", "p95_200ms", "vs_constant_velocity_pct"]].round(3).to_string())
    print("\nby predictability:\n" + by_pred.round(3).to_string())
    print("\nbootstrap:", *[f"{b['comparison']}: [{b['ci95_low_deg']:+.3f}, {b['ci95_high_deg']:+.3f}]" for b in boot], sep="\n  ")
    print(f"\nselected {cpu_f.describe()} | params {eff['parameters']} | ONNX {eff['onnx_ms_context_call']:.3f} ms/call | "
          f"package test {'OK' if checks['package_run_inference_ok'] else 'FAILED'}")
    print(f"everything saved in {out.resolve()}  |  submission: {zpath}")
    print(f"TensorBoard: tensorboard --logdir {(out / 'tensorboard').resolve()}")


if __name__ == "__main__":
    main()
