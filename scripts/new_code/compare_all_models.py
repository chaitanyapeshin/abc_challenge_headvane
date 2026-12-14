#!/usr/bin/env python
"""
compare_all.py — one fair comparison of every head-pose predictor for the 9th ABC Challenge.

    python compare_all.py                                   # finds runs/* automatically
    python compare_all.py --runs runs/gru runs/tcn runs/lstm runs/ssm runs/eskf runs/kalmannet
    python compare_all.py --max-windows 0                   # all test windows (slower)
    python compare_all.py --exclude eskf                    # leave a run out

Order of the comparison:
    last orientation → constant velocity → damped velocity → GRU → TCN → LSTM → SSM → EKF (high-order ESKF) → KalmanNet

Why this script and not the trainers' own tables: every trainer drew its own sample of test windows. Here ALL
models are scored on the SAME test windows (held-out users, from one cache), through the SAME files the
organisers will run — each run's packaged `model_fp32.onnx` — on the same CPU, single thread. So accuracy,
latency and parameters are directly comparable.

Writes to --out (default comparison/):
    comparison.md         the table + plain-language reading guide
    comparison.csv        one row per model (accuracy, efficiency, challenge-style rank score)
    per_horizon.csv       mean error at each of the 20 future samples
    by_regime.csv         error by head speed at prediction time
    by_predictability.csv error by entropy class (easy / medium / hard), as in Zhong et al. 2025
    bootstrap.csv         per-user 95 % intervals: every model vs damped velocity and vs the best model
    fig_comparison.png
Needs only numpy, pandas, onnxruntime (and matplotlib for the figure) — no PyTorch.
"""
import argparse, json, math, sys, time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

FS, DT, CONTEXT, HORIZON = 100, 0.01, 400, 20
ORDER = ["last orientation", "constant velocity", "damped velocity", "GRU", "TCN", "LSTM", "SSM", "Transformer", "PoseGRT",
         "EKF (high-order ESKF)", "KalmanNet"]
CANON = {"GRU": "GRU", "TCN": "TCN", "LSTM": "LSTM", "SSM": "SSM", "Transformer": "Transformer", "PoseGRT": "PoseGRT", "high-order ESKF": "EKF (high-order ESKF)",
         "KalmanNet": "KalmanNet"}
SAFE_OPS = {"Conv", "MatMul", "Gemm", "LayerNormalization", "BatchNormalization", "Relu", "Gelu", "Add", "Mul",
            "Concat", "Slice", "Reshape"}
WEIGHTS = {"accuracy": 0.40, "latency": 0.30, "parameters": 0.10}          # innovation (20 %) is judged on the paper


# ─────────────────────────── quaternion maths (numpy, w,x,y,z) ───────────────────────────
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], -1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qexp(phi):
    a = (phi * phi).sum(-1, keepdims=True)
    return np.concatenate([1 - a / 8 + a * a / 384, phi * (0.5 - a / 48 + a * a / 3840)], -1)


def angular_velocity(q_prev, q_now):
    dq = qmul(qconj(q_prev), q_now)
    return 2 * dq[..., :1] * dq[..., 1:] * FS


def challenge_error(q_pred, q_true):
    """OFFICIAL metric: 2·acos(|q̂·q|) in degrees, both unit-normalised."""
    q_pred = q_pred / np.linalg.norm(q_pred, axis=-1, keepdims=True)
    q_true = q_true / np.linalg.norm(q_true, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((q_pred * q_true).sum(-1)), 0, 1)))


def damped_velocity(ctx, beta, k):
    q, w = ctx[:, -1], angular_velocity(ctx[:, -1 - k], ctx[:, -1]) / k
    out = []
    for _ in range(HORIZON):
        w = w * beta
        q = qmul(q, qexp(w * DT)); out.append(q)
    return np.stack(out, 1)


# ─────────────────────────── predictability (entropy), as in Zhong et al. 2025 ───────────────────────────
def lz_entropy(symbols):
    s = bytes(symbols); T = len(s); total = 0.0
    for t in range(T):
        lam = 1
        while t + lam <= T and s[t:t + lam] in s[:t]:
            lam += 1
        total += math.log2(T / lam)
    return total / T


def window_entropy(q, bin_deg=5.0):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy, fz = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    yaw = np.degrees(np.unwrap(np.arctan2(fx, fz)))
    pitch = np.degrees(np.arcsin(np.clip(fy, -1, 1)))
    cells = list(zip(np.floor((yaw - yaw[0]) / bin_deg).astype(int), np.floor(pitch / bin_deg).astype(int)))
    ids = {}
    return lz_entropy([ids.setdefault(c, len(ids) % 256) for c in cells])


# ─────────────────────────── helpers ───────────────────────────
def find_cache(work, explicit):
    if explicit:
        return Path(explicit)
    caches = [p.parent for p in Path(work).glob("cache_*/meta.json")]
    full = [c for c in caches if "smoke" not in c.name] or caches
    if not full:
        sys.exit(f"no cache found under {work}/ — run one of the trainers first (or pass --cache)")
    return max(full, key=lambda c: (c / "meta.json").stat().st_mtime)


def find_runs(explicit):
    runs = [Path(r) for r in explicit] if explicit else sorted(p.parent for p in Path("runs").glob("*/model_fp32.onnx"))
    return [r for r in runs if (r / "metrics.json").exists() and (r / "model_fp32.onnx").exists()]


def user_bootstrap(err_a, err_b, users, n=1000, seed=0):
    d = pd.Series(err_b - err_a).groupby(users).agg(["sum", "count"])
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        diffs.append(s["sum"].sum() / s["count"].sum())
    return np.percentile(diffs, [2.5, 97.5])


def rank_score(values):
    """Rank-normalise to [0, 1]: 0 = best (lowest value) among the candidates."""
    r = pd.Series(values).rank(method="average")
    return (r - 1) / max(len(r) - 1, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", help="run folders (default: every runs/* with a model_fp32.onnx)")
    ap.add_argument("--exclude", nargs="*", default=[], help="run folder names to leave out, e.g. --exclude eskf")
    ap.add_argument("--work", default="work", help="cache folder used by the trainers")
    ap.add_argument("--cache", help="specific cache folder (default: newest full cache in --work)")
    ap.add_argument("--max-windows", type=int, default=10000, help="test windows to use (0 = all)")
    ap.add_argument("--no-entropy", action="store_true", help="skip the predictability analysis")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="comparison")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ── common test set: held-out users from one cache ──
    cache = find_cache(args.work, args.cache)
    meta = json.loads((cache / "meta.json").read_text())
    W = np.array(np.memmap(cache / "test.bin", dtype=np.float32, mode="r", shape=(meta["n_test"], CONTEXT + HORIZON, 4)))
    users = np.array(meta["owner_test"])
    if args.max_windows and len(W) > args.max_windows:
        pick = np.sort(np.random.default_rng(args.seed).choice(len(W), args.max_windows, replace=False))
        W, users = W[pick], users[pick]
    W64 = W.astype(np.float64)
    ctx, truth = W64[:, :CONTEXT], W64[:, CONTEXT:]
    print(f"test set: {len(W):,} windows from {len(np.unique(users)):,} held-out users  (cache {cache})", flush=True)

    runs = [r for r in find_runs(args.runs) if r.name not in set(args.exclude)]
    print("runs:", ", ".join(str(r) for r in runs) or "none", flush=True)

    # ── baselines ──
    beta, kv = 0.95, 1
    for r in runs:
        cfg = json.loads((r / "config.json").read_text()) if (r / "config.json").exists() else {}
        if "damped_cv" in cfg:
            beta, kv = cfg["damped_cv"]["beta"], cfg["damped_cv"]["k"]; break
    errors, info = {}, {}
    errors["last orientation"] = challenge_error(np.repeat(ctx[:, -1:], HORIZON, 1), truth)
    errors["constant velocity"] = challenge_error(damped_velocity(ctx, 1.0, 1), truth)
    errors["damped velocity"] = challenge_error(damped_velocity(ctx, beta, kv), truth)
    info["last orientation"] = {"parameters": 0, "macs_per_call": 0, "context": 1, "kind": "baseline"}
    info["constant velocity"] = {"parameters": 0, "macs_per_call": HORIZON * 30 + 20, "context": 2, "kind": "baseline"}
    info["damped velocity"] = {"parameters": 2, "macs_per_call": HORIZON * 33 + 20, "context": kv + 1, "kind": "baseline",
                               "note": f"β={beta}, k={kv} (tuned on train users)"}

    # ── every run: its packaged ONNX, on the same windows ──
    import onnx, onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    for r in runs:
        M = json.loads((r / "metrics.json").read_text())
        cfg = json.loads((r / "config.json").read_text()) if (r / "config.json").exists() else {}
        name = CANON.get(M.get("model", "KalmanNet"), M.get("model", r.name))
        if name in errors or r.name not in (name.lower(), "eskf", "kalmannet"):
            name = f"{name} [{r.name}]"                      # variants, e.g. "GRU [gru_aux]"
        sess = ort.InferenceSession(str(r / "model_fp32.onnx"), so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        preds, times = np.empty((len(W), HORIZON, 4), np.float32), []
        t0 = time.time()
        for i in range(len(W)):
            s0 = time.perf_counter()
            preds[i] = sess.run(None, {inp: W[i:i + 1, :CONTEXT]})[0][0]
            times.append(time.perf_counter() - s0)
            if (i + 1) % 2000 == 0:
                print(f"  {name}: {i + 1:,}/{len(W):,} windows ({time.time() - t0:.0f}s)", flush=True)
        errors[name] = challenge_error(preds.astype(np.float64), truth)
        eff = M.get("efficiency", {})
        ops = sorted({n.op_type for n in onnx.load(r / "model_fp32.onnx").graph.node})
        info[name] = {"parameters": eff.get("parameters"), "macs_per_call": eff.get("macs_context_call", eff.get("macs_per_call")),
                      "context": cfg.get("context"), "kind": "model", "onnx_ms_per_call": float(np.median(times) * 1e3),
                      "onnx_ms_p95": float(np.percentile(times, 95) * 1e3), "run": str(r),
                      "onnx_ops_outside_safe_list": len([o for o in ops if o not in SAFE_OPS]),
                      "nan_or_inf": bool(not np.isfinite(preds).all())}
        print(f"{name:24s} mean@200ms {errors[name][:, -1].mean():.3f}°  |  {info[name]['onnx_ms_per_call']:.3f} ms/call", flush=True)

    names = [n for n in ORDER if n in errors] + [n for n in errors if n not in ORDER]

    # ── main table ──
    cv, dv = errors["constant velocity"][:, -1].mean(), errors["damped velocity"][:, -1].mean()
    rows = []
    for n in names:
        e = errors[n]
        rows.append({"model": n, "mean @200 ms (SCORE, °)": e[:, -1].mean(), "mean @100 ms (°)": e[:, 9].mean(),
                     "median @200 ms (°)": np.median(e[:, -1]), "p95 @200 ms (°)": np.percentile(e[:, -1], 95),
                     "vs constant velocity": (e[:, -1].mean() / cv - 1) * 100,
                     "vs damped velocity": (e[:, -1].mean() / dv - 1) * 100,
                     "parameters": info[n].get("parameters"), "MACs per call": info[n].get("macs_per_call"),
                     "ONNX ms/call (this CPU)": info[n].get("onnx_ms_per_call"), "context (samples)": info[n].get("context"),
                     "ops outside safe list": info[n].get("onnx_ops_outside_safe_list")})
    table = pd.DataFrame(rows).set_index("model")

    # challenge-style rank score among the submittable ONNX models (innovation excluded)
    cand = [n for n in names if info[n]["kind"] == "model"]
    if len(cand) >= 2:
        acc = rank_score({n: table.loc[n, "mean @200 ms (SCORE, °)"] for n in cand})
        lat = rank_score({n: table.loc[n, "ONNX ms/call (this CPU)"] for n in cand})
        par = rank_score({n: table.loc[n, "parameters"] for n in cand})
        score = (WEIGHTS["accuracy"] * acc + WEIGHTS["latency"] * lat + WEIGHTS["parameters"] * par) / sum(WEIGHTS.values())
        table["rank score (0 = best)"] = pd.Series(score)
    table.to_csv(out / "comparison.csv")

    pd.DataFrame({n: errors[n].mean(0) for n in names},
                 index=pd.Index(np.arange(1, HORIZON + 1) * 10, name="horizon_ms")).to_csv(out / "per_horizon.csv")
    speed = np.degrees(np.linalg.norm(angular_velocity(ctx[:, -2], ctx[:, -1]), axis=-1))
    bands = pd.cut(speed, [0, 5, 50, 150, np.inf], labels=["still <5°/s", "slow 5–50", "moving 50–150", "fast >150"], right=False)
    by_regime = pd.DataFrame({n: errors[n][:, -1] for n in names}).groupby(bands, observed=False).mean()
    by_regime.insert(0, "share_%", pd.Series(bands).value_counts(normalize=True, sort=False).values * 100)
    by_regime.to_csv(out / "by_regime.csv")

    by_pred = None
    if not args.no_entropy:
        print("computing motion entropy …", flush=True)
        ctx_mp = mp.get_context("fork") if sys.platform != "win32" else mp.get_context("spawn")
        with ctx_mp.Pool(args.workers) as pool:
            ent = np.array(pool.map(window_entropy, list(ctx[:, ::4]), chunksize=256))
        lo, hi = np.quantile(ent, [1 / 3, 2 / 3])
        cls = pd.Categorical(np.where(ent <= lo, "easy", np.where(ent <= hi, "medium", "hard")),
                             categories=["easy", "medium", "hard"], ordered=True)
        by_pred = pd.DataFrame({n: errors[n][:, -1] for n in names}).groupby(cls, observed=False).mean()
        by_pred.to_csv(out / "by_predictability.csv")

    best = table["mean @200 ms (SCORE, °)"].idxmin()
    boot = []
    for n in names:
        if n != "damped velocity":
            lo_, hi_ = user_bootstrap(errors[n][:, -1], errors["damped velocity"][:, -1], users)
            boot.append({"comparison": f"damped velocity − {n}", "ci95_low": lo_, "ci95_high": hi_,
                         "verdict": "better than damped velocity" if lo_ > 0 else "worse than damped velocity" if hi_ < 0 else "no clear difference"})
        if n != best:
            lo_, hi_ = user_bootstrap(errors[best][:, -1], errors[n][:, -1], users)
            boot.append({"comparison": f"{n} − {best} (best)", "ci95_low": lo_, "ci95_high": hi_,
                         "verdict": f"{best} clearly better" if lo_ > 0 else "no clear difference"})
    boot = pd.DataFrame(boot); boot.to_csv(out / "bootstrap.csv", index=False)

    # ── figure ──
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(16, 10))
        vals = table["mean @200 ms (SCORE, °)"]
        colors = ["#bbb" if info[n]["kind"] == "baseline" else ("#2a7" if n == best else "#4C72B0") for n in names]
        bars = ax[0, 0].barh(names, vals, color=colors); ax[0, 0].invert_yaxis(); ax[0, 0].bar_label(bars, fmt="%.2f°")
        ax[0, 0].set(xlabel="mean error at 200 ms (°) — lower is better", title="Accuracy on the same TEST windows")
        for n in names:
            ax[0, 1].plot(np.arange(1, HORIZON + 1) * 10, errors[n].mean(0), marker=".", label=n,
                          ls="--" if info[n]["kind"] == "baseline" else "-")
        ax[0, 1].set(xlabel="horizon (ms)", ylabel="mean error (°)", title="Error vs how far ahead"); ax[0, 1].legend(fontsize=7)
        for n in cand:
            p = table.loc[n, "parameters"] or 1
            ax[1, 0].scatter(table.loc[n, "ONNX ms/call (this CPU)"], vals[n], s=30 + 300 * np.log10(p + 1) / 6, alpha=0.7)
            ax[1, 0].annotate(f"{n}\n{int(p):,} params", (table.loc[n, "ONNX ms/call (this CPU)"], vals[n]), fontsize=7)
        ax[1, 0].axhline(dv, color="gray", ls=":", label="damped velocity"); ax[1, 0].set_xscale("log")
        ax[1, 0].set(xlabel="ONNX latency per call (ms, log) — lower is better", ylabel="mean error @200 ms (°)",
                     title="Accuracy vs latency (bubble ~ parameters)"); ax[1, 0].legend(fontsize=8)
        by_regime.drop(columns="share_%").T.plot.barh(ax=ax[1, 1]); ax[1, 1].invert_yaxis()
        ax[1, 1].set(xlabel="mean error @200 ms (°)", title="By head speed at prediction time"); ax[1, 1].legend(fontsize=7)
        plt.tight_layout(); fig.savefig(out / "fig_comparison.png", dpi=120)
    except Exception as e:
        print("figure skipped:", e)

    # ── report ──
    fmt = table.copy()
    for c in fmt.columns:
        if c.startswith("vs "):
            fmt[c] = fmt[c].map(lambda v: f"{v:+.1f} %")
        elif c in ("parameters", "MACs per call", "context (samples)", "ops outside safe list"):
            fmt[c] = fmt[c].map(lambda v: "—" if v is None or pd.isna(v) else f"{int(v):,}")
        else:
            fmt[c] = fmt[c].map(lambda v: "—" if v is None or pd.isna(v) else f"{v:.3f}")
    head = "| model | " + " | ".join(fmt.columns) + " |\n|---|" + "---:|" * len(fmt.columns)
    body = "\n".join(f"| {n} | " + " | ".join(str(v) for v in r) + " |" for n, r in fmt.iterrows())
    L = ["# Model comparison — 9th ABC Challenge head-pose prediction", "",
         f"All models scored on the **same {len(W):,} test windows** from **{len(np.unique(users)):,} held-out users** "
         f"(never used for training or model selection), through each run's packaged `model_fp32.onnx`, on this CPU "
         "with 1 thread. Score = mean of 2·acos(|q̂·q|) at the 20th predicted sample (200 ms ahead).", "",
         head, body, "",
         "## How to read it", "",
         "* **mean @200 ms** is what the challenge scores for accuracy (40 %) — **lower is better**.",
         "* **vs damped velocity** is the honest bar: damped velocity is a 2-number baseline any team can build. "
         "A learned model is only worth its cost if it beats it clearly (see the bootstrap lines below).",
         "* **ONNX ms/call** and **parameters** feed the latency (30 %) and parameter (10 %) criteria — **lower is better**. "
         "Latency here is this machine's CPU; the organisers' XR hardware is slower, but the ranking usually holds.",
         "* **rank score** imitates the challenge: each criterion ranked among our models (0 = best), weighted 40/30/10. "
         "Innovation (20 %) is judged from the paper and is not included. The lowest rank score is the strongest "
         "submission candidate *among these models*; the real ranking depends on the other teams.", ""]
    if "rank score (0 = best)" in table:
        rs = table["rank score (0 = best)"].dropna().sort_values()
        L += [f"**Best by rank score:** {rs.index[0]} ({rs.iloc[0]:.2f}). **Most accurate:** {best} "
              f"({table.loc[best, 'mean @200 ms (SCORE, °)']:.3f}°).", ""]
    L += ["## Is the difference real? (per-user bootstrap, 95 % intervals in degrees)", ""]
    L += [f"* {b.comparison}: [{b.ci95_low:+.3f}, {b.ci95_high:+.3f}] → {b.verdict}" for b in boot.itertuples()]
    L += ["", "## Error by head speed", "", "```", by_regime.round(3).to_string(), "```"]
    if by_pred is not None:
        L += ["", "## Error by predictability (entropy classes, Zhong et al. 2025)", "", "```", by_pred.round(3).to_string(), "```"]
    L += ["", "![](fig_comparison.png)", ""]
    for n in names:
        if info[n].get("note"):
            L.append(f"* {n}: {info[n]['note']}")
        if info[n].get("nan_or_inf"):
            L.append(f"* ⚠ {n} produced NaN/Inf on some windows")
    (out / "comparison.md").write_text("\n".join(L) + "\n")

    show = table[["mean @200 ms (SCORE, °)", "vs damped velocity", "parameters", "ONNX ms/call (this CPU)"] +
                 (["rank score (0 = best)"] if "rank score (0 = best)" in table else [])]
    print("\n" + show.round(3).to_string())
    print(f"\nmost accurate: {best}")
    print(f"saved in {out.resolve()}  (comparison.md, comparison.csv, fig_comparison.png, …)")


if __name__ == "__main__":
    main()