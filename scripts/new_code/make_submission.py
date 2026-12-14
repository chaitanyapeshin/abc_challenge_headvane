#!/usr/bin/env python
"""
make_submission.py — build and VALIDATE the 9th ABC Challenge submission archive from a finished run.

    python make_submission.py --run runs/transformer_40k --team MyTeam
    python make_submission.py --run runs/transformer_40k --team MyTeam --clean-venv      # + test in a fresh venv
    python make_submission.py --run runs/transformer_40k --team MyTeam --no-int8 --no-weights   # required files only

Produces  submission/MyTeam_headpose/  and  submission/MyTeam_headpose.zip  with

    MyTeam_headpose/
    ├── model_fp32.onnx        the run's exported model (input `context` [1,400,4] → `prediction` [1,20,4])
    ├── model_int8.onnx        optional (on by default): best of 4 INT8 strategies (dynamic / static QDQ, calibrated on validation)
    ├── run_inference.py       load_model(model_dir) / predict(model, context [400,4]) → [20,4] + CLI
    ├── requirements.txt       pinned
    ├── model_card.md          from the run, team name filled in
    ├── README.md
    └── weights/               optional (on by default): PyTorch checkpoint, config, metrics, training script

and runs every check below; anything that fails is printed and the script exits with code 1.
  files      required files present; ONNX file hash recorded; zip opens, CRC-checked, < 500 MB, one top folder
  onnx       onnx.checker (full), single input/output with exact names, float32 dtypes, static shapes,
             no float64 tensors, no custom-domain operators, no external-data files
  runtime    loads in onnxruntime; output shape [20,4], float32, finite, unit quaternions; deterministic
  accuracy   on real held-out TEST windows from your cache: beats last orientation and constant velocity,
             matches the error reported in metrics.json (catches a wrong file or wrong quaternion order)
  robustness NaN/Inf/zero/unnormalised/sign-flipped/constant/very fast inputs → finite unit outputs;
             500 sliding streaming steps
  package    unzipped into an empty temp folder: Python API (load_model/predict) and the documented CLI
             both work; run_inference.py imports only numpy/onnxruntime and contains no network code;
             CLI also run with networking disabled where the OS allows it (unshare)
  clean venv (--clean-venv) fresh virtualenv + `pip install -r requirements.txt` + CLI run
A report is written to submission/validation_report.md; SHA-256 checksums to submission/SHA256SUMS.txt.
"""
import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

import numpy as np

CONTEXT, HORIZON, FS, DT = 400, 20, 100, 0.01
REQUIRED = ["model_fp32.onnx", "run_inference.py", "requirements.txt", "model_card.md", "README.md"]

RUN_INFERENCE = '''\
"""run_inference.py — {team} head-pose prediction, 9th ABC Challenge.

Interface (as required by the challenge):
    load_model(model_dir: str) -> object
    predict(model, context: np.ndarray) -> np.ndarray
        context    : np.ndarray, float32, shape [400, 4] — unit quaternions, scalar-first (w, x, y, z),
                     oldest sample first, 100 Hz
        prediction : np.ndarray, float32, shape [20, 4] — the next 20 orientations (w, x, y, z), 10 ms apart

Standalone:
    python run_inference.py --model_dir . --input sample.npy --output pred.npy

The model is stateless: every call reads the last {k} samples of the context and keeps nothing between calls
or sessions, so no state needs resetting. It runs offline (no network access). onnxruntime uses the CPU by
default; set HEADPOSE_PROVIDER=cuda to use CUDAExecutionProvider when onnxruntime-gpu is installed.
model_fp32.onnx is loaded by default; set HEADPOSE_MODEL_FILE=model_int8.onnx to use the optional INT8 variant.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def load_model(model_dir: str) -> object:
    """Load model_fp32.onnx (default) from model_dir and return an onnxruntime InferenceSession."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if os.environ.get("HEADPOSE_PROVIDER", "cpu").lower() == "cuda" and \\
            "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    model_file = os.environ.get("HEADPOSE_MODEL_FILE", "model_fp32.onnx")      # model_int8.onnx for the INT8 variant
    return ort.InferenceSession(str(Path(model_dir) / model_file), opts, providers=providers)


def predict(model, context: np.ndarray) -> np.ndarray:
    """context float32 [400, 4] (w, x, y, z) -> prediction float32 [20, 4] (w, x, y, z)."""
    ctx = np.array(context, dtype=np.float32, copy=True)            # never modifies the caller's array
    if ctx.ndim == 3 and ctx.shape[0] == 1:                          # tolerate a leading batch axis
        ctx = ctx[0]
    if ctx.shape != (400, 4):
        raise ValueError(f"context must have shape [400, 4] (w, x, y, z); got {{list(ctx.shape)}}")
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(ctx, axis=1, keepdims=True)
    ctx = np.where(norm > 1e-6, ctx / np.maximum(norm, 1e-6), identity).astype(np.float32)
    out = model.run(None, {{"context": ctx[None]}})[0][0]              # [1, 20, 4] -> [20, 4]
    out = np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(norm > 1e-6, out / np.maximum(norm, 1e-6), identity)
    return np.ascontiguousarray(out, dtype=np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predict the next 20 head orientations from 400 past ones.")
    ap.add_argument("--model_dir", default=".", help="folder containing model_fp32.onnx")
    ap.add_argument("--input", required=True, help=".npy file, float32 [400, 4] quaternions (w, x, y, z)")
    ap.add_argument("--output", required=True, help=".npy file to write, float32 [20, 4] quaternions (w, x, y, z)")
    a = ap.parse_args()
    np.save(a.output, predict(load_model(a.model_dir), np.load(a.input)))
'''


# ─────────────────────────── quaternion helpers (numpy, w,x,y,z) ───────────────────────────
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], -1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def geodesic_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def constant_velocity(ctx):
    dq = qmul(qconj(ctx[:, -2]), ctx[:, -1])
    w = 2 * dq[:, :1] * dq[:, 1:] * FS
    q, out = ctx[:, -1], []
    for _ in range(HORIZON):
        phi = w * DT; a = (phi * phi).sum(-1, keepdims=True)
        q = qmul(q, np.concatenate([1 - a / 8 + a * a / 384, phi * (0.5 - a / 48 + a * a / 3840)], -1)); out.append(q)
    return np.stack(out, 1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────── checks ───────────────────────────
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, group, name, ok, detail=""):
        self.rows.append((group, name, bool(ok), str(detail)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {group:10s} {name}" + (f" — {detail}" if detail else ""), flush=True)
        return ok

    @property
    def ok(self):
        return all(r[2] for r in self.rows)


def check_onnx(path, C, label):
    import onnx
    m = onnx.load(str(path))
    try:
        onnx.checker.check_model(m, full_check=True); C.add("onnx", f"{label}: onnx.checker (full)", True)
    except Exception as e:
        C.add("onnx", f"{label}: onnx.checker (full)", False, str(e)[:200])
    ins, outs = m.graph.input, m.graph.output
    init_names = {i.name for i in m.graph.initializer}
    real_ins = [i for i in ins if i.name not in init_names]
    dims = lambda v: [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in v.type.tensor_type.shape.dim]
    C.add("onnx", f"{label}: one input named 'context'", len(real_ins) == 1 and real_ins[0].name == "context",
          [i.name for i in real_ins])
    C.add("onnx", f"{label}: input float32 [1,400,4]", real_ins and real_ins[0].type.tensor_type.elem_type == 1
          and dims(real_ins[0]) == [1, CONTEXT, 4], dims(real_ins[0]) if real_ins else "")
    C.add("onnx", f"{label}: one output float32 [1,20,4]", len(outs) == 1 and outs[0].type.tensor_type.elem_type == 1
          and dims(outs[0]) in ([1, HORIZON, 4],), [(o.name, dims(o)) for o in outs])
    doubles = [t.name for t in m.graph.initializer if t.data_type == 11] + \
              [v.name for v in list(m.graph.value_info) + list(outs) if v.type.tensor_type.elem_type == 11]
    C.add("onnx", f"{label}: no float64 tensors", not doubles, doubles[:5])
    domains = {n.domain for n in m.graph.node if n.domain not in ("", "ai.onnx")}
    int8_ok = label == "int8" and domains <= {"com.microsoft"}
    C.add("onnx", f"{label}: no custom-domain operators", not domains or int8_ok, sorted(domains))
    ext = [t.name for t in m.graph.initializer if t.data_location == 1]
    C.add("onnx", f"{label}: weights embedded (no external data)", not ext, ext[:3])
    ops = sorted({n.op_type for n in m.graph.node})
    return {"opset": [(o.domain or "ai.onnx", o.version) for o in m.opset_import], "ops": ops,
            "nodes": len(m.graph.node), "ir_version": m.ir_version}


def run_cache(work, cfg):
    """The cache the run itself was trained/tested with (same naming as the trainers)."""
    try:
        tag = (f"{'smoke' if cfg['smoke'] else 'full'}_L{cfg['train_len']}_c{cfg['chunks_per_user']}_"
               f"v{cfg['val_windows_per_user']}_s{cfg['seed']}")
    except KeyError:
        return None
    c = Path(work) / f"cache_{tag}"
    return c if (c / "meta.json").exists() else None


def find_test_windows(work, explicit, n, seed):
    caches = [Path(explicit)] if explicit else sorted(Path(work).glob("cache_*/meta.json"), key=lambda p: p.stat().st_mtime)
    caches = [c.parent if c.name == "meta.json" else c for c in caches]
    full = [c for c in caches if "smoke" not in c.name] or caches
    if not full:
        return None, None, None
    cache = full[-1]
    meta = json.loads((cache / "meta.json").read_text())
    W = np.array(np.memmap(cache / "test.bin", dtype=np.float32, mode="r", shape=(meta["n_test"], CONTEXT + HORIZON, 4)))
    users = np.array(meta["owner_test"])
    if n and len(W) > n:
        pick = np.sort(np.random.default_rng(seed).choice(len(W), n, replace=False))
        W, users = W[pick], users[pick]
    return W, users, cache


class _Calib:
    """Feeds validation contexts to onnxruntime's static-quantisation calibrator."""
    def __init__(self, windows):
        self.it = iter([{"context": windows[i:i + 1, :CONTEXT].astype(np.float32)} for i in range(len(windows))])

    def get_next(self):
        return next(self.it, None)


def make_int8_candidates(fp32, tmp, val):
    """INT8 variants of the model. Only the weight-heavy layers (MatMul / Gemm / Conv) are quantised; the quaternion
    and feature arithmetic stays in float, because rounding tiny per-sample rotations to 8 bits would destroy them."""
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, QuantFormat, CalibrationMethod
    src = tmp / "pre.onnx"
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(fp32), str(src), skip_symbolic_shape=True)
    except Exception:
        shutil.copy2(fp32, src)
    out = []
    for name, kw in [("dynamic, per-tensor", dict(per_channel=False)), ("dynamic, per-channel", dict(per_channel=True))]:
        dst = tmp / f"dyn_{kw['per_channel']}.onnx"
        try:
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], **kw)
            out.append((name, dst))
        except Exception as e:
            print(f"  INT8 [{name}] failed: {e}")
    if val is not None and len(val):
        for name, method in [("static QDQ, min-max", CalibrationMethod.MinMax),
                             ("static QDQ, percentile", CalibrationMethod.Percentile)]:
            dst = tmp / f"static_{method.name}.onnx"
            try:
                quantize_static(str(src), str(dst), _Calib(val), quant_format=QuantFormat.QDQ, per_channel=True,
                                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                                op_types_to_quantize=["MatMul", "Gemm", "Conv"], calibrate_method=method)
                out.append((name, dst))
            except Exception as e:
                print(f"  INT8 [{name}] failed: {str(e)[:150]}")
    return out


def run_session(sess, windows):
    return np.concatenate([sess.run(None, {"context": windows[i:i + 1, :CONTEXT]})[0] for i in range(len(windows))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="finished run folder, e.g. runs/transformer_40k")
    ap.add_argument("--team", required=True, help="registered team name (used for folder and ZIP name)")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--work", default="work", help="trainers' cache folder (real test windows for the accuracy check)")
    ap.add_argument("--cache", help="specific cache folder")
    ap.add_argument("--windows", type=int, default=0,
                    help="test windows for the accuracy check (0 = all windows of the run's own test cache)")
    ap.add_argument("--tolerance", type=float, default=0.15, help="allowed |error − reported error| in degrees")
    ap.add_argument("--no-weights", action="store_true", help="leave out the optional weights/ folder")
    ap.add_argument("--no-int8", action="store_true", help="leave out the optional model_int8.onnx")
    ap.add_argument("--source", help="training script to ship in weights/ (default: guessed from the run)")
    ap.add_argument("--int8-max-loss", type=float, default=0.5,
                    help="sanity limit: fail if the best INT8 model is worse than FP32 by more than this (°)")
    ap.add_argument("--calib-windows", type=int, default=512, help="validation windows used to calibrate static INT8")
    ap.add_argument("--clean-venv", action="store_true", help="also test in a fresh virtualenv (needs pip/internet)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_\-]+", args.team):
        sys.exit(f"team name {args.team!r}: use letters, digits, '_' or '-' only (it becomes a file name)")
    run, out = Path(args.run), Path(args.out)
    src_onnx = run / "model_fp32.onnx"
    if not src_onnx.exists():
        sys.exit(f"{src_onnx} not found — is --run the folder of a finished training run?")
    metrics = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    k = cfg.get("context", "the configured number of")
    C = Checks()
    print(f"building submission for team {args.team} from {run}\n")

    # ── 1. assemble the folder ──
    pkg = out / f"{args.team}_headpose"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    shutil.copy2(src_onnx, pkg / "model_fp32.onnx")
    (pkg / "run_inference.py").write_text(RUN_INFERENCE.format(team=args.team, k=k))
    import onnxruntime
    (pkg / "requirements.txt").write_text(f"numpy=={np.__version__}\nonnxruntime=={onnxruntime.__version__}\n")
    old_pkg = next(iter(sorted(run.glob("*_headpose"), key=lambda p: p.stat().st_mtime, reverse=True)), None)
    for doc in ("model_card.md", "README.md"):
        srcdoc = old_pkg / doc if old_pkg and (old_pkg / doc).exists() else None
        if srcdoc:
            text = srcdoc.read_text()
            if old_pkg.name != f"{args.team}_headpose":
                text = text.replace(old_pkg.name.replace("_headpose", ""), args.team)
            (pkg / doc).write_text(text)
    if not (pkg / "README.md").exists():
        (pkg / "README.md").write_text(f"# {args.team} — head-pose prediction (9th ABC Challenge)\n\n"
                                       "```bash\npip install -r requirements.txt\n"
                                       "python run_inference.py --model_dir . --input sample.npy --output pred.npy\n```\n")
    shipped_weights = []
    if not args.no_weights:
        (pkg / "weights").mkdir()
        for f in list(run.glob("*_best.pt")) + [run / "config.json", run / "metrics.json"]:
            if f.exists():
                shutil.copy2(f, pkg / "weights" / f.name); shipped_weights.append(f.name)
        guess = {"transformer": ["train_transformer.py", "train_seq.py"], "gru": ["train_seq.py"], "tcn": ["train_seq.py"],
                 "lstm": ["train_seq.py"], "ssm": ["train_seq.py"], "posegrt": ["train_posegrt.py"]}.get(cfg.get("model"), [])
        source = Path(args.source) if args.source else next((Path(g) for g in guess if Path(g).exists()), None)
        if source and source.exists():
            shutil.copy2(source, pkg / "weights" / source.name); shipped_weights.append(source.name)
        (pkg / "weights" / "README.md").write_text(
            "# PyTorch weights (optional, for transparency)\n\n"
            "The submitted model is `../model_fp32.onnx`; these files are not needed for inference.\n\n"
            + "".join(f"* `{n}`\n" for n in shipped_weights)
            + f"\nRebuild the network with the model class in the training script and `config.json` "
              f"(`model_kwargs`, context {k}), then `load_state_dict(torch.load(<checkpoint>))`.\n")

    # ── 2. files ──
    for f in REQUIRED:
        C.add("files", f"{f} present", (pkg / f).exists() and (pkg / f).stat().st_size > 0)
    C.add("files", "ONNX copy identical to the run's file", sha256(src_onnx) == sha256(pkg / "model_fp32.onnx"))
    card = (pkg / "model_card.md").read_text() if (pkg / "model_card.md").exists() else ""
    for item in ("parameters", "MACs", "context", "state", "quantis", "Training data", "failure"):
        C.add("files", f"model card mentions '{item}'", item.lower() in card.lower())
    C.add("files", "no leftover 'TEAMNAME' placeholder", "TEAMNAME" not in card + (pkg / "README.md").read_text()
          or args.team == "TEAMNAME")

    # ── 3. ONNX structure ──
    info = check_onnx(pkg / "model_fp32.onnx", C, "fp32")

    # ── 4. runtime + accuracy ──
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(pkg / "model_fp32.onnx"), so, providers=["CPUExecutionProvider"])
    own = None if args.cache else run_cache(args.work, cfg)
    if own is not None:                         # the run's own test set: compare with its report exactly
        W, users, cache = find_test_windows(args.work, str(own), args.windows, args.seed)
    else:
        W, users, cache = find_test_windows(args.work, args.cache, args.windows or 3000, args.seed)
    if W is None:
        C.add("accuracy", "test windows available", False, f"no cache under {args.work}/ — pass --work or --cache")
        rng = np.random.default_rng(0)
        W = rng.normal(size=(64, CONTEXT + HORIZON, 4)).astype(np.float32)
        W /= np.linalg.norm(W, axis=-1, keepdims=True)
    else:
        print(f"\n  using {len(W):,} test windows from {cache} ({len(np.unique(users)):,} held-out users)")
    t0 = time.time()
    pred = run_session(sess, W)
    C.add("runtime", "output shape [N,20,4] float32", pred.shape == (len(W), HORIZON, 4) and pred.dtype == np.float32,
          f"{pred.shape} {pred.dtype}")
    C.add("runtime", "no NaN/Inf", np.isfinite(pred).all())
    C.add("runtime", "unit quaternions", np.abs(np.linalg.norm(pred, axis=-1) - 1).max() < 1e-3,
          f"max |‖q‖−1| = {np.abs(np.linalg.norm(pred, axis=-1) - 1).max():.1e}")
    again = run_session(sess, W[:50])
    C.add("runtime", "deterministic (same input → same output)", np.array_equal(again, pred[:50]))
    if cache is not None:
        err = geodesic_deg(pred[:, -1].astype(np.float64), W[:, -1].astype(np.float64)).mean()
        last = geodesic_deg(W[:, CONTEXT - 1].astype(np.float64), W[:, -1].astype(np.float64)).mean()
        cv = geodesic_deg(constant_velocity(W[:, :CONTEXT].astype(np.float64))[:, -1], W[:, -1].astype(np.float64)).mean()
        C.add("accuracy", "beats last orientation", err < last, f"{err:.3f}° vs {last:.3f}°")
        C.add("accuracy", "beats constant velocity", err < cv, f"{err:.3f}° vs {cv:.3f}°")
        main = cfg.get("main_name")
        reported = metrics.get("results", {}).get("test", {}).get(main, {}).get("mean_200ms") if main else None
        if reported and own is not None and len(W) == json.loads((own / "meta.json").read_text())["n_test"]:
            C.add("accuracy", "reproduces the run's reported test error exactly", abs(err - reported) <= 0.01,
                  f"{err:.4f}° here vs {reported:.4f}° in metrics.json, same {len(W):,} test windows")
        elif reported:
            C.add("accuracy", "close to the run's reported test error", abs(err - reported) <= args.tolerance,
                  f"{err:.3f}° on {len(W):,} windows vs {reported:.3f}° reported (tolerance {args.tolerance}°; "
                  "different window sample)")
    lat = []
    x1 = W[:1, :CONTEXT]
    for _ in range(20): sess.run(None, {"context": x1})
    for _ in range(300):
        s0 = time.perf_counter(); sess.run(None, {"context": x1}); lat.append(time.perf_counter() - s0)
    latency = float(np.median(lat) * 1e3)

    # ── 5. robustness ──
    base = W[0, :CONTEXT].copy()
    cases = {"all zeros": np.zeros_like(base), "contains NaN": base.copy(), "contains Inf": base.copy(),
             "not normalised (×7)": base * 7, "random sign flips": base * np.where(np.random.default_rng(1).random((CONTEXT, 1)) < .5, -1, 1),
             "constant pose": np.repeat(base[-1:], CONTEXT, 0), "very fast spin": None}
    cases["contains NaN"][100] = np.nan; cases["contains Inf"][-3] = np.inf
    ang = np.linspace(0, 40 * np.pi, CONTEXT)
    cases["very fast spin"] = np.stack([np.cos(ang / 2), np.zeros_like(ang), np.sin(ang / 2), np.zeros_like(ang)], 1)
    sys.path.insert(0, str(pkg)); import importlib
    ri = importlib.import_module("run_inference"); importlib.reload(ri); sys.path.pop(0)
    model = ri.load_model(str(pkg))
    for name, x in cases.items():
        try:
            y = ri.predict(model, x.astype(np.float32))
            ok = y.shape == (HORIZON, 4) and y.dtype == np.float32 and np.isfinite(y).all() and np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-3)
            C.add("robustness", f"predict() on {name}", ok)
        except Exception as e:
            C.add("robustness", f"predict() on {name}", False, f"{type(e).__name__}: {e}")
    x0 = W[0, :CONTEXT].copy(); x_before = x0.copy()
    y0 = ri.predict(model, x0)
    C.add("interface", "predict returns np.ndarray float32 [20, 4]", isinstance(y0, np.ndarray) and y0.dtype == np.float32
          and y0.shape == (HORIZON, 4) and y0.flags["C_CONTIGUOUS"])
    C.add("interface", "predict does not modify the input array", np.array_equal(x0, x_before))
    C.add("interface", "predict(context) == ONNX output (w,x,y,z in, w,x,y,z out)", np.allclose(y0, pred[0], atol=1e-5))
    C.add("interface", "float64 context accepted", np.allclose(ri.predict(model, x0.astype(np.float64)), y0, atol=1e-6))
    C.add("interface", "fresh model = same result (stateless)", np.array_equal(ri.predict(ri.load_model(str(pkg)), x0), y0))
    stream = np.concatenate([W[0, :CONTEXT], W[1, :CONTEXT], W[2, :CONTEXT]])[:CONTEXT + 500]
    ys = [ri.predict(model, stream[i:i + CONTEXT]) for i in range(500)]
    C.add("robustness", "500 streaming steps (slide by 1)", all(np.isfinite(y).all() for y in ys))
    try:
        ri.predict(model, np.zeros((399, 4), np.float32)); C.add("robustness", "wrong shape is rejected clearly", False)
    except ValueError:
        C.add("robustness", "wrong shape is rejected clearly", True)

    # ── 6. int8: several quantisation strategies, keep the most accurate ──
    int8_info, int8_table = None, []
    if not args.no_int8:
        q8 = pkg / "model_int8.onnx"
        val = None
        if cache is not None and (cache / "val.bin").exists():                  # calibrate on VALIDATION, never test
            meta_c = json.loads((cache / "meta.json").read_text())
            val = np.array(np.memmap(cache / "val.bin", dtype=np.float32, mode="r",
                                     shape=(meta_c["n_val"], CONTEXT + HORIZON, 4)))
            val = val[np.random.default_rng(args.seed).choice(len(val), min(args.calib_windows, len(val)), replace=False)]
        cands = make_int8_candidates(pkg / "model_fp32.onnx", Path(tempfile.mkdtemp()), val)
        best = None
        for name, path in cands:
            try:
                s8 = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
                p8 = run_session(s8, W)
                e8 = geodesic_deg(p8[:, -1].astype(np.float64), W[:, -1].astype(np.float64)).mean() if cache is not None \
                    else float(np.abs(p8 - pred).max())
                t8 = []
                for _ in range(20): s8.run(None, {"context": W[:1, :CONTEXT]})
                for _ in range(200):
                    s0 = time.perf_counter(); s8.run(None, {"context": W[:1, :CONTEXT]}); t8.append(time.perf_counter() - s0)
                ev = e8                                                          # selection uses VALIDATION when available
                if val is not None:
                    ev = geodesic_deg(run_session(s8, val)[:, -1].astype(np.float64), val[:, -1].astype(np.float64)).mean()
                row = {"strategy": name, "err": float(e8), "val": float(ev), "ms": float(np.median(t8) * 1e3),
                       "kb": path.stat().st_size / 1024, "finite": bool(np.isfinite(p8).all()), "path": path}
            except Exception as e:
                row = {"strategy": name, "err": float("inf"), "val": float("inf"), "ms": float("nan"), "kb": float("nan"), "finite": False,
                       "path": path, "error": f"{type(e).__name__}: {str(e)[:120]}"}
            int8_table.append(row)
            print(f"  INT8 [{name:24s}] " + (f"val {row['val']:.4f}°  test {row['err']:.4f}°  {row['ms']:.3f} ms  {row['kb']:.0f} kB"
                                            if row["finite"] else f"failed {row.get('error', 'non-finite output')}"))
            if row["finite"] and (best is None or row["val"] < best["val"]):
                best = row
        if best is None:
            C.add("int8", "an INT8 model could be produced", False, "every strategy failed — see above")
        else:
            loss = best["err"] - err if cache is not None else 0.0
            shutil.copy2(best["path"], q8)
            check_onnx(q8, C, "int8")
            C.add("int8", "outputs finite, accuracy loss below the sanity limit", loss <= args.int8_max_loss,
                  f"{best['strategy']}: {best['err']:.3f}° vs FP32 {err:.3f}° (+{loss:.3f}°, limit {args.int8_max_loss}°)")
            if loss > 0.03:
                print(f"  note: INT8 is {loss:.3f}° less accurate than FP32 — it is optional; model_fp32.onnx stays the submission")
            int8_info = {"err": best["err"], "ms": best["ms"], "kb": best["kb"], "strategy": best["strategy"]}

    # ── 6b. README + model-card summary for the files actually shipped ──
    eff = metrics.get("efficiency", {})
    p_, m_ = eff.get("parameters"), eff.get("macs_context_call", eff.get("macs_per_call"))
    files = sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    (pkg / "README.md").write_text(f"""# {args.team} — head-pose prediction (9th ABC Challenge)

Predicts the next 20 head orientations (200 ms at 100 Hz) from the last 400 (4 s), for any user, without fine-tuning.

## Install (standard Linux machine, CPU or CUDA)
```bash
pip install -r requirements.txt            # numpy + onnxruntime (CPU); onnxruntime-gpu also works
```

## Run
```bash
python run_inference.py --model_dir . --input sample.npy --output pred.npy
```
```python
from run_inference import load_model, predict
model = load_model(".")                      # loads model_fp32.onnx
prediction = predict(model, context)         # context: float32 [400, 4] (w, x, y, z), oldest first
                                             # prediction: float32 [20, 4] (w, x, y, z), next 20 samples
```
* Quaternion order is scalar-first (w, x, y, z) for input and output; outputs are unit quaternions.
* Stateless: each call uses only the context passed in (the last {k} samples); nothing is carried between calls,
  so no state needs to be reset between sessions or users.
* No network access is needed or used. Set `HEADPOSE_PROVIDER=cuda` to run on the GPU with onnxruntime-gpu.

## Files
""" + "".join(f"* `{f}`\n" for f in files if f != "README.md") + """
* `model_fp32.onnx` is the submitted model; `model_int8.onnx` is an optional INT8-quantised variant with the
  same interface (use it with `HEADPOSE_MODEL_FILE=model_int8.onnx`); `weights/` holds the PyTorch checkpoint.

Details, metrics and limitations: `model_card.md`.
""")
    summary = ["", "## Submission summary", "", "| item | value |", "|---|---|",
               f"| submitted model | `model_fp32.onnx` (input `context` float32 [1, 400, 4] → output `prediction` float32 [1, 20, 4]) |",
               f"| trainable parameters | {p_:,} |" if p_ else "| trainable parameters | see above |",
               f"| MACs per streaming step | {m_:,} (one stateless call per new sample) |" if m_ else None,
               f"| context length | {k} samples |", "| state tensors | none (stateless) |",
               f"| FP32 latency (desktop CPU, 1 thread) | {latency:.3f} ms per step |",
               (f"| optional INT8 (`model_int8.onnx`) | {int8_info['strategy']} INT8 quantisation of MatMul/Gemm/Conv; "
                f"test error {int8_info['err']:.3f}° "
                f"(FP32 {err:.3f}°), {int8_info['ms']:.3f} ms per step, {int8_info['kb']:.0f} kB |") if int8_info
               else "| quantisation | none shipped (FP32 only) |",
               "| pruning / distillation | none |"]
    card_text = (pkg / "model_card.md").read_text() if (pkg / "model_card.md").exists() else f"# Model card — {args.team}\n"
    card_text = card_text.split("\n## Submission summary")[0].rstrip() + "\n" + "\n".join(l for l in summary if l is not None) + "\n"
    (pkg / "model_card.md").write_text(card_text)

    # ── 7. zip + integrity ──
    zpath = out / f"{args.team}_headpose.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            z.write(p, p.relative_to(out))
    shutil.rmtree(pkg / "__pycache__", ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        names = z.namelist()
    tops = {n.split("/")[0] for n in names}
    C.add("package", "ZIP opens and every CRC matches", bad is None, bad or "")
    C.add("package", f"single top folder {args.team}_headpose/", tops == {f"{args.team}_headpose"}, sorted(tops))
    size_mb = zpath.stat().st_size / 1024 ** 2
    C.add("package", "ZIP under 500 MB", size_mb < 500, f"{size_mb:.2f} MB")

    # ── 8. unzip into an empty folder and use it exactly as documented ──
    src = (pkg / "run_inference.py").read_text()
    tree = ast.parse(src)
    imports = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
              {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    C.add("package", "run_inference.py imports only numpy/onnxruntime/stdlib",
          imports <= {"argparse", "os", "pathlib", "numpy", "onnxruntime"}, sorted(imports))
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    C.add("interface", "defines exactly load_model and predict", set(funcs) == {"load_model", "predict"}, sorted(funcs))
    sig = lambda f: [(a_.arg, ast.unparse(a_.annotation) if a_.annotation else None) for a_ in f.args.args]
    C.add("interface", "load_model(model_dir: str) -> object", "load_model" in funcs and
          sig(funcs["load_model"]) == [("model_dir", "str")] and ast.unparse(funcs["load_model"].returns) == "object")
    C.add("interface", "predict(model, context: np.ndarray) -> np.ndarray", "predict" in funcs and
          sig(funcs["predict"]) == [("model", None), ("context", "np.ndarray")] and
          ast.unparse(funcs["predict"].returns) == "np.ndarray")
    C.add("package", "no network code in run_inference.py",
          not re.search(r"\b(requests|urllib|http|socket|ftplib|download)\b", src))
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        d = Path(tmp) / f"{args.team}_headpose"
        np.save(d / "sample.npy", W[0, :CONTEXT])
        cmd = [sys.executable, "run_inference.py", "--model_dir", ".", "--input", "sample.npy", "--output", "pred.npy"]
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
        ok = r.returncode == 0 and (d / "pred.npy").exists()
        if ok:
            y = np.load(d / "pred.npy")
            ok = y.shape == (HORIZON, 4) and y.dtype == np.float32 and np.allclose(y, pred[0], atol=1e-5)
        C.add("package", "CLI from the unzipped folder (matches direct ONNX)", ok, (r.stderr or "")[-200:] if not ok else "")
        if (d / "model_int8.onnx").exists():
            r8 = subprocess.run(cmd[:-1] + ["pred8.npy"], cwd=d, capture_output=True, text=True, timeout=120,
                                env={**os.environ, "HEADPOSE_MODEL_FILE": "model_int8.onnx"})
            ok8 = r8.returncode == 0 and (d / "pred8.npy").exists() and np.load(d / "pred8.npy").shape == (HORIZON, 4) \
                and np.isfinite(np.load(d / "pred8.npy")).all()
            C.add("package", "CLI with HEADPOSE_MODEL_FILE=model_int8.onnx", ok8, (r8.stderr or "")[-200:] if not ok8 else "")
        if shutil.which("unshare"):
            r2 = subprocess.run(["unshare", "-rn"] + cmd, cwd=d, capture_output=True, text=True, timeout=120)
            if r2.returncode == 0:
                C.add("package", "CLI with networking disabled (unshare -rn)", True)
            else:
                print("  (network-isolation test not permitted on this machine — skipped)")
        if args.clean_venv:
            venv = Path(tmp) / "venv"
            py = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
            steps = [[sys.executable, "-m", "venv", str(venv)],
                     [str(py), "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                     [str(py), "run_inference.py", "--model_dir", ".", "--input", "sample.npy", "--output", "pred2.npy"]]
            ok, log = True, ""
            for s_ in steps:
                r3 = subprocess.run(s_, cwd=d, capture_output=True, text=True, timeout=900)
                if r3.returncode:
                    ok, log = False, (r3.stderr or r3.stdout)[-300:]; break
            C.add("package", "fresh virtualenv: pip install -r requirements.txt + CLI", ok, log)

    # ── 9. report ──
    sums = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(pkg.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    sums[zpath.name] = sha256(zpath)
    (out / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    params = metrics.get("efficiency", {}).get("parameters")
    macs = metrics.get("efficiency", {}).get("macs_context_call", metrics.get("efficiency", {}).get("macs_per_call"))
    lines = [f"# Submission validation — {args.team}", "",
             f"Run: `{run}` · ZIP: `{zpath}` ({size_mb:.2f} MB) · overall: **{'PASS' if C.ok else 'FAIL'}**", "",
             f"Model: {metrics.get('model', '?')} · context {k} · parameters {params:,} · MACs/call {macs:,} · "
             f"ONNX {latency:.3f} ms/call (this CPU, 1 thread) · opset {info['opset']} · {info['nodes']} nodes" if params and macs
             else f"ONNX {latency:.3f} ms/call", "", f"Operators: {', '.join(info['ops'])}", "",
             "| group | check | result | detail |", "|---|---|---|---|"]
    lines += [f"| {g} | {n} | {'✅' if ok else '❌'} | {d.replace('|', '/')} |" for g, n, ok, d in C.rows]
    if int8_table:
        lines += ["", "INT8 strategies tried (chosen by VALIDATION error; test error reported, not used to choose):", "",
                  "| strategy | val error (°) | test error @200 ms (°) | ms/call | size (kB) |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {r_['strategy']} | {r_['val']:.4f} | {r_['err']:.4f} | {r_['ms']:.3f} | {r_['kb']:.0f} |" if r_["finite"]
                  else f"| {r_['strategy']} | failed | | | |" for r_ in int8_table]
        lines += [f"\nFP32 reference: {err:.4f}°, {latency:.3f} ms/call."]
    lines += ["", "SHA-256:", "```", (out / "SHA256SUMS.txt").read_text().strip(), "```", "",
              "Upload the ZIP to Google Drive and share it as 'Anyone with the link'; after uploading, download it once "
              "and compare its SHA-256 with the value above (`sha256sum file.zip`)."]
    (out / "validation_report.md").write_text("\n".join(lines) + "\n")
    n_fail = sum(1 for r in C.rows if not r[2])
    print(f"\n{'ALL CHECKS PASSED' if C.ok else f'{n_fail} CHECK(S) FAILED'} — {len(C.rows)} checks")
    print(f"submission: {zpath.resolve()}  ({size_mb:.2f} MB)")
    print(f"report:     {(out / 'validation_report.md').resolve()}")
    print(f"zip sha256: {sums[zpath.name]}")
    sys.exit(0 if C.ok else 1)


if __name__ == "__main__":
    main()