#!/usr/bin/env python
"""
assess_model.py — "How good is our model for the 9th ABC Challenge?" in plain language.

    python assess_model.py --run runs/kalmannet

Reads the files written by train_kalmannet.py (metrics.json, config.json, per_horizon_test.csv,
history.csv) and explains, criterion by criterion, what each number means, whether it should be
HIGHER or LOWER, how ours compares to the baselines, and what to improve next.

Writes: <run>/assessment.md and <run>/assessment.png  (also printed to the terminal)

Important: the challenge has no leaderboard, and every criterion is RANKED against the other teams.
So no single number here is "the score". What we can judge is (a) whether the submission is valid,
(b) how the model compares with baselines every team can build, and (c) where it is strong or weak.
Thresholds marked "rule of thumb" are our own guidance, not the organisers'.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GOOD, OK, BAD = "🟢", "🟡", "🔴"
SAFE_OPS = {"Conv", "MatMul", "Gemm", "LayerNormalization", "BatchNormalization", "Relu", "Gelu",
            "Add", "Mul", "Concat", "Slice", "Reshape"}


class Report:
    """Collects lines for the terminal and for assessment.md."""
    def __init__(self):
        self.lines = []

    def h(self, text):
        self.lines += ["", f"## {text}", ""]

    def p(self, text=""):
        self.lines.append(text)

    def table(self, df, floatfmt="{:.3f}"):
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
        head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
        sep = "|" + "---|" * (len(df.columns) + 1)
        rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
        self.lines += [head, sep, *rows, ""]

    def text(self):
        return "\n".join(self.lines) + "\n"


def light(value, good, ok, lower_is_better=True):
    if lower_is_better:
        return GOOD if value <= good else OK if value <= ok else BAD
    return GOOD if value >= good else OK if value >= ok else BAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/kalmannet", help="output folder of train_kalmannet.py")
    run = Path(ap.parse_args().run)
    M = json.loads((run / "metrics.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    k = cfg["context"]
    main_name = f"KalmanNet (context {k})"
    test, val = M["results"]["test"], M["results"]["val"]
    eff, chk, data = M["efficiency"], M["onnx_checks"], M["data"]
    R = Report()
    todo = []                                     # (priority, recommendation)

    R.p(f"# How good is the model for the 9th ABC Challenge?  (run: `{run}`)")
    R.p()
    R.p(f"Model: **KalmanNet**, reading the last **{k}** samples. Trained on {data['train_users']:,} users "
        f"({data['train_hours']:.0f} h); chosen on {data['val_users']:,} validation users; **final numbers on "
        f"{data['test_users']:,} test users ({data['test_windows']:,} windows) that the model never saw**. "
        "Validation and test users do not overlap with training or with each other.")

    # ─────────────────────────────── 0. how the challenge scores ───────────────────────────────
    R.h("0. How the challenge scores a submission")
    R.p("Four criteria. For each one the organisers **rank all teams**; the weighted ranks are added and the "
        "**lowest total wins**. So you win a criterion by being better than other teams, not by reaching a fixed number.")
    R.table(pd.DataFrame({
        "weight": ["40 %", "30 %", "20 %", "10 %"],
        "what is measured": ["mean geodesic error at the 20th predicted sample (200 ms ahead), in degrees",
                             "inference time on XR edge hardware", "judged from the paper",
                             "number of trainable parameters"],
        "better is": ["**LOWER**", "**LOWER**", "more novel / better argued", "**LOWER**"],
        "our number": [f"{test[main_name]['mean_200ms']:.3f}° (test)", f"{eff['onnx_ms_context_call']:.3f} ms on this CPU",
                       "see section 5", f"{eff['parameters']:,}"],
    }, index=pd.Index(["accuracy", "latency", "innovation", "parameters"], name="criterion")))

    # ─────────────────────────────── 1. validity ───────────────────────────────
    R.h("1. Is the submission valid?  (a broken package scores nothing)")
    shape_ok = list(chk.get("output_shape", [])) == [20, 4]
    ops_out = eff.get("onnx_ops_outside_planning_doc_safe_list", [])
    rows = [
        ("run_inference.py works as the organisers run it", chk.get("package_run_inference_ok", False), "must be ✓"),
        ("output shape is [20, 4]", shape_ok, "must be ✓"),
        ("no NaN / Inf in predictions", not chk.get("nan_or_inf", True), "must be ✓"),
        ("ONNX gives the same answer as PyTorch", chk.get("max_abs_diff_onnx_vs_torch", 1) < 1e-3,
         f"difference {chk.get('max_abs_diff_onnx_vs_torch', float('nan')):.1e} (should be < 1e-3)"),
        ("stateful and stateless ONNX agree", chk.get("max_abs_diff_streaming_vs_context", 1) < 1e-3,
         f"difference {chk.get('max_abs_diff_streaming_vs_context', float('nan')):.1e}"),
        ("ZIP under 500 MB", chk.get("zip_size_mb", 1e9) < 500, f"{chk.get('zip_size_mb', '?')} MB"),
        ("context ≤ 400 samples", k <= 400, f"{k} samples"),
        ("only 'safe' ONNX operators (planning doc list)", not ops_out,
         "extra: " + ", ".join(ops_out) if ops_out else "all on the list"),
    ]
    R.table(pd.DataFrame([(n, "✓" if ok else "✗", note) for n, ok, note in rows],
                         columns=["check", "ok", "note"]).set_index("check"))
    if not all(ok for _, ok, _ in rows[:7]):
        todo.append((0, "Fix the failed validity checks above before anything else — an invalid package is not scored."))
    if ops_out:
        R.p(f"{OK} The model uses operators outside the planning doc's short list ({', '.join(ops_out)}). "
            "That list is only an example; check the official *Submitting Artifacts* page for the full allowed set.")
        todo.append((1, f"Confirm {', '.join(ops_out)} are allowed on the challenge's Submitting Artifacts page."))

    # ─────────────────────────────── 2. accuracy ───────────────────────────────
    R.h("2. Accuracy — 40 % of the score   (mean error at the 20th sample · LOWER is better)")
    ours = test[main_name]["mean_200ms"]
    lo_obs = test["last observation"]["mean_200ms"]
    cv = test["constant velocity"]["mean_200ms"]
    dcv = test["damped CV"]["mean_200ms"]
    R.p("**What the number means.** For each test window the model predicts where the head will point 200 ms later; "
        "the error is the angle between that prediction and where the head really pointed. The score is the average "
        "angle over all windows. 0° would be perfect.")
    R.p()
    comp = pd.DataFrame({
        "mean @200 ms (score)": {n: test[n]["mean_200ms"] for n in ["last observation", "constant velocity", "damped CV", main_name]},
        "median": {n: test[n]["median_200ms"] for n in ["last observation", "constant velocity", "damped CV", main_name]},
        "p95 (bad cases)": {n: test[n]["p95_200ms"] for n in ["last observation", "constant velocity", "damped CV", main_name]},
        "mean @100 ms": {n: test[n]["mean_100ms"] for n in ["last observation", "constant velocity", "damped CV", main_name]},
    })
    comp["vs ours"] = [f"{(v / ours - 1) * 100:+.1f} % worse" if n != main_name else "—" for n, v in comp["mean @200 ms (score)"].items()]
    comp.index.name = "TEST users"
    R.table(comp)
    R.p("How to read the rows: *last observation* = assume the head freezes; *constant velocity* = keep turning at the "
        "current speed (the paper must compare against this); *damped CV* = constant velocity that fades out — a "
        "2-number baseline any team can build. **A useful model must beat all three.**")
    R.p()

    explained = 1 - ours / lo_obs
    R.p(f"**Intuition.** The head moves on average **{lo_obs:.2f}°** in 200 ms (that is the error of assuming it freezes). "
        f"Our model leaves **{ours:.2f}°** unexplained, i.e. it predicts **{explained:.0%} of the head's movement**. "
        f"{light(explained, 0.30, 0.10, lower_is_better=False)} (rule of thumb: >30 % strong, 10–30 % useful, <10 % weak)")
    R.p()

    # significance
    boot = pd.DataFrame(M.get("bootstrap_test", []))
    if len(boot):
        R.p("**Is the lead real or luck?** 95 % confidence interval of *(baseline error − our error)*, resampling whole users:")
        R.p()
        for _, b in boot.iterrows():
            mark = GOOD if b["significant"] else BAD
            verdict = ("we are better, and it is not luck" if b["significant"]
                       else "difference could be luck" if b["ci95_high_deg"] > 0 else "the baseline is better")
            R.p(f"* {mark} {b['comparison'].replace(' (test)', '')}: [{b['ci95_low_deg']:+.3f}, {b['ci95_high_deg']:+.3f}]° → {verdict}")
        R.p()
        dcv_row = boot[boot.comparison.str.startswith("damped CV")]
        if len(dcv_row) and not dcv_row.iloc[0]["significant"]:
            todo.append((1, "KalmanNet does not clearly beat the damped-CV baseline. The learned part adds little; "
                            "train longer / larger data, or move to a model that learns the forecast itself."))

    gap_dcv = (dcv - ours) / dcv
    R.p(f"Margin over the strongest simple baseline (damped CV): **{gap_dcv:.1%}** "
        f"{light(gap_dcv, 0.10, 0.03, lower_is_better=False)} (rule of thumb: >10 % clear, 3–10 % modest, <3 % negligible).")
    if cv <= ours:
        todo.append((0, "The model does not beat constant velocity — the minimum requirement. Investigate training."))

    # generalisation
    gap = (test[main_name]["mean_200ms"] - val[main_name]["mean_200ms"]) / val[main_name]["mean_200ms"]
    R.p()
    R.p(f"**Does it generalise?** Validation {val[main_name]['mean_200ms']:.3f}° vs test {ours:.3f}° "
        f"({gap:+.1%}). {light(abs(gap), 0.05, 0.10)} Close values mean the result is not tuned to the validation users. "
        "Some difference is normal — different users move differently.")
    R.p()
    R.p(f"**Bad cases.** p95 = {test[main_name]['p95_200ms']:.2f}°: 1 in 20 predictions is off by more than this. "
        f"The median ({test[main_name]['median_200ms']:.2f}°) is below the mean because a few large misses pull the mean up — "
        "and the **mean** is what is scored, so reducing big misses pays off most.")

    # horizon
    ph = run / "per_horizon_test.csv"
    if ph.exists():
        h = pd.read_csv(ph, index_col=0)
        R.p()
        R.p(f"**Error vs how far ahead.** At 100 ms: ours {test[main_name]['mean_100ms']:.2f}° vs constant velocity "
            f"{test['constant velocity']['mean_100ms']:.2f}°; at 200 ms: {ours:.2f}° vs {cv:.2f}°. Errors grow quickly with "
            "the horizon — only the 200 ms value is scored.")

    # regimes
    reg = pd.DataFrame(M.get("by_regime_test", {}))
    if len(reg) and main_name in reg:
        share = reg["share_%"] / 100
        contrib = share * reg[main_name]
        reg_t = pd.DataFrame({"share of windows": (share * 100).map(lambda v: f"{v:.1f} %"),
                              "our error (°)": reg[main_name], "damped CV (°)": reg["damped CV"],
                              "share of OUR total error": (contrib / contrib.sum() * 100).map(lambda v: f"{v:.0f} %")})
        reg_t.index.name = "head speed when predicting"
        R.p()
        R.p("**Where does the error come from?**")
        R.p()
        R.table(reg_t)
        worst = (contrib / contrib.sum()).idxmax()
        R.p(f"Most of the total error comes from **{worst}** windows. That is where improvements move the score most.")
        todo.append((2, f"Focus model capacity on '{worst}' motion: it contributes the largest share of the scored error."))

    # context
    ctx_rows = {int(n.split("context ")[1].rstrip(")")): (val[n]["mean_200ms"], test[n]["mean_200ms"])
                for n in val if n.startswith("KalmanNet (context")}
    if ctx_rows:
        ct = pd.DataFrame(ctx_rows, index=["validation", "test"]).T.sort_index()
        ct.index.name = "context (samples)"
        best_ctx = ct["validation"].idxmin()
        R.p()
        R.p("**How much history does it need?** (choose on *validation*, never on test)")
        R.p()
        R.table(ct)
        if best_ctx != k:
            R.p(f"{OK} Validation prefers context **{best_ctx}**, but the package uses {k}.")
            todo.append((2, f"Re-run with --context {best_ctx} (best on validation; "
                            f"{'shorter → also faster' if best_ctx < k else 'longer → slower'})."))
        else:
            R.p(f"{GOOD} The packaged context ({k}) is the best on validation.")

    # ─────────────────────────────── 3. latency ───────────────────────────────
    R.h("3. Latency — 30 % of the score   (time per prediction · LOWER is better)")
    ms = eff["onnx_ms_context_call"]
    R.p(f"* One call of `model_fp32.onnx` (reads {k} samples, predicts 20): **{ms:.3f} ms** on this machine's CPU, 1 thread "
        f"{light(ms, 0.5, 2.0)} (rule of thumb on a desktop CPU: <0.5 ms excellent, <2 ms fine).")
    R.p(f"* One streaming step (stateful model, one new sample): **{eff['onnx_ms_streaming_step']:.3f} ms**.")
    R.p(f"* Work per call: **{eff['macs_context_call']:,} MACs** "
        f"({k} filter steps × {eff['macs_step']:,} + forecast {eff['macs_forecast']:,}).")
    R.p()
    R.p("The organisers time models on **XR edge hardware**, typically 5–50× slower than a desktop CPU, so treat these as "
        "relative numbers. Time grows roughly linearly with the context length, because the stateless model replays "
        f"{k} filter steps per call; the stateful model does one step per new sample "
        f"(~{k}× less work) if the harness supports it.")
    if ms > 0.5:
        todo.append((2, f"Latency: try a shorter --context (time ∝ context) and/or --out-mult 10 (fewer MACs per step)."))

    # ─────────────────────────────── 4. parameters ───────────────────────────────
    R.h("4. Parameters — 10 % of the score   (trainable parameters · LOWER is better)")
    m_, n_, im, om = 6, 3, 5, cfg.get("out_mult", 40)
    d2 = n_ * n_ + m_ * m_
    fc2 = d2 * d2 * om + d2 * om + d2 * om * m_ * n_ + m_ * n_
    P = eff["parameters"]
    R.p(f"**{P:,} parameters** {light(P, 20_000, 200_000)} (rule of thumb: <20 k very small, <200 k small, >1 M large). "
        f"The FC2 layer alone holds about **{fc2:,} ({fc2 / P:.0%})** of them — the repo's default width (out_mult={om}).")
    if fc2 / P > 0.5:
        small = P - fc2 + (d2 * d2 * 10 + d2 * 10 + d2 * 10 * m_ * n_ + m_ * n_)
        R.p(f"With `--out-mult 10` the model would have about **{small:,}** parameters (~{P / small:.1f}× fewer) and fewer MACs.")
        todo.append((2, f"Parameters: train with --out-mult 10 (~{small:,} params) and check the accuracy cost on validation."))

    # ─────────────────────────────── 5. innovation ───────────────────────────────
    R.h("5. Innovation — 20 % of the score   (judged from the paper)")
    R.p("Not measurable here. Reviewers will look for a clear idea backed by evidence. What we can argue:")
    R.p()
    R.p("* KalmanNet adapted to **rotations**: the filter tracks angular velocity and its change (not raw quaternions), "
        "so the learned gain stays a small linear problem; orientation is composed exactly at the output.")
    R.p("* **Streaming-native**: a stateful one-step model with a 106-value state; the stateless version needs only "
        f"{k} of the 400 samples.")
    R.p("* Export-friendly: GRUs and quaternion maths written with simple operators.")
    R.p()
    R.p("Evidence the paper needs (ablations): context length (table above), out_mult (size vs accuracy), learned decay "
        "on/off, KalmanNet vs damped CV with confidence intervals, and error by motion regime.")
    todo.append((3, "Paper: report the ablations listed in section 5, with the bootstrap intervals."))

    # ─────────────────────────────── 6. summary ───────────────────────────────
    R.h("6. Summary scorecard")
    sig_all = bool(len(boot)) and bool(boot["significant"].all())
    R.table(pd.DataFrame({
        "status": [GOOD if all(ok for _, ok, _ in rows[:7]) else BAD,
                   GOOD if sig_all and gap_dcv > 0.10 else OK if ours < min(cv, lo_obs, dcv) else BAD,
                   light(ms, 0.5, 2.0), light(P, 20_000, 200_000), "—"],
        "in one line": [
            "package runs, correct shape, no NaN" if all(ok for _, ok, _ in rows[:7]) else "FIX the failed checks",
            f"{ours:.2f}° at 200 ms; {explained:.0%} of head motion predicted; {gap_dcv:.1%} better than damped CV",
            f"{ms:.2f} ms per call here ({k}-sample context)",
            f"{P:,} parameters",
            "depends on the paper"],
    }, index=pd.Index(["validity", "accuracy (40 %)", "latency (30 %)", "parameters (10 %)", "innovation (20 %)"], name="")))
    R.p("Status uses our rules of thumb; the real ranking depends on the other teams.")

    # training sanity
    hist_path = run / "history.csv"
    if hist_path.exists():
        hist = pd.read_csv(hist_path)
        if len(hist) >= 3:
            best_step = int(hist.loc[hist.val_err20.idxmin(), "step"])
            last = hist.step.max()
            R.h("7. Did training finish?")
            if best_step >= 0.9 * last:
                R.p(f"{OK} The best validation score came at step {best_step} of {last} — still improving at the end. "
                    "More steps (--steps) will probably help.")
                todo.append((2, f"Training was still improving: re-run with more steps (e.g. --steps {int(last * 2)})."))
            else:
                R.p(f"{GOOD} Best validation score at step {best_step} of {last}: training had converged.")

    # ─────────────────────────────── recommendations ───────────────────────────────
    R.h("What to do next (most important first)")
    seen = set()
    for i, (_, t) in enumerate(sorted(todo, key=lambda x: x[0]), 1):
        if t not in seen:
            seen.add(t); R.p(f"{len(seen)}. {t}")

    (run / "assessment.md").write_text(R.text())
    print(R.text())

    # ─────────────────────────────── figure ───────────────────────────────
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        names = ["last observation", "constant velocity", "damped CV", main_name]
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
        vals = [test[n]["mean_200ms"] for n in names]
        bars = ax[0].barh(["last obs.", "const. velocity", "damped CV", "KalmanNet"], vals,
                          color=["#bbb", "#bbb", "#bbb", "#2a7"])
        ax[0].bar_label(bars, fmt="%.2f°"); ax[0].invert_yaxis()
        ax[0].set(xlabel="mean error at 200 ms (°) — lower is better", title="Accuracy on TEST users")
        if ph.exists():
            for n in names:
                ax[1].plot(h.index, h[n], marker=".", label=n)
            ax[1].set(xlabel="horizon (ms)", ylabel="mean error (°)", title="Error vs how far ahead"); ax[1].legend(fontsize=8)
        if len(reg) and main_name in reg:
            (contrib / contrib.sum() * 100).plot.bar(ax=ax[2], rot=0, color="#2a7")
            ax[2].set(ylabel="% of our total error", title="Where our error comes from")
        plt.tight_layout(); fig.savefig(run / "assessment.png", dpi=130)
        print(f"saved {run / 'assessment.md'} and {run / 'assessment.png'}")
    except Exception as e:
        print(f"saved {run / 'assessment.md'} (figure skipped: {e})")


if __name__ == "__main__":
    main()