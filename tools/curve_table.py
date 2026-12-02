# Reward-diversity curves: does GRPO beat temperature cooling at matched diversity?
# Reads eval1k-<model>-t<T>.pt files written by tools/eval_grpo.py (same 1000 prompts, same seed -> paired).
# For each size: the lambda0 model at several temperatures draws the cooling curve (mpnet vs a diversity metric).
# Each GRPO point is compared with the cooling curve at the SAME value of that metric: linear interpolation
# between the two neighbouring lambda0 temperatures, done per prompt (weights from the means), so the paired
# standard error carries over.
# Decision rule (fixed 2026-11-29, before results): main axis distinct2; GRPO beats cooling if at matched distinct2
# its mpnet is higher by > 2 SE at BOTH sizes. sample_nll and self_sim are secondary (reported, not deciding).
# Run (CPU, from /gpt-neox inside pythia:flash):  python tools/curve_table.py
import glob
import re

import numpy as np
import torch

AXES = ["distinct2", "sample_nll", "self_sim"]
SIZES = {"160M": ("lam0", "lam0.2"), "410M": ("410m-lam0", "410m-lam0.2")}


def load(model):
    out = {}
    for f in glob.glob(f"eval1k-{model}-t*.pt"):
        m = re.fullmatch(rf"eval1k-{re.escape(model)}-t([0-9.]+)\.pt", f)
        if m:
            r = torch.load(f)
            out[float(m.group(1))] = {k: np.asarray(r[k], dtype=np.float64) for k in ["mpnet"] + AXES}
            out[float(m.group(1))]["prompt_ids"] = r.get("prompt_ids")
    return dict(sorted(out.items(), reverse=True))


def main():
    for size, (ref_name, grpo_name) in SIZES.items():
        ref, grpo = load(ref_name), load(grpo_name)
        if not ref or not grpo:
            print(f"== {size}: missing files ({ref_name}: {len(ref)}, {grpo_name}: {len(grpo)})")
            continue
        print(f"\n== {size}: points (mean over prompts)")
        print(f"   {'model':14s} {'T':>6s} {'mpnet':>7s} " + " ".join(f"{a:>10s}" for a in AXES))
        for name, pts in ((ref_name, ref), (grpo_name, grpo)):
            for T, r in pts.items():
                print(f"   {name:14s} {T:6.3f} {r['mpnet'].mean():7.4f} " + " ".join(f"{r[a].mean():10.4f}" for a in AXES))
        for axis in AXES:
            tag = "MAIN" if axis == "distinct2" else "secondary"
            print(f"\n   GRPO minus cooling curve at matched {axis} ({tag})")
            xs = sorted((r[axis].mean(), T) for T, r in ref.items())
            for Tg, g in grpo.items():
                x = g[axis].mean()
                lo = [p for p in xs if p[0] <= x]
                hi = [p for p in xs if p[0] >= x]
                if not lo or not hi:
                    print(f"      GRPO T{Tg:.3f}: {axis} {x:.4f} outside the lambda0 curve "
                          f"[{xs[0][0]:.4f}, {xs[-1][0]:.4f}] -> no comparison (no extrapolation)")
                    continue
                (xa, Ta), (xb, Tb) = lo[-1], hi[0]
                w = 0.0 if xb == xa else (x - xa) / (xb - xa)
                curve = (1 - w) * ref[Ta]["mpnet"] + w * ref[Tb]["mpnet"]
                d = g["mpnet"] - curve
                se = d.std(ddof=1) / np.sqrt(len(d))
                print(f"      GRPO T{Tg:.3f}: matched between lambda0 T{Ta:.3f} and T{Tb:.3f} (w {w:.2f}) | "
                      f"mpnet diff {d.mean():+.4f} +- {se:.4f} (z {d.mean() / se:+5.1f}; {int((d > 0).sum())}/{len(d)} prompts)")


if __name__ == "__main__":
    main()
