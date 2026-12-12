"""Figures for the meeting pre-read of December 2026 (dynamic pruning, rules A, B and C), in the paper
style of the November pre-read (preread_figs.py).

    python -m bmuon.experiments.preread_dec_figs --runs DIR [--out DIR]

--runs: run folders with log.jsonl, config.yml and, for the dynamic runs, dynamic.json
        (bmuon/tools/pc/pull_logs.sh copies all three).

fig1, fig2: force and energy error per width, rules A, B, C vs the fixed schedule and dense Nequix-MP-1.
fig3-fig5:  one figure per rule, every width vs dense, training curves on top and model size below.
fig6:       previous runs (fixed schedule, all finished), training curves.
fig7:       architecture learned by the fixed-schedule runs: tensor-product input channels and paths
            per irrep order l, before and after pruning, for every width.
fig8:       pruned 1.5x architecture trained from scratch vs dense (stopped at epoch 93).
Captions are in the LaTeX pre-read (pre-read.tex); summary.json holds the numbers quoted in the text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from bmuon.experiments import dynamic_figs as dfg  # noqa: E402
from bmuon.experiments import preread_figs as pfg  # noqa: E402

OUT = Path("bmuon/results/2026-12-01_full-mptrj_meeting-pre-read")

# tensor-product input channels of Nequix-MP-1, per block and irrep order l (block 1 sees the
# element embedding only), and the number of tensor-product paths fed by one channel (the last
# block outputs scalars only, so each of its channels feeds one path)
DENSE_TP = [{0: 89}] + [{0: 128, 1: 64, 2: 32, 3: 32}] * 3
PATHS = [{0: 4}] + [{0: 4, 1: 6, 2: 7, 3: 6}] * 2 + [{0: 1, 1: 1, 2: 1, 3: 1}]
L_NAME = {0: "scalars", 1: "vectors", 2: "rank-2", 3: "rank-3"}


def kept_channels(run_dir: Path) -> list[dict]:
    """Channels left after pruning, per block and l (last log line with the allocation counts)."""
    last = None
    for line in open(run_dir / "log.jsonl"):
        if '"alloc/' in line and "_active" in line:
            last = json.loads(line)
    out = [dict() for _ in DENSE_TP]
    for key, v in last.items():
        if key.startswith("alloc/b") and key.endswith("_active"):
            b, irrep = key[len("alloc/b"):-len("_active")].split("_")
            out[int(b)][int(irrep[0])] = int(v)
    return out


def initial_channels(k: float) -> list[dict]:
    return [{l: int(round(k * m)) for l, m in blk.items()} for blk in DENSE_TP]  # as bmuon/model.py


def per_l(blocks, cost=False):
    """Sum over blocks, per l, of channels (or of tensor-product paths when cost=True)."""
    out = {l: 0 for l in range(4)}
    for b, blk in enumerate(blocks):
        for l, n in blk.items():
            out[l] += n * (PATHS[b][l] if cost else 1)
    return out


def fig_arch(wide_runs: dict):
    widths = list(wide_runs)
    dense = {c: per_l(DENSE_TP, c) for c in (False, True)}
    fig, axes = plt.subplots(1, 2, figsize=(pfg.WIDTH_IN, 3.3), gridspec_kw={"wspace": 0.22})
    fig.subplots_adjust(top=0.80, bottom=0.2, left=0.08, right=0.99)
    bw = 0.8 / len(widths)
    stats = {}
    for ax, cost in zip(axes, (False, True)):
        top = 0
        for j, k in enumerate(widths):
            ini, kept = per_l(initial_channels(k), cost), per_l(kept_channels(wide_runs[k]), cost)
            for l in range(4):
                x = l + (j - (len(widths) - 1) / 2) * bw
                a, b = ini[l] / dense[cost][l], kept[l] / dense[cost][l]
                ax.bar(x, b, width=bw * 0.92, color=pfg.C_WIDE[k], ec="black", lw=0.4, zorder=3)
                ax.bar(x, a - b, bottom=b, width=bw * 0.92, color="white", ec=pfg.C_WIDE[k], hatch="////",
                       lw=0.5, zorder=2)
                ax.text(x, a + 0.04, f"−{100 * (1 - kept[l] / ini[l]):.0f}%", ha="center", va="bottom",
                        fontsize=5.6, rotation=90, color="0.25")
                top = max(top, a)
                stats.setdefault(f"{k:g}", {}).setdefault("paths" if cost else "channels", {})[l] = {
                    "initial": ini[l], "kept": kept[l], "dense": dense[cost][l]}
        ax.axhline(1, color=pfg.C_DENSE, ls="--", lw=0.9, zorder=4)
        ax.set_xticks(range(4), [f"$\\ell$ = {l}\n({L_NAME[l]})" for l in range(4)])
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel(("Tensor-product paths" if cost else "Tensor-product input channels") + "\n(× Nequix-MP-1)")
        ax.set_title("(b) Tensor-product paths (model size)" if cost else "(a) Tensor-product input channels")
    handles = [Patch(fc=pfg.C_WIDE[k], ec="black", lw=0.4, label=f"{k:g}× wider, kept") for k in widths]
    handles += [Patch(fc="white", ec="0.3", hatch="////", lw=0.5, label="Removed by pruning"),
                Line2D([], [], color=pfg.C_DENSE, ls="--", label="Nequix-MP-1 (dense)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.995), ncol=4)
    return fig, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="bmuon/runs")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(pfg.PAPER_STYLE)

    dense = pfg.read(runs / pfg.DENSE)
    dyn = dfg.load_v3(runs)
    fixed = {k: pfg.read(runs / n) for k, n in dfg.FIXED.items()}
    wide = {k: pfg.read(runs / n) for k, n in pfg.WIDE.items()}
    cfgs = {k: yaml.safe_load(open(runs / n / "config.yml", encoding="utf-8")) for k, n in pfg.WIDE.items()}
    scratch = pfg.read(runs / pfg.SCRATCH)

    figs = {"fig1_dynamic-pruning_force-mae_per-width": dfg.fig_v3(dense, dyn, fixed, 0, footer=False),
            "fig2_dynamic-pruning_energy-mae_per-width": dfg.fig_v3(dense, dyn, fixed, 1, footer=False)}
    ref = {k: (fixed[k], dfg.fixed_cuts(runs / n)) for k, n in dfg.FIXED.items()}
    for i, rule in enumerate(dfg.RULES3):
        per = {k: v for (k, r), v in sorted(dyn.items()) if r == rule}
        figs[f"fig{3 + i}_dynamic-pruning_rule-{rule}_all-widths"] = dfg.fig_curves(
            dense, per, label=f"rule {rule}", paused=dfg.PAUSED3.get(rule, ()), note=None, fixed=ref)
    figs["fig6_previous-runs_fixed-schedule_training-curves"] = pfg.fig_curves(dense, wide, cfgs, "fixed schedule")
    f7, arch = fig_arch({k: runs / n for k, n in pfg.WIDE.items()})
    figs["fig7_learned-architecture_per-irrep-order"] = f7
    figs["fig8_pruned-architecture-from-scratch"] = pfg.fig_scratch(dense, scratch)

    with PdfPages(out / "pre-read_figures.pdf") as pdf:
        for name, fig in figs.items():
            fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
            fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.03)
            plt.close(fig)

    def at(v, e):
        return None if e not in v else [round(x, 3) for x in v[e]]
    summary = {
        "dense_epoch99": at(dense, 99),
        "dynamic": {f"{k:g}x-{r}": {
            "epoch": max(v), "latest": at(v, max(v)), "fixed_same_epoch": at(fixed[k], max(v)),
            "dense_same_epoch": at(dense, max(v)),
            "cuts": [(c["epoch"], c["rule"], c["level"]) for c in cuts],
            "size": k * (1 - max([0.0] + [c["level"] for c in cuts if c["epoch"] <= max(v)])),
            "per_epoch": {e: at(v, e) for e in sorted(v) if e >= 60}}
            for (k, r), (v, cuts, e0, done) in dyn.items()},
        "fixed_final": {f"{k:g}x": at(v, max(v)) for k, v in wide.items()},
        "scratch": {"epoch": max(scratch), "latest": at(scratch, max(scratch)),
                    "dense_same_epoch": at(dense, max(scratch))},
        "architecture": arch,
        "paths_after_pruning": {f"{k:g}x": sum(per_l(kept_channels(runs / n), True).values())
                                for k, n in pfg.WIDE.items()},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != "dynamic"}, indent=1, default=float))


if __name__ == "__main__":
    main()
