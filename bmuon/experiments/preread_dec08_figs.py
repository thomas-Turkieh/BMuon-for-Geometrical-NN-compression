"""Figures for the meeting pre-read of 8 December 2026: dynamic pruning (rules A, B and C), the
training cost of every run, and the dense baselines trained longer for the equal-cost comparison.

    python -m bmuon.experiments.preread_dec08_figs --runs DIR [--out DIR]

--runs: run folders with log.jsonl, config.yml and, for the dynamic runs, dynamic.json
        (bmuon/tools/pc/pull_logs.sh copies all three).

fig1, fig2: force and energy error per width, rules A, B, C vs the fixed schedule and dense Nequix-MP-1
            (same figures as on 1 December, updated).
fig3-fig5:  one figure per rule, every width vs dense, training curves and model size (updated).
fig6:       validation force error against the cumulative training cost, per width (equal-cost view).
            Cost of one epoch = tensor-product paths of the model at that epoch / paths of Nequix-MP-1,
            so one epoch of dense Nequix-MP-1 costs 1 and one epoch of the k-times wider model costs k.
fig7:       dense Nequix-MP-1 trained for 150 and 200 epochs (equal-cost baselines, started on
            6 December) against the 100-epoch reference, first epochs.
Captions are in the LaTeX pre-read (pre-read.tex); summary.json holds the numbers quoted in the text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from bmuon.experiments import dynamic_figs as dfg  # noqa: E402
from bmuon.experiments import preread_figs as pfg  # noqa: E402

OUT = Path("bmuon/results/2026-12-08_full-mptrj_meeting-pre-read")
DENSE_LONG = {150: "mp1-bmuon-selwd-150ep", 200: "mp1-bmuon-selwd-200ep"}
SCRATCH_SAME_RECIPE = "mp1-arch-x1.5-pruned-scratch"  # same recipe as the dense runs, 8 x RTX 4000 Ada
C_LONG = {150: "#d95f02", 200: "#7570b3"}
LONG_LABEL = "8 GPUs, mixed models"  # hardware of the DENSE_LONG runs, for the fig7 legend
WIDTHS = (1.5, 2.0, 2.5, 3.0)


def cumulative_cost(last: int, k: float, cuts: list) -> dict:
    """Training cost after each epoch, in epochs of dense Nequix-MP-1: an epoch of the k-times wider
    model with a fraction `level` of its paths removed costs k * (1 - level)."""
    cs = sorted((int(c["epoch"]), float(c["level"])) for c in cuts)
    out, total = {}, 0.0
    for e in range(last + 1):
        level = 0.0
        for ep, lv in cs:
            if ep <= e:  # cut applied from the start of epoch ep
                level = lv
        total += k * (1 - level)
        out[e] = total
    return out


def fig_cost(dense, dyn, fixed, fixed_cuts, xmax):
    fig, axes = plt.subplots(2, 2, figsize=(pfg.WIDTH_IN, 6.4), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.2, "wspace": 0.08})
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.08, right=0.98)
    x0, ylim = 60, (29.6, 40.5)
    stats = {}
    for ax, k in zip(axes.flat, WIDTHS):
        for n in DENSE_LONG:
            ax.axvline(n, color="0.35", ls=":", lw=0.8, zorder=1)
        ed = sorted(dense)
        ax.plot([e + 1 for e in ed], [dense[e][0] for e in ed], color=pfg.C_DENSE, ls="--", lw=1.0, zorder=3)
        ax.plot([ed[-1] + 1], [dense[ed[-1]][0]], "s", color=pfg.C_DENSE, ms=4.5, zorder=7)
        notes = []
        fc = cumulative_cost(max(fixed[k]), k, fixed_cuts[k])
        ef = sorted(fixed[k])
        ax.plot([fc[e] for e in ef], [fixed[k][e][0] for e in ef], color="0.55", lw=1.2, zorder=2)
        ax.plot([fc[ef[-1]]], [fixed[k][ef[-1]][0]], "o", color="0.55", ms=4.5, mec="white", mew=0.6, zorder=7)
        notes.append(("0.4", f"Fixed: {fixed[k][ef[-1]][0]:.2f} at cost {fc[ef[-1]]:.0f} (done)"))
        stats[f"{k:g}x-fixed"] = {"epoch": ef[-1], "force": fixed[k][ef[-1]][0], "cost": fc[ef[-1]], "done": True}
        for rule in dfg.RULES3:
            if (k, rule) not in dyn:
                continue
            val, cuts, e0, done = dyn[(k, rule)]
            paused = k in dfg.PAUSED3.get(rule, ())
            cc = cumulative_cost(max(val), k, cuts)
            ev = [e for e in sorted(val) if e >= e0 - 1]
            c = dfg.C_RULE[rule]
            ax.plot([cc[e] for e in ev], [val[e][0] for e in ev], color=c, lw=1.4, zorder=4)
            last = ev[-1]
            if done:
                ax.plot([cc[last]], [val[last][0]], "o", color=c, ms=4.5, mec="white", mew=0.6, zorder=8)
            else:
                ax.plot([cc[last]], [val[last][0]], "o", mfc="white", mec=c, mew=1.1, ms=4.2, zorder=8)
            state = "done" if done else ("paused" if paused else f"ep. {last}, running")
            notes.append((c, f"{rule}: {val[last][0]:.2f} at cost {cc[last]:.0f} ({state})"))
            stats[f"{k:g}x-{rule}"] = {"epoch": last, "force": val[last][0], "cost": cc[last], "done": done,
                                       "paused": paused}
        for i, (c, t) in enumerate(reversed(notes)):  # lower left, empty in every panel
            ax.text(0.03, 0.03 + 0.068 * i, t, transform=ax.transAxes, fontsize=6.6, color=c, va="bottom",
                    ha="left")
        for n in DENSE_LONG:
            ax.text(n + 1.5, ylim[1] - 0.15, f"{n}", ha="left", va="top", fontsize=6.6, color="0.35")
        ax.set_title(f"({'abcd'[WIDTHS.index(k)]}) {k:g}× wider")
        ax.set_xlim(x0, xmax)
        ax.set_ylim(*ylim)
        if ax in axes[:, 0]:
            ax.set_ylabel("Validation force MAE (meV/Å)")
        if ax in axes[1]:
            ax.set_xlabel("Training cost (epochs of dense Nequix-MP-1)")
    handles = [Line2D([], [], color=pfg.C_DENSE, ls="--", marker="s", ms=4, label="Nequix-MP-1, dense, 100 epochs"),
               Line2D([], [], color="0.55", lw=1.2, label="Fixed schedule (cuts every 9 epochs, 30 to 75)")]
    handles += [Line2D([], [], color=dfg.C_RULE[r], lw=1.4, label=dfg.RULES3[r]) for r in dfg.RULES3]
    handles += [Line2D([], [], marker="o", ls="", color="0.3", mec="white", ms=5, label="Final model (run done)"),
                Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=4.5, label="Latest epoch (running)"),
                Line2D([], [], color="0.35", ls=":", lw=0.8,
                       label="Budget of the dense runs trained longer (150, 200 epochs)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2)
    return fig, stats


def fig_dense_long(dense, long, scratch, last=20):
    fig, axes = plt.subplots(1, 2, figsize=(pfg.WIDTH_IN, 3.0), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(top=0.74, bottom=0.15, left=0.08, right=0.98)
    ax, axr = axes
    series = [(dense, pfg.C_DENSE, "--", "Reference, 100 epochs (16 GPUs)"),
              (scratch, "0.6", "-", "Pruned 1.5× architecture, same recipe, 100 epochs (8 × RTX 4000 Ada)")]
    series += [(long[n], C_LONG[n], "-", f"Dense, {n} epochs ({LONG_LABEL})") for n in DENSE_LONG]
    for v, c, ls, lab in series:
        e = [i for i in sorted(v) if i <= last]
        ax.plot(e, [v[i][0] for i in e], color=c, ls=ls, label=lab, marker="o" if c in C_LONG.values() else None,
                ms=2.5)
        if v is not dense:
            er = [i for i in e if i in dense]
            axr.plot(er, [100 * (v[i][0] / dense[i][0] - 1) for i in er], color=c, ls=ls,
                     marker="o" if c in C_LONG.values() else None, ms=2.5)
    axr.axhline(0, color=pfg.C_DENSE, ls="--", lw=1.0)
    pfg.log_axis(ax, (40, 100), [40, 45, 50, 60, 70, 80, 100])
    ax.set_xlim(-0.5, last)
    axr.set_xlim(-0.5, last)
    ax.set_xlabel("Epoch")
    axr.set_xlabel("Epoch")
    ax.set_ylabel("Validation force MAE (meV/Å)")
    axr.set_ylabel("Force MAE vs reference,\nsame epoch (%)")
    ax.set_title("(a) Validation force error")
    axr.set_title("(b) Relative to the 100-epoch reference")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2)
    return fig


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
    fcuts = {k: dfg.fixed_cuts(runs / n) for k, n in dfg.FIXED.items()}
    long = {n: pfg.read(runs / name) for n, name in DENSE_LONG.items()}
    scratch = pfg.read(runs / SCRATCH_SAME_RECIPE)

    costs = [cumulative_cost(max(v), k, c)[max(v)] for (k, _), (v, c, *_r) in dyn.items()]
    xmax = 10 * round((max(costs + [200]) + 12) / 10)

    figs = {"fig1_dynamic-pruning_force-mae_per-width": dfg.fig_v3(dense, dyn, fixed, 0, footer=False),
            "fig2_dynamic-pruning_energy-mae_per-width": dfg.fig_v3(dense, dyn, fixed, 1, footer=False)}
    ref = {k: (fixed[k], fcuts[k]) for k in dfg.FIXED}
    for i, rule in enumerate(dfg.RULES3):
        per = {k: v for (k, r), v in sorted(dyn.items()) if r == rule}
        figs[f"fig{3 + i}_dynamic-pruning_rule-{rule}_all-widths"] = dfg.fig_curves(
            dense, per, label=f"rule {rule}", paused=dfg.PAUSED3.get(rule, ()), note=None, fixed=ref)
    f6, cost_stats = fig_cost(dense, dyn, fixed, fcuts, xmax)
    figs["fig6_force-mae_vs_training-cost_per-width"] = f6
    figs["fig7_dense-baselines-trained-longer_first-epochs"] = fig_dense_long(dense, long, scratch)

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
        "dense_long": {n: {"epoch": max(v), "latest": at(v, max(v)), "reference_same_epoch": at(dense, max(v)),
                           "scratch_same_epoch": at(scratch, max(v))} for n, v in long.items()},
        "dynamic": {f"{k:g}x-{r}": {"epoch": max(v), "latest": at(v, max(v)), "done": done,
                                    "fixed_same_epoch": at(fixed[k], max(v)),
                                    "cuts": [(c["epoch"], c["rule"], round(c["level"], 4)) for c in cuts]}
                    for (k, r), (v, cuts, e0, done) in dyn.items()},
        "fixed_final": {f"{k:g}x": at(v, max(v)) for k, v in fixed.items()},
        "cost": {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in s.items()}
                 for k, s in cost_stats.items()},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != "dynamic"}, indent=1, default=float))
    for k, v in summary["dynamic"].items():
        print(k, v["epoch"], v["latest"], "done" if v["done"] else "", [c[0] for c in v["cuts"]])


if __name__ == "__main__":
    main()
