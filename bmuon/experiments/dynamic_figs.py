"""Monitoring figures for the dynamic gradual-pruning runs (2026-11-25 configs), same style as the
meeting pre-read (preread_figs.py).

    python -m bmuon.experiments.dynamic_figs --runs DIR [--out DIR]

--runs: run folders with log.jsonl, config.yml and, for the dynamic runs, dynamic.json
        (bmuon/tools/pc/pull_logs.sh copies all three).

fig1: validation error of the dynamic runs vs dense Nequix-MP-1, with the model size over training
      (same layout as pre-read Figure 1).
fig2: one panel per width: dynamic vs fixed pruning schedule vs dense, force MAE from epoch 20,
      with each cut and the rule that triggered it.

    python -m bmuon.experiments.dynamic_figs --version 3 --runs DIR [--out DIR]

Third version (2026-11-27 configs, started from epoch 35 of the fixed runs): one panel per width
and per quantity, rules A (detrended plateau), B (plateau) and C (channel readiness, 2x only)
against the fixed schedule and dense Nequix-MP-1, with each cut (fig1 force, fig2 energy); then one
figure per rule (fig3 A, fig4 B, fig5 C) with every width against dense, training curves on top and
model size below (same layout as fig1 of version 2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from bmuon.experiments.preread_figs import (C_DENSE, C_WIDE, DENSE, PAPER_STYLE, QTY, WIDTH_IN,  # noqa: E402
                                            log_axis, read)

OUT = Path("bmuon/results/2026-11-26_full-mptrj_dynamic-pruning-monitoring")
DYN = {k: f"mp1-wide-x{k:g}-dyn-bmuon-mu" for k in (1.5, 2.0, 2.5, 3.0)}
FIXED = {k: f"mp1-wide-x{k:g}-gradual-bmuon-mu" for k in DYN}
V1 = {k: n + "-v1" for k, n in DYN.items()}  # first version of the rule (2026-11-25), stopped on 2026-11-26
DENSE_LAST = 99  # the dense baseline is trained for 100 epochs (cosine schedule)
RULES = {"start": "S", "T": "T", "P": "P", "M": "M"}


def load_dyn(runs: Path, k: float, names=DYN):
    """Validation curve of a dynamic run, prefixed with the epochs it shares with the fixed run it
    was started from (0..e0-1), its cuts and its pruning levels."""
    d = runs / names[k]
    val = read(d)
    state = json.load(open(d / "dynamic.json"))
    e0 = int(state["e0"])
    prefix = {e: v for e, v in read(runs / FIXED[k]).items() if e < e0}
    prefix.update(val)  # the dynamic run re-evaluates epoch e0-1 (starting snapshot)
    return prefix, state["cuts"], e0, (d / "DONE").exists()


def size_steps(k, cuts, last):
    """Model size (x Nequix-MP-1) as a step function up to epoch `last`."""
    xs, ys, cur = [0], [k], k
    for c in cuts:
        if c["epoch"] > last:  # decided, not applied yet
            break
        xs += [c["epoch"], c["epoch"]]
        ys += [cur, k * (1 - c["level"])]
        cur = k * (1 - c["level"])
    xs.append(last)
    ys.append(cur)
    return xs, ys


def x_max(dyn):
    return max(DENSE_LAST, max(max(v) for v, *_ in dyn.values()))


def fixed_cuts(run_dir: Path):
    """Cuts of a fixed-schedule run (first epoch at the new size and pruning level), from its log."""
    out = []
    for line in open(run_dir / "log.jsonl"):
        if '"prune/level"' in line:
            d = json.loads(line)
            out.append({"epoch": int(d["epoch_start"]), "level": float(d["prune/level"])})
    return out


C_REF = "0.62"  # previous fixed-schedule runs, drawn in grey as a reference


# --------------------------------------------------------------------------- fig 1
def fig_curves(dense, dyn, label="dynamic pruning", note="Epochs 0–25 are shared with the fixed-schedule "
               "runs the dynamic runs were started from.", paused=(), fixed=None):
    """fixed: optional {k: (val, cuts)} of the fixed-schedule runs, drawn in grey from the epoch the
    dynamic run starts from (before it, both runs are the same)."""
    xm = x_max(dyn)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 5.0), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.08, "wspace": 0.28})
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.09, right=0.98)
    for col, (q, name, unit) in enumerate(QTY):
        ax, axc = axes[0, col], axes[1, col]
        e = sorted(dense)
        ax.plot(e, [dense[i][q] for i in e], color=C_DENSE, ls="--", zorder=5)
        if xm > DENSE_LAST:  # dense final value, carried over the epochs it was not trained for
            ax.plot([DENSE_LAST, xm], [dense[DENSE_LAST][q]] * 2, color=C_DENSE, ls=":", lw=0.8, zorder=5)
        for k, (val, cuts, e0, done) in dyn.items():
            if fixed and k in fixed:
                fv, fc = fixed[k]
                ef = [i for i in sorted(fv) if i >= e0 - 1]
                ax.plot(ef, [fv[i][q] for i in ef], color=C_REF, lw=0.9, zorder=2)
                xs, ys = size_steps(k, fc, max(fv))
                keep = [j for j, x in enumerate(xs) if x >= e0 - 1]
                axc.plot([e0 - 1] + [xs[j] for j in keep], [ys[keep[0]]] + [ys[j] for j in keep],
                         color=C_REF, lw=0.9, zorder=2)
            e = sorted(val)
            ax.plot(e, [val[i][q] for i in e], color=C_WIDE[k], zorder=4)
            pre = [c["epoch"] - 1 for c in cuts if c["epoch"] - 1 in val]
            ax.plot(pre, [val[i][q] for i in pre], "v", color=C_WIDE[k], ms=3.2, zorder=6)
            if not done:
                ax.plot([e[-1]], [val[e[-1]][q]], "o", color=C_WIDE[k], ms=3.5, zorder=6)
            axc.plot(*size_steps(k, cuts, e[-1]), color=C_WIDE[k], zorder=4)
        axc.axhline(1, color=C_DENSE, ls="--", zorder=5)
        if q == 0:
            log_axis(ax, (31, 70), [32, 34, 36, 40, 45, 50, 60, 70])
        else:
            log_axis(ax, (9.6, 26), [10, 11, 12, 14, 16, 20, 25])
        ax.set_xlim(0, xm)
        ax.set_ylabel(f"Validation {name.lower().replace('mae', 'MAE')} ({unit})")
        ax.set_title(f"({'ab'[col]}) {name.split()[0]}")
        axc.set_ylim(0, 3.3)
        axc.set_yticks([0, 1, 2, 3], ["0", "1×", "2×", "3×"])
        axc.set_ylabel("Model size\n(× Nequix-MP-1)")
        axc.set_xlabel("Epoch")
    handles = [Line2D([], [], color=C_DENSE, ls="--", label="Nequix-MP-1 (dense)")]
    handles += [Line2D([], [], color=C_WIDE[k],
                       label=f"{k:g}× wider, {label}" + (" (done)" if v[3] else
                                                         f" (ep. {max(v[0])}{', paused' if k in paused else ''})"))
                for k, v in dyn.items()]
    if fixed:
        handles += [Line2D([], [], color=C_REF, lw=0.9, label="Same width, fixed schedule (previous runs)")]
    handles += [Line2D([], [], marker="v", ls="", color="0.4", ms=3.5, label="Last epoch before a cut")]
    ncol = 3 if len(dyn) > 2 else 2
    rows = -(-len(handles) // ncol)
    fig.subplots_adjust(top=0.86 - 0.045 * max(0, rows - 2))  # room for a third legend row
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.995), ncol=ncol)
    if note:
        fig.text(0.5, 0.005, f"Status as of {time.strftime('%d %b %Y, %H:%M')}. {note}", ha="center", va="bottom",
                 fontsize=7.5, color="0.3")
    return fig


# --------------------------------------------------------------------------- fig 2
def fig_per_width(dense, dyn, fixed, v1=None, start=20):
    xm = x_max(dyn)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 5.8), sharex=True,
                             gridspec_kw={"hspace": 0.22, "wspace": 0.25})
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.09, right=0.98)
    for ax, (k, (val, cuts, e0, done)) in zip(axes.flat, dyn.items()):
        c = C_WIDE[k]
        ed = [e for e in sorted(dense) if e >= start]
        ax.plot(ed, [dense[i][0] for i in ed], color=C_DENSE, ls="--", lw=1.1, zorder=3)
        if xm > DENSE_LAST:
            ax.plot([DENSE_LAST, xm], [dense[DENSE_LAST][0]] * 2, color=C_DENSE, ls=":", lw=0.8, zorder=3)
        fx = fixed[k]
        ef = [e for e in sorted(fx) if e >= start]
        ax.plot(ef, [fx[i][0] for i in ef], color=c, alpha=0.4, lw=1.0, zorder=2)
        if v1 and k in v1:
            o, ocuts = v1[k][0], v1[k][1]
            eo = [e for e in sorted(o) if e >= start]
            ax.plot(eo, [o[i][0] for i in eo], color="0.45", ls=":", lw=1.1, zorder=3)
            po = [cu["epoch"] - 1 for cu in ocuts if cu["epoch"] - 1 in o and cu["epoch"] - 1 >= start]
            ax.plot(po, [o[i][0] for i in po], "v", mfc="none", mec="0.45", ms=4, zorder=3)
        ev = [e for e in sorted(val) if e >= start]
        ax.plot(ev, [val[i][0] for i in ev], color=c, lw=1.5, zorder=4)
        if not done:
            ax.plot([ev[-1]], [val[ev[-1]][0]], "o", color=c, ms=3.5, zorder=6)
        for cut in cuts:
            p = cut["epoch"] - 1
            if p in val:
                ax.plot([p], [val[p][0]], "v", color=c, ms=4, zorder=6)
                ax.annotate(RULES.get(cut["rule"], cut["rule"]), (p, val[p][0]), xytext=(0, -9),
                            textcoords="offset points", ha="center", va="top", fontsize=7, color="0.2")
        extra = list(v1[k][0].items()) if v1 and k in v1 else []
        ys = [v[0] for e, v in list(val.items()) + list(fx.items()) + list(dense.items()) + extra if e >= start]
        lo, hi = min(ys), max(ys)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_xlim(start, xm)
        last = ev[-1]
        ref = dense.get(last, dense[DENSE_LAST])[0]
        ax.set_title(f"({'abcd'[list(dyn).index(k)]}) {k:g}× wider — epoch {last}: "
                     f"{val[last][0]:.2f} vs dense {ref:.2f} meV/Å")
        if ax in axes[:, 0]:
            ax.set_ylabel("Validation force MAE (meV/Å)")
        if ax in axes[1]:
            ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=C_DENSE, ls="--", label="Nequix-MP-1 (dense)"),
               Line2D([], [], color="0.3", lw=1.5, label="Dynamic schedule"),
               Line2D([], [], color="0.3", alpha=0.4, lw=1.0, label="Fixed schedule (cuts at ep. 30, 39, …, 75)"),
               Line2D([], [], color="0.45", ls=":", lw=1.1, marker="v", mfc="none", ms=4,
                      label="Dynamic, first rule (cut at 26, min. 4 epochs; stopped)"),
               Line2D([], [], marker="v", ls="", color="0.3", ms=4,
                      label="Cut (S start, T recovered, P plateau, M 16-epoch cap)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.995), ncol=2)
    return fig


# --------------------------------------------------------------------------- version 3
OUT3 = Path("bmuon/results/2026-11-27_full-mptrj_dynamic-pruning-A-B-C")
RULES3 = {"A": "Rule A: plateau relative to the dense run", "B": "Rule B: plateau",
          "C": "Rule C: channels to prune already switched off"}
C_RULE = {"A": "#1f77b4", "B": "#d95f02", "C": "#1b9e77"}
REF_CUTS = [30, 39, 48, 57, 66, 75]
PAUSED3 = {"A": (3.0,)}  # runs paused in wide_arch_runs.yml (#PAUSED), flagged in the legend


def load_v3(runs: Path):
    out = {}
    for k in DYN:
        for rule in RULES3:
            name = f"mp1-wide-x{k:g}-dyn{rule}-bmuon-mu"
            if (runs / name / "dynamic.json").exists():
                out[(k, rule)] = load_dyn(runs, k, {k: name})
    return out


def fig_v3(dense, dyn, fixed, q=0, start=28, footer=True):
    widths = sorted({k for k, _ in dyn})
    last = max(max(v[0]) for v in dyn.values())
    xm = max(last + 3, DENSE_LAST)  # always show the end of the fixed and dense runs (epoch 99)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 6.6), gridspec_kw={"hspace": 0.32, "wspace": 0.25})
    fig.subplots_adjust(top=0.825, bottom=0.08, left=0.09, right=0.98)
    _, qname, unit = QTY[q]
    for ax, k in zip(axes.flat, widths):
        ys = []
        for c in REF_CUTS:
            if start < c < xm:
                ax.axvline(c - 0.5, color="0.85", lw=0.7, zorder=0)
        ed = [e for e in sorted(dense) if start <= e <= xm]
        ax.plot(ed, [dense[i][q] for i in ed], color=C_DENSE, ls="--", lw=1.0, zorder=3)
        if xm > DENSE_LAST:  # dense final value, carried over the epochs it was not trained for
            ax.plot([DENSE_LAST, xm], [dense[DENSE_LAST][q]] * 2, color=C_DENSE, ls=":", lw=0.8, zorder=3)
        ef = [e for e in sorted(fixed[k]) if start <= e <= xm]
        ax.plot(ef, [fixed[k][i][q] for i in ef], color="0.55", lw=1.2, zorder=2)
        ys += [dense[i][q] for i in ed] + [fixed[k][i][q] for i in ef]
        notes = []
        for rule in RULES3:
            if (k, rule) not in dyn:
                continue
            val, cuts, e0, done = dyn[(k, rule)]
            c = C_RULE[rule]
            ev = [e for e in sorted(val) if e >= e0 - 1]
            ax.plot(ev, [val[i][q] for i in ev], color=c, lw=1.5, zorder=4)
            ax.plot([ev[-1]], [val[ev[-1]][q]], "o", color=c, ms=3.5, zorder=6)
            for cut in cuts:
                p = cut["epoch"] - 1
                if p in val and p >= e0 - 1:
                    ax.plot([p], [val[p][q]], "v", color=c, ms=5, mec="white", mew=0.6, zorder=7)
            ys += [val[i][q] for i in ev]
            n = sum(1 for cu in cuts if cu["epoch"] <= ev[-1])
            dyn_cuts = [str(cu["epoch"]) for cu in cuts if cu["rule"] != "fixed"]
            notes.append((c, f"{rule}: {val[ev[-1]][q]:.2f} at ep. {ev[-1]}"
                          + (" (paused)" if k in PAUSED3.get(rule, ()) else "") + ", cuts at "
                          + ", ".join(["30"] + dyn_cuts) + ("" if dyn_cuts else " (waiting)")))
        lo, hi = min(ys), max(ys)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 2.6 * pad + 0.06 * (hi - lo) * len(notes))
        ax.set_xlim(start, xm)
        for i, (c, t) in enumerate(notes):
            ax.text(0.02, 0.97 - 0.075 * i, t, transform=ax.transAxes, fontsize=6.8, color=c, va="top")
        ax.set_title(f"({'abcd'[widths.index(k)]}) {k:g}× wider")
        if ax in axes[:, 0]:
            ax.set_ylabel(f"Validation {qname.split()[0].lower()} MAE ({unit})")
        if ax in axes[1]:
            ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=C_DENSE, ls="--", label="Nequix-MP-1 (dense)"),
               Line2D([], [], color="0.55", lw=1.2, label="Fixed schedule (cuts every 9 epochs, 30 to 75; grey lines)")]
    handles += [Line2D([], [], color=C_RULE[r], lw=1.5, label=RULES3[r]) for r in RULES3]
    handles += [Line2D([], [], marker="v", ls="", color="0.3", ms=5, label="Last epoch before a cut"),
                Line2D([], [], marker="o", ls="", color="0.3", ms=3.5, label="Latest epoch")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.995), ncol=2)
    if footer:
        fig.text(0.5, 0.005, f"Status as of {time.strftime('%d %b %Y, %H:%M')}. Dynamic runs start from epoch 35 "
                 "of the fixed run (first cut at 30 shared); epochs before 35 are the fixed run.",
                 ha="center", va="bottom", fontsize=7.5, color="0.3")
    return fig


def main_v3(runs: Path, out: Path):
    dense = read(runs / DENSE)
    dyn = load_v3(runs)
    fixed = {k: read(runs / FIXED[k]) for k in DYN}
    figs = {"fig1_dynamic-A-B-C_force-mae_per-width": fig_v3(dense, dyn, fixed, 0),
            "fig2_dynamic-A-B-C_energy-mae_per-width": fig_v3(dense, dyn, fixed, 1)}
    # one figure per rule: every width against dense, training curves on top, model size below
    for i, rule in enumerate(RULES3):
        per = {k: v for (k, r), v in sorted(dyn.items()) if r == rule}
        if per:
            figs[f"fig{3 + i}_rule-{rule}_all-widths_training-curves"] = fig_curves(
                dense, per, label=f"rule {rule}", paused=PAUSED3.get(rule, ()),
                note=f"{RULES3[rule]}. Each run starts from epoch 35 of its fixed-schedule run "
                     "(epochs 0–34 and the cut at 30 are shared).")
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    summary = {f"{k:g}x-{r}": {"epoch": max(v), "force": v[max(v)][0], "energy": v[max(v)][1],
                               "fixed_same_epoch": fixed[k].get(max(v)),
                               "cuts": [(c["epoch"], c["rule"], c["level"]) for c in cuts], "done": done}
               for (k, r), (v, cuts, e0, done) in dyn.items()}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="bmuon/runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", type=int, default=2)
    args = ap.parse_args()
    if args.version == 3:
        out = Path(args.out or OUT3)
        out.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(PAPER_STYLE)
        return main_v3(Path(args.runs), out)
    args.out = args.out or str(OUT)
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(PAPER_STYLE)

    dense = read(runs / DENSE)
    dyn = {k: load_dyn(runs, k) for k in DYN}
    fixed = {k: read(runs / n) for k, n in FIXED.items()}
    v1 = {k: load_dyn(runs, k, V1) for k in V1 if (runs / V1[k] / "dynamic.json").exists()}
    figs = {"fig1_dynamic-pruning_training-curves": fig_curves(dense, dyn),
            "fig2_dynamic-vs-fixed-schedule_per-width": fig_per_width(dense, dyn, fixed, v1)}
    with PdfPages(out / "dynamic-pruning_figures.pdf") as pdf:
        for name, fig in figs.items():
            fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
            fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.03)
            plt.close(fig)

    summary = {f"{k:g}x": {"epoch": max(v), "force": v[max(v)][0], "energy": v[max(v)][1],
                           "dense_same_epoch": dense.get(max(v)),
                           "cuts": [(c["epoch"], c["rule"], c["level"]) for c in cuts], "done": done}
               for k, (v, cuts, e0, done) in dyn.items()}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
