"""Figures for the updated pre-read of 12 December 2026: same figures as on 8 December
(preread_dec08_figs), redrawn with the runs as of 12 December.

    python -m bmuon.experiments.preread_dec12_figs --runs DIR [--out DIR]

fig7 now shows the dense 150- and 200-epoch baselines restarted from scratch on 11 December, each on
4 x RTX 4000 Ada (one GPU model per run; the 6 December runs mixed GPU models and were archived).
"""

from pathlib import Path

from bmuon.experiments import preread_dec08_figs as base

base.OUT = Path("bmuon/results/2026-12-12_full-mptrj_meeting-pre-read")
base.DENSE_LONG = {150: "mp1-bmuon-selwd-150ep", 200: "mp1-bmuon-selwd-200ep"}
base.LONG_LABEL = "4 × RTX 4000 Ada"

if __name__ == "__main__":
    import sys
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(base.OUT)]
    base.main()
