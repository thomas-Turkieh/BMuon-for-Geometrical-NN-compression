"""Figures for the updated pre-read of 11 December 2026: same figures as on 8 December
(preread_dec08_figs), redrawn with the runs as of 10 December, 06:30 (last night the runs trained).

    python -m bmuon.experiments.preread_dec11_figs --runs DIR [--out DIR]

The 150- and 200-epoch dense runs of 6 December were archived on the cluster as *-mixedgpu (they mixed
GPU generations) and have not been restarted yet, so fig7 still shows these archived runs.
"""

from pathlib import Path

from bmuon.experiments import preread_dec08_figs as base

base.OUT = Path("bmuon/results/2026-12-11_full-mptrj_meeting-pre-read")
base.DENSE_LONG = {150: "mp1-bmuon-selwd-150ep-mixedgpu", 200: "mp1-bmuon-selwd-200ep-mixedgpu"}

if __name__ == "__main__":
    import sys
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(base.OUT)]
    base.main()
