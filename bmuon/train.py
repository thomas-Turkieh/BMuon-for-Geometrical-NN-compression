"""Train Nequix with Muon or BMuon.

Usage:  python -m bmuon.train bmuon/configs/<config>.yml

The loop follows nequix/train.py (data, loss, EMA, evaluation are imported from Nequix)
with these additions:
  * optimizer "bmuon" (budgeted Muon on the type-I channels, Muon/AdamW elsewhere);
  * a budget schedule annealed from the full cost to ``bmuon.budget``;
  * gradient accumulation (``grad_accum_steps``) to keep Nequix's global batch on one GPU;
  * ``base_config`` inheritance, optional training subset, step-based lr schedule;
  * automatic resume from ``out_dir/state.pkl`` and local JSONL logs (wandb optional);
  * the allocation (one value per channel) is saved every epoch;
  * "numuon" (NuMuon low-rank direction), Muon+GL (``bmuon.group_lasso``) and gradual
    channel pruning (``gradual:``, channels zeroed for good at fixed epochs) for Figure 2;
  * data parallelism over several machines (``--coordinator host:port --num-processes N
    --process-id i``, see bmuon/experiments/launch_dist.sh). Every process reads its own
    shard of the data and runs the same number of micro-steps per epoch; gradients, metrics
    and validation are averaged over all processes; process 0 writes logs and checkpoints;
  * dynamic gradual pruning (``gradual.dynamic``, with ``init_from``): the run starts from a
    snapshot of an earlier run, prunes at once or at epoch ``first_event`` (optionally with the
    channels of the earlier run's own event, ``init_from.keep``), then decides every next pruning event at the
    end of an epoch from the validation error of a fixed half (A) of the validation set:
      T  the error has caught up ``catchup`` of the progress the pre-event trend predicts and
         decreases no faster than before that event (the recovery is over);
      P  plateau, relative decrease below ``plateau`` per epoch;
      M  ``max_gap`` epochs since the last event;
    never less than ``min_gap`` epochs apart. The learning rate is constant during pruning
    (after a short re-warmup) and decays (cosine) over ``decay_epochs`` after the last event,
    which ends the run. State in ``out_dir/dynamic.json``; before every event the full
    training state is kept (``precut_epochNNN_state.pkl`` + snapshot) to branch from later.
    Third version (``gradual.dynamic.rule`` A or B): everything as the fixed schedule except
    the epochs of the events. The run may start after ``init_from.events_done`` events of the
    fixed run (its snapshot and alloc_epochNNN.npz: allocation and mask); the learning rate is
    the fixed run's, read on a clock that stops while the run waits longer than the fixed
    spacing (virtual_epoch), so every event happens at the fixed run's learning rate for that
    event and the final decay is the fixed one; the budget goes to the next level over half a
    fixed phase after each event, as the fixed schedule. Event when, for ``consecutive``
    epochs, the least-squares decrease of log(error of half A) over ``slope_window`` epochs is
    below ``threshold`` per epoch (B, plateau), or the same once the dense run's trend
    (``ref_dense_log``) is removed (A, the run no longer gains on it); M at ``max_gap``.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import multiprocessing
import multiprocessing.util  # noqa: F401  (registers its exit hook before ours, see train)
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jraph
import numpy as np
import optax
import yaml

from bmuon.channels import build_channel_spec
from bmuon.model import apply_tp_config
from bmuon.optimizer import bmuon, find_bmuon_state, map_bmuon_state, weight_decay_keys
from bmuon.prune import magnitude_scores, select_channels
from nequix.data import (
    AseDBDataset,
    ConcatDataset,
    DataLoader,
    IndexDataset,
    ParallelLoader,
    average_atom_energies,
    dataset_stats,
    prefetch,
)
from nequix.model import Nequix, save_model, weight_decay_mask
from nequix.train import load_training_state, loss, save_training_state


# ------------------------------------------------------------------------ config


def _expand(x):
    if isinstance(x, str):
        return os.path.expandvars(x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def apply_overrides(config: dict, overrides: list) -> dict:
    """``key=value`` or ``a.b=value`` overrides; values are parsed as YAML."""
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return config


def load_config(path: str) -> dict:
    """YAML config; ``base_config`` (relative to this file or absolute) is merged first.
    Environment variables in string values ($USER, $TMPDIR, ...) are expanded."""
    with open(path) as f:
        config = yaml.safe_load(f)
    base = config.pop("base_config", None)
    if base:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = (Path(path).parent / base_path).resolve()
            if not base_path.exists():
                base_path = Path(base)
        merged = load_config(str(base_path))
        for k, v in config.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        config = merged
    return _expand(config)


def budget_schedule(cfg: dict, total_steps: int):
    """Fraction of the total cost available, linear from 1 to ``budget`` over the first
    ``anneal_fraction`` of training, then constant (as in the BMuon paper)."""
    target = float(cfg.get("budget", 1.0))
    n = max(1, int(cfg.get("anneal_fraction", 0.25) * total_steps))

    def frac(step):
        t = jnp.clip(step / n, 0.0, 1.0)
        return 1.0 + (target - 1.0) * t

    return frac


def gradual_budget_schedule(gradual: dict, steps_per_epoch: int):
    """Budget for gradual pruning (BMuon paper, App. E.4): in every phase between two
    pruning events, linear from the current kept fraction to the next one over the first
    half of the phase, then constant; after the last event, the final kept fraction."""
    bounds = [0] + [(e + 1) * steps_per_epoch for e in gradual["prune_after_epochs"]]
    keeps = [1.0] + [1.0 - lv for lv in gradual["levels"]]

    def frac(step):
        res = jnp.asarray(keeps[-1], jnp.float32)
        for i in range(len(bounds) - 1):
            s0, s1, k0, k1 = bounds[i], bounds[i + 1], keeps[i], keeps[i + 1]
            half = s0 + max(1, (s1 - s0) // 2)
            v = jnp.where(step < half, k0 + (k1 - k0) * (step - s0) / (half - s0), k1)
            res = jnp.where((step >= s0) & (step < s1), v, res)
        return res

    return frac


def dynamic_lr_schedule(dyn: dict, warmup_factor: float, steps_per_epoch: int, decay_start):
    """Dynamic pruning: re-warmup over ``rewarm_epochs`` to ``dyn.lr``, constant while pruning,
    cosine to 1e-6 over ``decay_epochs`` from ``decay_start`` (optimizer updates since the
    start of this run; None while pruning events remain)."""
    lr_c = float(dyn["lr"])
    w = max(1, int(float(dyn.get("rewarm_epochs", 0.2)) * steps_per_epoch))
    d = max(1, int(float(dyn.get("decay_epochs", 25)) * steps_per_epoch))

    def lr(count):
        c = jnp.asarray(count, jnp.float32)
        warm = lr_c * (warmup_factor + (1 - warmup_factor) * jnp.clip(c / w, 0.0, 1.0))
        if decay_start is None:
            return warm
        t = jnp.clip((c - decay_start) / d, 0.0, 1.0)
        dec = 1e-6 + (lr_c - 1e-6) * 0.5 * (1 + jnp.cos(jnp.pi * t))
        return jnp.where(c < decay_start, warm, dec)

    return lr


def dynamic_budget_schedule(levels, cut_updates, anneal_updates, start: float = 1.0):
    """Dynamic pruning: after the i-th event (update ``cut_updates[i]``), the budget goes
    linearly from the kept fraction of level i to that of level i+1 over ``anneal_updates``
    (an int, or one per event), then stays there until the next event; after the last level,
    constant; ``start`` before the first event (third version: the kept fraction of the first
    level, as the fixed schedule from the middle of its first phase on)."""
    keeps = [1.0 - float(lv) for lv in levels]
    if isinstance(anneal_updates, int):
        anneal_updates = [anneal_updates] * len(levels)

    def frac(count):
        c = jnp.asarray(count, jnp.float32)
        res = jnp.asarray(start, jnp.float32)
        for i, u in enumerate(cut_updates):
            k0, k1 = keeps[i], keeps[min(i + 1, len(keeps) - 1)]
            v = k0 + (k1 - k0) * jnp.clip((c - u) / anneal_updates[i], 0.0, 1.0)
            res = jnp.where(c >= u, v, res)
        return res

    return frac


def error_trend(hist: dict, epoch: int, window: int):
    """(error, relative decrease per epoch) at ``epoch`` from the validation errors of the last
    ``window`` epochs, or None if one is missing. window 2: raw error and (E[t-2] - E[t]) / 2 / E[t]
    (first version of the rule); window >= 3: least-squares line through the last ``window``
    epochs, its value at ``epoch`` and its slope (less sensitive to the noise of one epoch)."""
    if window <= 2:
        if str(epoch) not in hist or str(epoch - 2) not in hist:
            return None
        et = hist[str(epoch)]
        return et, (hist[str(epoch - 2)] - et) / 2.0 / et
    ys = [hist.get(str(epoch - window + 1 + i)) for i in range(window)]
    if any(y is None for y in ys):
        return None
    xm, ym = (window - 1) / 2.0, sum(ys) / window
    b = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / sum((i - xm) ** 2 for i in range(window))
    fit = ym + b * (window - 1 - xm)
    return fit, -b / fit


def dynamic_decision(dyn: dict, cuts: list, hist: dict, epoch: int):
    """Rule for the next pruning event at the end of ``epoch`` -> (rule or None, slope).
    ``hist``: epoch (str) -> validation error (half A); ``cuts``: events so far, the last one
    with E_pre (error before it) and slope_pre (relative decrease per epoch before it), used
    when ``hist`` does not cover the epochs before it (first event).

    T compares the error with the pre-event trend: E_t <= E_pre * (1 - catchup * slope_pre * n),
    n epochs after the last pre-event epoch, i.e. the run has caught up ``catchup`` of the
    progress it would have made without the event (catchup 0: back to E_pre, first version)."""
    last = cuts[-1]
    w = int(dyn.get("slope_window", 2))
    n = epoch - last["epoch"] + 1  # epochs trained since the last event
    if n < max(int(dyn.get("min_gap", 4)), w if w > 2 else 3):
        return None, None
    et, slope = error_trend(hist, epoch, w)
    pre = error_trend(hist, last["epoch"] - 1, w) if w > 2 else None
    e_pre, s_pre = pre if pre else (last["E_pre"], last["slope_pre"])
    if e_pre is not None and s_pre is not None and et <= e_pre * (
            1.0 - float(dyn.get("catchup", 0.0)) * max(s_pre, 0.0) * n) and slope <= s_pre:
        return "T", slope
    # plateau: |slope| (window >= 3), so that a noisy rise of the error is not taken for one
    plat = abs(slope) if w > 2 else slope
    if plat < float(dyn.get("plateau", 0.0015)):
        return "P", slope
    if n >= int(dyn.get("max_gap", 16)):
        return "M", slope
    return None, slope


def virtual_epoch(x, cut_epochs, ref_cuts):
    """Dynamic pruning, paused schedule (third version): position on the fixed-schedule run's
    clock of the real position ``x`` (epochs, float or jnp array). ``cut_epochs``: the events
    decided so far (the first one at ``ref_cuts[0]``, as the fixed schedule); ``ref_cuts``: the
    fixed schedule's events. Before the first event the clocks agree; in the phase after event
    k the clock follows the fixed run for its ``ref_cuts[k+1] - ref_cuts[k]`` epochs, then stops
    at ``ref_cuts[k+1]`` until the next event is made (needs min_gap >= that spacing); after the
    last event it runs again, so the run replays the fixed run's final decay."""
    x = jnp.asarray(x, jnp.float32)
    v = x
    for k, c in enumerate(cut_epochs):
        if k + 1 < len(ref_cuts):
            vk = ref_cuts[k] + jnp.minimum(x - c, ref_cuts[k + 1] - ref_cuts[k])
        else:
            vk = ref_cuts[k] + (x - c)
        v = jnp.where(x >= c, vk, v)
    return v


def paused_lr_schedule(fixed_schedule, cut_epochs, ref_cuts, steps_per_epoch: int, offset: int):
    """Learning rate of the fixed-schedule run read on the paused clock (virtual_epoch):
    ``count`` = optimizer updates since the start of this run, ``offset`` = updates before it."""
    def lr(count):
        x = (jnp.asarray(count, jnp.float32) + offset) / steps_per_epoch
        return fixed_schedule(virtual_epoch(x, cut_epochs, ref_cuts) * steps_per_epoch)

    return lr


def dense_log_slopes(log_path: str, metric: str, window: int = 6) -> dict:
    """Reference trend for rule A: per epoch e of a dense (never pruned) run, the slope of
    log(validation error) per epoch, least-squares over ``window`` epochs around e."""
    ref = {}
    with open(log_path) as f:
        for line in f:
            j = json.loads(line)
            if "epoch" in j and f"val/{metric}" in j:
                ref[int(j["epoch"])] = float(np.log(j[f"val/{metric}"]))
    ep = sorted(ref)
    out = {}
    for e in ep:
        lo = max(ep[0], min(e - window // 2, ep[-1] - window + 1))
        xs = [x for x in range(lo, lo + window) if x in ref]
        out[e] = float(np.polyfit(xs, [ref[x] for x in xs], 1)[0])
    return out


def dynamic_decision_v3(dyn: dict, cuts: list, hist: dict, ref_slope, epoch: int):
    """Third version of the rule, at the end of ``epoch`` -> (rule or None, rate).
    ``rate`` = decrease per epoch of log(error of validation half A) over the last
    ``slope_window`` epochs (least squares), with, for rule "A", the reference trend removed:
    ``ref_slope(t)`` is the per-epoch change of log(error) of the dense run at the point of the
    learning-rate schedule where epoch t trained. The event is made when ``rate`` stays below
    ``threshold`` for ``consecutive`` epochs in a row (all windows after the last event):
      B (plateau)    the error no longer decreases: the run has learned what it can;
      A (dense gap)  the error no longer gains on the dense run: the event is absorbed;
      M              ``max_gap`` epochs since the last event;
    never less than ``min_gap`` epochs after the last event."""
    rule = dyn["rule"]
    last = cuts[-1]
    w = int(dyn.get("slope_window", 6))
    need = int(dyn.get("consecutive", 2))
    n = epoch - last["epoch"] + 1  # epochs trained since the last event
    if rule == "C":
        # C (channels already off): ``hist`` holds, per epoch, [share of the next event's cost
        # carried by channels whose weights are already off, cost-weighted mean relative norm
        # of the channels it would remove] (see channel_readiness). Event when that share
        # reaches ``ready_share``, or the mean norm has stopped decreasing (relative decrease
        # below ``ready_plateau`` over ``ready_lag`` epochs: waiting no longer switches them
        # off), for ``consecutive`` epochs in a row.
        if n < int(dyn.get("min_gap", 9)):
            return None, None
        lag = int(dyn.get("ready_lag", 3))

        def ok(t):
            r, r0 = hist.get(str(t)), hist.get(str(t - lag))
            if r is None or r0 is None or t - lag < last["epoch"]:
                return False
            return (r[0] >= float(dyn.get("ready_share", 0.9))
                    or (r0[1] - r[1]) < float(dyn.get("ready_plateau", 0.05)) * r0[1])

        r = hist.get(str(epoch))
        r = r[0] if r else None
        if all(ok(epoch - i) for i in range(need)):
            return "C", r
        if n >= int(dyn.get("max_gap", 25)):
            return "M", r
        return None, r
    if n < max(int(dyn.get("min_gap", 9)), w + need - 1):
        return None, None

    def rate(t):
        ts = list(range(t - w + 1, t + 1))
        if any(str(s) not in hist for s in ts):
            return None
        ys = np.log([hist[str(s)] for s in ts])
        if rule == "A":
            ys = ys - np.cumsum([ref_slope(s) for s in ts])
        return -float(np.polyfit(np.arange(w), ys, 1)[0])

    rates = [rate(epoch - i) for i in range(need)]
    if all(r is not None and r < float(dyn.get("threshold", 0.001)) for r in rates):
        return rule, rates[0]
    if n >= int(dyn.get("max_gap", 25)):
        return "M", rates[0]
    return None, rates[0]


def numuon_rank_schedule(cfg: dict, total_steps: int):
    """NuMuon cosine rank schedule: full rank for the first ``full_rank_frac`` of training,
    cosine from 1 to ``final_rank`` until ``anneal_end_frac``, then constant."""
    r_end = float(cfg.get("final_rank", 0.25))
    a = float(cfg.get("full_rank_frac", 0.1))
    b = float(cfg.get("anneal_end_frac", 0.8))

    def rank(step):
        t = jnp.clip((step / total_steps - a) / (b - a), 0.0, 1.0)
        return r_end + (1.0 - r_end) * 0.5 * (1.0 + jnp.cos(jnp.pi * t))

    return rank


def build_optimizer(config: dict, model, schedule, total_steps: int, budget_fn=None):
    wd = config["weight_decay"] if config["weight_decay"] != 0.0 else None
    clip = optax.clip_by_global_norm(config["grad_clip_norm"])
    name = config["optimizer"]
    spec = None
    if name == "muon":
        inner = optax.contrib.muon(
            learning_rate=schedule, weight_decay=wd, weight_decay_mask=weight_decay_mask(model)
        )
    elif name == "adamw":
        inner = optax.adamw(
            learning_rate=schedule,
            weight_decay=config["weight_decay"],
            mask=weight_decay_mask(model),
        )
    elif name in ("bmuon", "numuon"):
        cfg = config.get("bmuon", {})
        spec = build_channel_spec(model, cost_model=cfg.get("cost_model", "cg"))
        gradual = config.get("gradual")
        if name == "numuon":
            budget, ranks = 1.0, numuon_rank_schedule(config.get("numuon", {}), total_steps)
        elif budget_fn is not None:  # dynamic gradual pruning
            budget, ranks = budget_fn, None
        elif gradual and gradual.get("anneal_budget", False):
            budget = gradual_budget_schedule(gradual, total_steps // config["n_epochs"])
            ranks = None
        else:
            budget, ranks = budget_schedule(cfg, total_steps), None
        inner = bmuon(
            learning_rate=schedule,
            spec=spec,
            budget_fraction=budget,
            rank_schedule=ranks,
            group_lasso=cfg.get("group_lasso"),
            alpha=cfg.get("alpha", 0.5),
            refresh_every=cfg.get("refresh_every", 5),
            eps=cfg.get("eps", 1e-6),
            weight_decay=wd,
            weight_decay_keys=weight_decay_keys(model),
            selective_weight_decay=cfg.get("selective_weight_decay_prune"),
        )
    else:
        raise ValueError(f"optimizer {name} not supported")
    optim = optax.chain(clip, inner)
    accum = int(config.get("grad_accum_steps", 1))
    if accum > 1:
        optim = optax.MultiSteps(optim, every_k_schedule=accum)
    return optim, spec


# ------------------------------------------------------------------------- data


def load_datasets(config):
    def ase(path):
        return AseDBDataset(
            file_path=path, atomic_numbers=config["atomic_numbers"], cutoff=config["cutoff"],
            backend="jax",
        )

    paths = config["train_path"]
    train_dataset = ConcatDataset([ase(p) for p in paths]) if isinstance(paths, list) else ase(paths)
    atomic_indices = getattr(train_dataset, "atomic_indices", None)
    if "valid_frac" in config:
        train_dataset, val_dataset = train_dataset.split(valid_frac=config["valid_frac"])
    else:
        val_dataset = ase(config["valid_path"])
    frac = config.get("train_subset_frac")
    if frac and frac < 1.0:
        rng = np.random.default_rng(config.get("subset_seed", 0))
        idx = np.sort(rng.choice(len(train_dataset), int(frac * len(train_dataset)), replace=False))
        train_dataset = IndexDataset(train_dataset, idx)
    vfrac = config.get("valid_subset_frac")
    if vfrac and vfrac < 1.0:
        rng = np.random.default_rng(1)
        idx = np.sort(rng.choice(len(val_dataset), int(vfrac * len(val_dataset)), replace=False))
        val_dataset = IndexDataset(val_dataset, idx)
    if atomic_indices is not None:  # needed by nequix.data.average_atom_energies after a split
        train_dataset.atomic_indices = atomic_indices
    return train_dataset, val_dataset


def shard(dataset, rank: int, n: int):
    """Every n-th structure starting at ``rank`` (all shards have n//N or n//N + 1 items)."""
    if n == 1:
        return dataset
    out = IndexDataset(dataset, np.arange(rank, len(dataset), n))
    if hasattr(dataset, "atomic_indices"):
        out.atomic_indices = dataset.atomic_indices
    return out


def prefetch_n(loader, n: int, queue_size: int = 4):
    """Yield exactly ``n`` items of a fresh iteration of ``loader``, built in a thread.

    Unlike nequix.data.prefetch the thread stops after n items, so the loader is never
    advanced concurrently with the next epoch's iteration."""
    import queue
    import threading

    q = queue.Queue(maxsize=queue_size)

    def worker():
        try:
            it = iter(loader)
            for _ in range(n):
                q.put(next(it))
        except StopIteration:
            q.put(RuntimeError(f"loader ran out before {n} batches"))
        except Exception as e:  # noqa: BLE001
            q.put(e)
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def evaluate_sums(model, dataloader, energy_weight, force_weight, stress_weight, loss_type):
    """As nequix.train.evaluate, but returns (sum of metric * n_graphs, n_graphs) so that
    the shards of several processes can be added."""
    totals, count = defaultdict(float), 0.0
    for batch in prefetch(dataloader):
        n_graphs = float(jnp.sum(jraph.get_graph_padding_mask(batch)))
        val_loss, metrics = loss(model, batch, energy_weight, force_weight, stress_weight,
                                 loss_type)
        totals["loss"] += float(val_loss) * n_graphs
        for k, v in metrics.items():
            totals[k] += float(v) * n_graphs
        count += n_graphs
    return dict(totals), count


def _load_state_with_fallback(path: Path):
    bak = path.with_name(path.name + ".bak")
    if path.exists():
        try:
            return load_training_state(path)
        except Exception as e:
            if bak.exists():
                print(f"WARNING: {path.name} corrupted ({type(e).__name__}), loading backup", flush=True)
                return load_training_state(bak)
            raise
    if bak.exists():
        print(f"WARNING: {path.name} missing, loading backup", flush=True)
        return load_training_state(bak)
    return None


def _atomic_dump(path: Path, fn):
    tmp = path.with_name(path.name + ".tmp")
    fn(tmp)
    bak = path.with_name(path.name + ".bak")
    if path.exists():
        os.replace(path, bak)
    os.replace(tmp, path)


# --------------------------------------------------------------------- logging


class Logger:
    def __init__(self, out_dir: Path, config: dict, resume_id=None):
        self.path = out_dir / "log.jsonl"
        self.wandb = None
        if config.get("wandb", False):
            import wandb

            kw = {"project": config.get("wandb_project", "bmuon-nequix"), "config": config,
                  "name": config.get("run_name"), "dir": str(out_dir)}
            if resume_id:
                kw.update(id=resume_id, resume="allow")
            wandb.init(**kw)
            self.wandb = wandb

    @property
    def run_id(self):
        return getattr(getattr(self.wandb, "run", None), "id", None)

    def log(self, logs: dict, step: int):
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": int(step), **logs}) + "\n")
        if self.wandb:
            self.wandb.log(logs, step=int(step))
        print(f"step {int(step)}: {logs}", flush=True)


def allocation_logs(spec, alloc) -> dict:
    if spec is None or alloc is None:
        return {}
    alloc = np.asarray(alloc)
    logs = {
        "alloc/spent": float(spec.weights @ alloc / spec.weights.sum()),
        "alloc/frac_above_half": float((alloc > 0.5).mean()),
    }
    groups = defaultdict(list)
    for i, c in enumerate(spec.channels):
        groups[(c.layer, c.ir)].append(alloc[i])
    for (t, ir), v in groups.items():
        logs[f"alloc/b{t}_{ir}_mean"] = float(np.mean(v))
        logs[f"alloc/b{t}_{ir}_active"] = int(np.sum(np.asarray(v) > 0.5))
    return logs


def save_allocation(path: Path, spec, state):
    if spec is None or state is None:
        return
    np.savez(
        path,
        alloc=np.asarray(state.alloc),
        scores=np.asarray(state.scores),
        keep=np.asarray(state.keep),
        weights=spec.weights,
        layer=np.array([c.layer for c in spec.channels]),
        ir=np.array([c.ir for c in spec.channels]),
        copy=np.array([c.copy for c in spec.channels]),
    )


# ----------------------------------------------------------------------- train


def train(config_path: str, overrides: list | None = None, coordinator: str | None = None,
          num_processes: int = 1, process_id: int = 0):
    if num_processes > 1:
        jax.distributed.initialize(coordinator, num_processes, process_id)
        # jax.distributed installs a SIGTERM handler that the forked data-loader workers
        # inherit, so multiprocessing's exit hook (SIGTERM + join) would wait forever.
        atexit.register(lambda: [p.kill() for p in multiprocessing.active_children()])
    rank, n_proc = jax.process_index(), jax.process_count()
    main_process = rank == 0

    config = apply_overrides(load_config(config_path), overrides)
    out_dir = Path(config.get("out_dir", f"bmuon/runs/{Path(config_path).stem}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if main_process:
        with open(out_dir / "config.yml", "w") as f:
            yaml.safe_dump({**config, "num_processes": n_proc}, f)
    config["cache_dir"] = config.get("cache_dir") or os.environ.get("TMPDIR")

    train_dataset, val_dataset = load_datasets(config)
    n_train_total = len(train_dataset)
    if "atom_energies" in config:
        atom_energies = [config["atom_energies"][n] for n in config["atomic_numbers"]]
    else:
        atom_energies = average_atom_energies(train_dataset)
    keys = ["shift", "scale", "avg_n_neighbors", "max_n_edges", "max_n_nodes", "avg_n_nodes",
            "avg_n_edges"]
    stats = ({k: config[k] for k in keys} if all(k in config for k in keys)
             else dataset_stats(train_dataset, atom_energies))
    # statistics above are computed on the whole training set, identical in every process
    gradual = config.get("gradual")
    dyn = (gradual or {}).get("dynamic")
    init = config.get("init_from")
    if dyn and not init:
        raise ValueError("gradual.dynamic needs init_from (snapshot, alloc, epoch, ref_log)")
    if dyn:
        # two fixed halves of the validation set: A drives the pruning decisions, B is kept
        # for reporting; the full set (A + B) is logged as before
        perm = np.random.default_rng(int(dyn.get("split_seed", 0))).permutation(len(val_dataset))
        half = len(perm) // 2
        val_parts = {"a": IndexDataset(val_dataset, np.sort(perm[:half])),
                     "b": IndexDataset(val_dataset, np.sort(perm[half:]))}
    else:
        val_parts = {"": val_dataset}
    train_dataset = shard(train_dataset, rank, n_proc)
    val_parts = {k: shard(v, rank, n_proc) for k, v in val_parts.items()}

    num_devices = jax.local_device_count()
    workers = config.get("num_workers", 16)
    loader_kw = dict(
        batch_size=config["batch_size"], max_n_nodes=stats["max_n_nodes"],
        max_n_edges=stats["max_n_edges"], avg_n_nodes=stats["avg_n_nodes"],
        avg_n_edges=stats["avg_n_edges"], num_workers=workers,
    )
    train_loader = ParallelLoader(DataLoader(train_dataset, shuffle=True, **loader_kw), num_devices)
    val_loaders = {k: DataLoader(v, shuffle=False, **loader_kw) for k, v in val_parts.items()}

    model = Nequix(
        jax.random.key(config.get("seed", 0)),
        n_species=len(config["atomic_numbers"]),
        hidden_irreps=config["hidden_irreps"],
        lmax=config["lmax"],
        cutoff=config["cutoff"],
        n_layers=config["n_layers"],
        radial_basis_size=config["radial_basis_size"],
        radial_mlp_size=config["radial_mlp_size"],
        radial_mlp_layers=config["radial_mlp_layers"],
        radial_polynomial_p=config["radial_polynomial_p"],
        mlp_init_scale=config["mlp_init_scale"],
        index_weights=config["index_weights"],
        layer_norm=config["layer_norm"],
        shift=stats["shift"],
        scale=stats["scale"],
        avg_n_neighbors=stats["avg_n_neighbors"],
        atom_energies=atom_energies,
        kernel=config["kernel"],
    )
    # optional: wider tensor products (tp_expand) or a given per-block architecture
    # (tp_input_irreps); snapshots then load with bmuon.model.load_pruned
    model, tp_irreps = apply_tp_config(model, config, jax.random.fold_in(jax.random.key(config.get("seed", 0)), 7))
    config_to_save = {**config, **stats}
    if tp_irreps is not None:
        config_to_save["tp_input_irreps"] = tp_irreps
        if main_process:
            print(f"tensor-product input irreps per block: {tp_irreps}", flush=True)

    accum = int(config.get("grad_accum_steps", 1))
    if n_proc > 1:
        # same number of micro-steps in every process (dynamic batching gives each shard a
        # different number of batches, and a missing step would hang the collectives); each
        # batch holds at most batch_size structures, so every shard has at least this many.
        micro_per_epoch = (n_train_total // n_proc) // (config["batch_size"] * num_devices)
    else:
        micro_per_epoch = len(train_dataset) // (config["batch_size"] * num_devices)
    steps_per_epoch = max(1, micro_per_epoch // accum)  # optimizer updates per epoch
    total_steps = config["n_epochs"] * steps_per_epoch
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=config["learning_rate"] * config["warmup_factor"],
        peak_value=config["learning_rate"],
        end_value=1e-6,
        warmup_steps=int(config["warmup_epochs"] * steps_per_epoch),
        decay_steps=total_steps,
    )
    budget_fn, upd_offset = None, 0
    if dyn:
        levels = [float(lv) for lv in gradual["levels"]]
        e0 = int(init["epoch"]) + 1  # first epoch of this run, the first event happens before it
        upd_offset = e0 * steps_per_epoch  # optimizer updates of the earlier run (for the lr log)
        dstate_path = out_dir / "dynamic.json"
        v3 = "rule" in dyn  # third version: paused fixed schedule, rule A or B
        if v3:
            # the fixed-schedule run: its events and its learning rate over ref_epochs
            ref_cuts = [int(e) + 1 for e in gradual["prune_after_epochs"]]
            ref_epochs = int(dyn.get("ref_epochs", 100))
            fixed_schedule = optax.warmup_cosine_decay_schedule(
                init_value=config["learning_rate"] * config["warmup_factor"],
                peak_value=config["learning_rate"], end_value=1e-6,
                warmup_steps=int(config["warmup_epochs"] * steps_per_epoch),
                decay_steps=ref_epochs * steps_per_epoch)
            if int(dyn.get("min_gap", 9)) < max(b - a for a, b in zip(ref_cuts, ref_cuts[1:])):
                raise ValueError("min_gap must be at least the fixed schedule's spacing")
            if dyn["rule"] not in ("A", "B", "C"):
                raise ValueError(f"gradual.dynamic.rule {dyn['rule']}: A, B or C")
            done0 = int(init.get("events_done", 0))  # events already in the snapshot
            dense_slope = (dense_log_slopes(dyn["ref_dense_log"], dyn.get("metric", "force_mae"),
                                            int(dyn.get("ref_window", 6)))
                           if dyn["rule"] == "A" else None)
        if dstate_path.exists():
            with open(dstate_path) as f:
                dstate = json.load(f)
        elif v3:
            # events already made by the fixed-schedule run (in the snapshot), or the first one
            # still ahead at its fixed epoch
            dstate = {"e0": e0, "version": 3, "hist": {}, "cuts": [
                {"epoch": ref_cuts[i], "level": levels[i], "rule": "fixed"}
                for i in range(max(done0, 1))]}
        else:
            # relative decrease per epoch before the first event, from the earlier run's log
            ref = {}
            with open(init["ref_log"]) as f:
                for line in f:
                    j = json.loads(line)
                    if "epoch" in j and "val/force_mae" in j:
                        ref[int(j["epoch"])] = j["val/" + dyn.get("metric", "force_mae")]
            s0 = error_trend({str(e): v for e, v in ref.items()}, e0 - 1,
                             int(dyn.get("slope_window", 2)))[1]
            # first event at once (e0), or after training unpruned up to dyn.first_event
            first = max(e0, int(dyn.get("first_event", e0)))
            dstate = {"e0": e0, "hist": {}, "cuts": [
                {"epoch": first, "level": levels[0], "rule": "start", "E_pre": None, "slope_pre": s0}]}

        def dyn_end():
            c = dstate["cuts"]
            tail = ref_epochs - ref_cuts[-1] if v3 else int(dyn.get("decay_epochs", 25))
            return c[-1]["epoch"] + tail if len(c) == len(levels) else None

        def ref_slope(t):
            """Rule A: per-epoch change of log(error) of the dense run at the point of the
            fixed schedule where epoch t trained (paused clock)."""
            ce = [c["epoch"] for c in dstate["cuts"] if c["epoch"] <= t]
            ve = int(np.floor(float(virtual_epoch(t, ce, ref_cuts)) + 1e-4))
            return dense_slope[min(max(ve, min(dense_slope)), max(dense_slope))]

        def dyn_schedules():
            cu = [(c["epoch"] - e0) * steps_per_epoch for c in dstate["cuts"]]
            if v3:
                ce = [c["epoch"] for c in dstate["cuts"]]
                lr = paused_lr_schedule(fixed_schedule, ce, ref_cuts, steps_per_epoch, upd_offset)
                # budget as the fixed schedule: to the next level over the first half of the
                # fixed phase after each event, then constant
                anneal = [max(1, ((b - a) * steps_per_epoch) // 2)
                          for a, b in zip(ref_cuts, ref_cuts[1:])] + [1]
                return lr, dynamic_budget_schedule(levels, cu, anneal, start=1.0 - levels[0])
            last = cu[-1] if len(cu) == len(levels) else None
            lr = dynamic_lr_schedule(dyn, config["warmup_factor"], steps_per_epoch, last)
            anneal = max(1, int(float(dyn.get("anneal_epochs", 2)) * steps_per_epoch))
            return lr, dynamic_budget_schedule(levels, cu, anneal)

        schedule, budget_fn = dyn_schedules()
    optim, spec = build_optimizer(config, model, schedule, total_steps, budget_fn)
    if spec is not None and main_process:
        print(f"BMuon channels ({spec.num_channels}):\n{spec.summary()}", flush=True)
    if n_proc > 1:
        print(f"process {rank}/{n_proc}: {len(train_dataset)} train structures, "
              f"{micro_per_epoch} micro-steps per epoch", flush=True)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    model = jax.device_put_replicated(model, jax.local_devices())
    opt_state = jax.device_put_replicated(opt_state, jax.local_devices())
    ema_model = jax.tree.map(lambda x: x.copy(), model)
    step, start_epoch, best_val_loss, run_id = jnp.array(0), 0, float("inf"), None

    save_every = int(config.get("save_every_steps", 0))  # 0 = checkpoint only at epoch end
    state_path = Path(config.get("state_path") or out_dir / "state.pkl")
    skip_micro = 0
    loaded = _load_state_with_fallback(state_path)
    if loaded is not None:
        (model, ema_model, _, opt_state, step, start_epoch, best_val_loss,
         run_id) = loaded
        # Rebuild optim from loaded model: weight_decay_mask must use the same
        # FunctionalLinear objects as the model, or jax.tree.map crashes on resume.
        optim, _ = build_optimizer(config, jax.tree.map(lambda x: x[0], model), schedule, total_steps,
                                   budget_fn)
        if save_every and n_proc > 1:
            # state.pkl may have been written mid-epoch: recover the epoch and how many of its
            # micro-steps were already done from the (fixed) global micro-step counter.
            start_epoch, skip_micro = divmod(int(step), micro_per_epoch)
        print(f"resumed from {state_path} at epoch {start_epoch}"
              + (f" (skip {skip_micro} micro-steps)" if skip_micro else ""), flush=True)
    elif init:
        # start from the (EMA) snapshot of an earlier run at the end of epoch init.epoch; fresh
        # optimizer state; the step counter is placed at the start of epoch e0 for bookkeeping
        single = jax.tree.map(lambda x: x[0], model)
        with open(init["snapshot"], "rb") as f:
            f.readline()
            single = eqx.tree_deserialise_leaves(f, single)
        optim, _ = build_optimizer(config, single, schedule, total_steps, budget_fn)
        opt_state = jax.device_put_replicated(optim.init(eqx.filter(single, eqx.is_array)),
                                              jax.local_devices())
        model = jax.device_put_replicated(single, jax.local_devices())
        ema_model = jax.tree.map(lambda x: x.copy(), model)
        start_epoch, step = e0, jnp.array(e0 * micro_per_epoch)
        print(f"started from {init['snapshot']} (end of epoch {e0 - 1})", flush=True)
    init_scores, init_keep = None, None
    if init and init.get("keep"):
        # prune_epochNNN.npz of the earlier run: its first event is reproduced exactly
        init_keep = np.asarray(np.load(init["keep"])["keep"], bool)
        if spec is None or len(init_keep) != spec.num_channels:
            raise ValueError(f"{init['keep']}: {len(init_keep)} channels, model has "
                             f"{None if spec is None else spec.num_channels}")
    if init and init.get("alloc"):
        init_scores = np.asarray(np.load(init["alloc"])["alloc"], np.float64)
        if spec is None or len(init_scores) != spec.num_channels:
            raise ValueError(f"{init['alloc']}: {len(init_scores)} channels, model has "
                             f"{None if spec is None else spec.num_channels}")
    logger = Logger(out_dir, config, run_id) if main_process else None

    psum = jax.pmap(lambda x: jax.lax.psum(x, "device"), axis_name="device")

    def all_sum(values: np.ndarray) -> np.ndarray:
        """Sum a host vector over all processes (zeros on the extra local devices)."""
        x = np.zeros((num_devices, len(values)), np.float32)
        x[0] = values
        return np.asarray(psum(x))[0]

    def make_train_step(optim):
        # rebuilt (and recompiled) when the schedules change (dynamic pruning events)
        @functools.partial(eqx.filter_pmap, in_axes=(0, 0, None, 0, 0), axis_name="device")
        def train_step(model, ema_model, step, opt_state, batch):
            (total_loss, metrics), grads = eqx.filter_value_and_grad(loss, has_aux=True)(
                model, batch, config["energy_weight"], config["force_weight"],
                config["stress_weight"], config["loss_type"],
            )
            grads = jax.lax.pmean(grads, axis_name="device")
            total_loss, metrics = jax.lax.pmean((total_loss, metrics), axis_name="device")
            metrics["grad_norm"] = optax.global_norm(grads)
            updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
            model = eqx.apply_updates(model, updates)
            # EMA once per optimizer update (with accumulation, updates are zero in between)
            ema_step = step // accum
            decay = jnp.minimum(config["ema_decay"], (1 + ema_step) / (10 + ema_step))
            decay = jnp.where((step + 1) % accum == 0, decay, 1.0)
            ema_params, ema_static = eqx.partition(ema_model, eqx.is_array)
            new_ema = jax.tree.map(
                lambda ep, mp: ep * decay + mp * (1 - decay), ema_params, eqx.filter(model, eqx.is_array)
            )
            return model, eqx.combine(ema_static, new_ema), opt_state, total_loss, metrics

        return train_step

    train_step = make_train_step(optim)

    def evaluate_parts(ema_single):
        """Validation metrics per part ("" = whole set, or halves "a" and "b") and of the
        whole set, summed over all processes."""
        out, sums_all, count_all = {}, defaultdict(float), 0.0
        for part, vl in val_loaders.items():
            sums, count = evaluate_sums(ema_single, vl, config["energy_weight"],
                                        config["force_weight"], config["stress_weight"],
                                        config["loss_type"])
            names = sorted(sums)
            tot = all_sum(np.array([sums[k] for k in names] + [count], np.float64))
            out[part] = {k: tot[i] / tot[-1] for i, k in enumerate(names)}
            for i, k in enumerate(names):
                sums_all[k] += tot[i]
            count_all += tot[-1]
        full = {k: v / count_all for k, v in sums_all.items()}
        return full, ({} if "" in out else out)

    def part_logs(parts):
        return {f"val_{p}/{k}": float(v) for p, m in parts.items() for k, v in m.items()}

    def current_bmuon_state():
        s = find_bmuon_state(opt_state)
        return None if s is None else jax.tree.map(lambda x: x[0], s)

    gradual = config.get("gradual")
    by_key = {s.keypath: s for s in spec.slices} if spec is not None else {}

    def mask_slices(tree, keep):
        """Zero the slices of the dropped channels (leaves may carry the pmap device axis)."""
        def f(path, x):
            sl = by_key.get(jax.tree_util.keystr(path))
            if sl is None or not eqx.is_array(x):
                return x
            shape = [1] * x.ndim
            shape[x.ndim - 2 + sl.axis] = -1
            return x * jnp.asarray(keep[sl.channel_ids], x.dtype).reshape(shape)
        return jax.tree_util.tree_map_with_path(f, tree)

    def maybe_prune(epoch, model, ema_model, opt_state):
        """Gradual pruning: at the start of the epoch following each pruning event, remove
        (zero for good) the lowest-scored surviving channels down to the event's level.
        Idempotent, so it is a no-op after a resume (the mask lives in the optimizer state)."""
        if not gradual or spec is None:
            return model, ema_model, opt_state
        if dyn:
            done = [c["level"] for c in dstate["cuts"] if c["epoch"] <= epoch]
        else:
            done = [lv for e, lv in zip(gradual["prune_after_epochs"], gradual["levels"]) if e < epoch]
        if not done:
            return model, ema_model, opt_state
        level = float(done[-1])
        bs = jax.tree.map(lambda x: x[0], find_bmuon_state(opt_state))
        keep_old = np.asarray(bs.keep) > 0
        by = gradual.get("by", "count")  # "cost": levels are fractions of the budget cost (cost_model)
        if by == "count" and keep_old.sum() <= spec.num_channels - round(level * spec.num_channels):
            return model, ema_model, opt_state
        if init_scores is not None and keep_old.all() and len(done) == 1:
            # first event of a run started from a snapshot: the fresh optimizer state has no
            # allocation yet, use the earlier run's allocation at the snapshot epoch
            scores = init_scores.copy()
        elif gradual.get("score", "magnitude") == "alloc":
            scores = np.asarray(bs.alloc, np.float64).copy()
        else:
            scores = magnitude_scores(jax.tree.map(lambda x: x[0], model), spec)
        scores[~keep_old] = -np.inf
        keep = select_channels(scores, spec, level, by=by,
                               min_keep=int(gradual.get("min_keep", 1))) & keep_old
        if init_keep is not None and keep_old.all() and len(done) == 1:
            # first event: the channels kept by the earlier run at its own first event
            keep = init_keep.copy()
        if np.array_equal(keep, keep_old):  # level already reached (e.g. after a resume)
            return model, ema_model, opt_state
        keep_f = keep.astype(np.float32)
        model, ema_model = mask_slices(model, keep_f), mask_slices(ema_model, keep_f)

        def reset(st):
            return st._replace(
                mu=mask_slices(st.mu, keep_f),
                # paper: the allocation of every surviving channel is reset to one
                alloc=jnp.broadcast_to(jnp.where(keep, 1.0, 1e-6).astype(st.alloc.dtype),
                                       st.alloc.shape),
                keep=jnp.broadcast_to(jnp.asarray(keep_f), st.keep.shape),
            )

        opt_state = map_bmuon_state(opt_state, reset)
        if main_process:
            w = np.asarray(spec.weights, np.float64)
            cost_kept = float(w[keep].sum() / w.sum())
            print(f"gradual pruning before epoch {epoch}: level {level:.2f} (by {by}), "
                  f"{int(keep.sum())}/{spec.num_channels} channels kept, cost kept {cost_kept:.3f}", flush=True)
            np.savez(out_dir / f"prune_epoch{epoch:03d}.npz", keep=keep, scores=scores, level=level)
            ev = {"prune/level": level, "prune/kept": int(keep.sum()),
                  "prune/cost_kept": cost_kept, "epoch_start": epoch}
            if dyn:
                ev["prune/rule"] = next(c["rule"] for c in dstate["cuts"] if c["epoch"] == epoch)
            logger.log(ev, step)
        return model, ema_model, opt_state

    def channel_readiness(model, next_level):
        """Rule C: share of the cost of the next event (the channels it would remove now, as
        maybe_prune chooses them) carried by channels already off, i.e. whose coupled weight
        norm is below ``mag_threshold`` times the median of the surviving channels of their
        (block, irrep) group. Same value in every process (replicated weights and state)."""
        bs = jax.tree.map(lambda x: x[0], find_bmuon_state(opt_state))
        keep_old = np.asarray(bs.keep) > 0
        by = gradual.get("by", "count")
        if gradual.get("score", "magnitude") == "alloc":
            scores = np.asarray(bs.alloc, np.float64).copy()
        else:
            scores = magnitude_scores(jax.tree.map(lambda x: x[0], model), spec)
        scores[~keep_old] = -np.inf
        keep_new = select_channels(scores, spec, next_level, by=by,
                                   min_keep=int(gradual.get("min_keep", 1))) & keep_old
        cut = keep_old & ~keep_new
        mag = magnitude_scores(jax.tree.map(lambda x: x[0], model), spec)
        rel = np.full(len(mag), np.inf)
        for ids in groups_ids:
            alive = ids[keep_old[ids]]
            if len(alive):
                med = np.median(mag[alive])
                rel[ids] = mag[ids] / med if med > 0 else 0.0
        w = np.asarray(spec.weights, np.float64)
        off = cut & (rel < float(dyn.get("mag_threshold", 0.1)))
        if not cut.any():
            return [1.0, 0.0]
        return [float(w[off].sum() / w[cut].sum()), float((w[cut] * rel[cut]).sum() / w[cut].sum())]

    if spec is not None:
        _g = defaultdict(list)
        for i, c in enumerate(spec.channels):
            _g[(c.layer, c.ir)].append(i)
        groups_ids = [np.array(v) for v in _g.values()]

    def write_dstate():
        if main_process:
            _atomic_dump(dstate_path, lambda p: p.write_text(json.dumps(dstate, indent=1)))

    if dyn and v3 and loaded is None and done0 > 0:
        # fresh start from a snapshot taken after done0 events of the fixed-schedule run: its
        # BMuon allocation, scores and mask at that epoch (alloc_epochNNN.npz) go into the new
        # optimizer state, and the mask is applied again to the weights (already zero there)
        a = np.load(init["alloc"])
        keep0 = np.asarray(a["keep"]) > 0
        if spec is None or len(keep0) != spec.num_channels:
            raise ValueError(f"{init['alloc']}: does not match the model")
        w = np.asarray(spec.weights, np.float64)
        removed = 1.0 - float(w[keep0].sum() / w.sum())
        if removed < levels[done0 - 1] - 1e-6 or (done0 < len(levels) and removed >= levels[done0]):
            raise ValueError(f"{init['alloc']}: {removed:.4f} of the cost removed, "
                             f"not level {levels[done0 - 1]}")
        keep_f = keep0.astype(np.float32)
        model, ema_model = mask_slices(model, keep_f), mask_slices(ema_model, keep_f)
        opt_state = map_bmuon_state(opt_state, lambda st: st._replace(
            alloc=jnp.broadcast_to(jnp.asarray(a["alloc"], st.alloc.dtype), st.alloc.shape),
            scores=jnp.broadcast_to(jnp.asarray(a["scores"], st.scores.dtype), st.scores.shape),
            keep=jnp.broadcast_to(jnp.asarray(keep_f, st.keep.dtype), st.keep.shape)))
        if main_process:
            print(f"{done0} event(s) already made: {int(keep0.sum())}/{spec.num_channels} channels "
                  f"kept, {removed:.4f} of the cost removed", flush=True)

    for epoch in range(start_epoch, config["n_epochs"]):
        if dyn and dyn_end() is not None and epoch >= dyn_end():
            break
        if dyn and epoch == e0 and str(e0 - 1) not in dstate["hist"]:
            # error of the starting snapshot (before the first event), once
            full, parts = evaluate_parts(jax.tree.map(lambda x: x[0], ema_model))
            metric = dyn.get("metric", "force_mae")
            ea = float(parts["a"][metric])
            dstate["hist"][str(e0 - 1)] = ea
            if v3:
                # earlier epochs since the last event, from the fixed-schedule run's log (whole
                # validation set), rescaled to half A by the ratio measured on this snapshot
                ratio = ea / float(full[metric])
                with open(init["ref_log"]) as f:
                    for line in f:
                        j = json.loads(line)
                        e = j.get("epoch")
                        if (e is not None and f"val/{metric}" in j and "note" not in j
                                and dstate["cuts"][-1]["epoch"] <= e < e0 - 1):
                            dstate["hist"][str(e)] = float(j[f"val/{metric}"]) * ratio
            else:
                dstate["cuts"][0]["E_pre"] = ea
            write_dstate()
            if main_process:
                logger.log({**{f"val/{k}": float(v) for k, v in full.items()}, **part_logs(parts),
                            "epoch": e0 - 1, "note": "starting snapshot"}, step)
        model, ema_model, opt_state = maybe_prune(epoch, model, ema_model, opt_state)
        t0 = time.time()
        train_loader.loader.set_epoch(epoch)
        batches = prefetch_n(train_loader, micro_per_epoch) if n_proc > 1 else prefetch(train_loader)
        to_skip = skip_micro if epoch == start_epoch else 0
        for bi, batch in enumerate(batches):
            if bi < to_skip:  # micro-steps already done before a crash: advance the loader only
                continue
            model, ema_model, opt_state, total_loss, metrics = train_step(
                model, ema_model, step, opt_state, batch
            )
            step = step + 1
            if main_process and save_every and n_proc > 1 and int(step) % save_every == 0:
                _atomic_dump(state_path, lambda p: save_training_state(
                    p, model, ema_model, optim, opt_state, step, epoch, best_val_loss,
                    wandb_run_id=(logger.run_id if logger else None)))
            if step % config["log_every"] == 0 and main_process:
                logs = {"train/loss": total_loss.mean().item(),
                        "learning_rate": float(schedule(step // accum - upd_offset)),
                        "time/elapsed": time.time() - t0}
                logs.update({f"train/{k}": v.mean().item() for k, v in metrics.items()})
                bs = current_bmuon_state()
                if bs is not None:
                    logs.update(allocation_logs(spec, bs.alloc))
                logger.log(logs, step)

        ema_single = jax.tree.map(lambda x: x[0], ema_model)
        val, parts = evaluate_parts(ema_single)
        dlogs, precut = {}, False
        if dyn:
            # decision for the next event, identical in every process (validation is summed
            # over all of them); a decision for a later epoch left by a crash is taken again
            ea = float(parts["a"][dyn.get("metric", "force_mae")])
            dstate["hist"][str(epoch)] = ea
            before = [c["epoch"] for c in dstate["cuts"]]
            # the first (start) event is fixed in advance, it may still be ahead
            dstate["cuts"] = [c for i, c in enumerate(dstate["cuts"]) if i == 0 or c["epoch"] <= epoch]
            rule, slope = None, None
            first = dstate["cuts"][0]
            if first["epoch"] == epoch + 1 and epoch >= e0:
                # last epoch before a delayed start event: its pre-event error and trend, and
                # the full training state (as before every later event)
                tr = error_trend(dstate["hist"], epoch, int(dyn.get("slope_window", 2)))
                first["E_pre"] = ea
                if tr is not None:
                    first["slope_pre"] = tr[1]
                precut = True
            elif v3 and len(dstate["cuts"]) < len(levels) and first["epoch"] <= epoch:
                if dyn["rule"] == "C":
                    dstate.setdefault("ready", {})[str(epoch)] = channel_readiness(
                        model, levels[len(dstate["cuts"])])
                rule, slope = dynamic_decision_v3(
                    dyn, dstate["cuts"], dstate["ready"] if dyn["rule"] == "C" else dstate["hist"],
                    ref_slope, epoch)
                if rule:
                    dstate["cuts"].append({"epoch": epoch + 1, "level": levels[len(dstate["cuts"])],
                                           "rule": rule, "rate": slope, "E_pre": ea})
                    precut = True
            elif len(dstate["cuts"]) < len(levels) and first["epoch"] <= epoch:
                rule, slope = dynamic_decision(dyn, dstate["cuts"], dstate["hist"], epoch)
                if rule:
                    dstate["cuts"].append({"epoch": epoch + 1, "level": levels[len(dstate["cuts"])],
                                           "rule": rule, "E_pre": ea, "slope_pre": slope})
                    precut = True
            if [c["epoch"] for c in dstate["cuts"]] != before:
                schedule, budget_fn = dyn_schedules()
                optim, _ = build_optimizer(config, jax.tree.map(lambda x: x[0], model), schedule,
                                           total_steps, budget_fn)
                train_step = make_train_step(optim)
            dlogs = {"dyn/events_decided": len(dstate["cuts"]), "dyn/rule": rule or "",
                     "dyn/slope": slope, "dyn/end_epoch": dyn_end()}
            if v3:
                # rate: decrease of log(error) per epoch (rule A: minus the dense trend) that
                # the rule compared with its threshold; position of this epoch on the fixed clock
                ce = [c["epoch"] for c in dstate["cuts"] if c["epoch"] <= epoch]
                dlogs["dyn/virtual_epoch"] = float(virtual_epoch(epoch, ce, ref_cuts))
                if dyn["rule"] == "A":
                    dlogs["dyn/ref_slope"] = ref_slope(epoch)
                if dyn["rule"] == "C" and str(epoch) in dstate.get("ready", {}):
                    dlogs["dyn/ready_share"], dlogs["dyn/ready_mean_norm"] = dstate["ready"][str(epoch)]
        if not main_process:
            print(f"process {rank}: epoch {epoch} done in {time.time() - t0:.0f} s", flush=True)
            continue
        if dyn:
            write_dstate()
        if val["loss"] < best_val_loss:
            best_val_loss = float(val["loss"])
            save_model(out_dir / "checkpoint.nqx", ema_single, config_to_save)
        save_model(out_dir / "last.nqx", ema_single, config_to_save)
        snap_every = int(config.get("snapshot_every_epochs", 0))  # 0 = no periodic snapshots
        last_epoch = (dyn_end() if dyn and dyn_end() is not None else config["n_epochs"]) - 1
        if snap_every and (epoch % snap_every == 0 or epoch == last_epoch):
            # permanent (never overwritten) snapshot to prune/compare along the budget anneal
            save_model(out_dir / f"snap_epoch{epoch:03d}.nqx", ema_single, config_to_save)
        bs = current_bmuon_state()
        save_allocation(out_dir / f"alloc_epoch{epoch:03d}.npz", spec, bs)
        _atomic_dump(state_path, lambda p: save_training_state(
            p, model, ema_model, optim, opt_state, step, epoch + 1, best_val_loss,
            wandb_run_id=logger.run_id))
        if precut:
            # full training state just before the next event, to branch from it later (copy
            # into a new out_dir as state.pkl, with this dynamic.json cut after this epoch)
            import shutil
            tag = f"precut_epoch{epoch + 1:03d}"
            shutil.copy2(state_path, out_dir / f"{tag}_state.pkl")
            shutil.copy2(dstate_path, out_dir / f"{tag}_dynamic.json")
            save_model(out_dir / f"{tag}_snap.nqx", ema_single, config_to_save)
        logs = {f"val/{k}": float(v) for k, v in val.items()}
        logs.update(part_logs(parts))
        logs.update(dlogs)
        logs.update({"epoch": epoch, "time/epoch": time.time() - t0})
        if bs is not None:
            logs.update(allocation_logs(spec, bs.alloc))
        logger.log(logs, step)

    if main_process:
        (out_dir / "DONE").touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. bmuon.budget=0.3")
    parser.add_argument("--coordinator", default=None, help="host:port of process 0")
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--process-id", type=int, default=0)
    args = parser.parse_args()
    train(args.config_path, args.set, args.coordinator, args.num_processes, args.process_id)


if __name__ == "__main__":
    main()
