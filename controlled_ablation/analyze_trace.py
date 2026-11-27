"""Summarize selector traces written by `run.py --log-dir`.

Question answered: do the constraint contexts separate operator quality?

Use the traces of the `random` selector for the main answer: its operator choice is independent
of the context, so differences in reward between contexts are not caused by the selector itself.
For adaptive selectors the same tables are descriptive only.

The permutation test shuffles context labels inside (operator pair, run phase) cells, so a
context effect that only reflects "early iterations are easier" is not counted. Run phase =
iterations 1-5, up to 20, then up to 10/25/50/75/100% of the run, so the fast early transient
is separated from the rest. Iterations of one trajectory are autocorrelated, so treat p as a
screening signal, not a final p-value.
"""
import argparse
import csv
import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

NCTX = 4
PHASE_STRIDE = 8  # at most 7 phase bins per run
SCORES = (5, 2, 1, 0.5)
OUTCOMES = ("best", "better", "accept", "reject")
DESTROY = ("rand", "exp", "route")
REPAIR = ("greedy", "regret")


def load(folder, selectors):
    rows = []
    for path in sorted(Path(folder).glob("trace_*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if selectors and row["selector"] not in selectors:
                    continue
                row["_run"] = path.name
                rows.append(row)
    return rows


def phase_of(iteration, length):
    edges = sorted({5, 20, int(0.1 * length), int(0.25 * length),
                    int(0.5 * length), int(0.75 * length)})
    return bisect_left(edges, iteration)


def to_arrays(rows, scores=SCORES):
    length = {}
    for row in rows:
        length[row["_run"]] = max(length.get(row["_run"], 0), int(row["iteration"]))
    ctx = np.array([int(r["context"]) for r in rows])
    destroy = np.array([int(r["destroy"]) for r in rows])
    repair = np.array([int(r["repair"]) for r in rows])
    outcome = np.array([int(r["outcome"]) for r in rows])
    phase = np.array([phase_of(int(r["iteration"]), length[r["_run"]]) for r in rows])
    pair = destroy * len(REPAIR) + repair
    return {
        "ctx": ctx, "destroy": destroy, "repair": repair, "pair": pair, "outcome": outcome,
        "phase": phase, "strata": pair * PHASE_STRIDE + phase,
        "reward": np.array(scores, dtype=float)[outcome],
        "max_load": np.array([float(r["max_load"]) for r in rows]),
        "near_due": np.array([float(r["near_due_share"]) for r in rows]),
        "veh_cur": np.array([int(r["vehicles_current"]) for r in rows]),
        "veh_cand": np.array([int(r["vehicles_candidate"]) if r["vehicles_candidate"] != ""
                              else -1 for r in rows]),
        "dist_cur": np.array([float(r["distance_current"]) for r in rows]),
        "dist_cand": np.array([float(r["distance_candidate"]) if r["distance_candidate"] != ""
                               else float("nan") for r in rows]),
        "runs": len(length),
    }


def heterogeneity(ctx, strata, reward, permutations=2000, rng=None):
    """Stratified permutation test: does context explain reward within each stratum?"""
    rng = rng or np.random.default_rng(0)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]

    def statistic(labels):
        total = 0.0
        for idx in groups:
            r = reward[idx]
            n = np.bincount(labels[idx], minlength=NCTX)
            s = np.bincount(labels[idx], weights=r, minlength=NCTX)
            seen = n > 0
            total += float(np.sum(n[seen] * (s[seen] / n[seen] - r.mean()) ** 2))
        return total

    observed = statistic(ctx)
    labels = ctx.copy()
    exceed = 0
    for _ in range(permutations):
        for idx in groups:
            labels[idx] = rng.permutation(ctx[idx])
        exceed += statistic(labels) >= observed - 1e-12
    return observed, (exceed + 1) / (permutations + 1)


def report(name, data, min_n, permutations, rng):
    n = len(data["ctx"])
    print(f"== selector: {name}  ({data['runs']} runs, {n} iterations)")
    share = np.bincount(data["ctx"], minlength=NCTX) / n
    counts = np.bincount(data["ctx"], minlength=NCTX)
    print("context visits: " + "  ".join(
        f"ctx{k} {count} ({100 * share[k]:.1f}%)" for k, count in enumerate(counts)))
    for key, label in (("max_load", "max route load/cap"), ("near_due", "near-due share")):
        q = np.quantile(data[key], [0, 0.25, 0.5, 0.75, 1])
        print(f"{label:19} min/25/50/75/max: " + "  ".join(f"{v:.2f}" for v in q))
    mix = np.bincount(data["outcome"], minlength=len(OUTCOMES)) / n
    print("outcome mix:    " + "  ".join(f"{o} {100 * v:.1f}%" for o, v in zip(OUTCOMES, mix)))

    print("\nmean reward (n) by operator pair and context   [* = best pair in that context, n>=%d]"
          % min_n)
    cells = {}
    for p in range(len(DESTROY) * len(REPAIR)):
        for k in range(NCTX):
            m = (data["pair"] == p) & (data["ctx"] == k)
            cells[p, k] = (data["reward"][m].mean() if m.any() else float("nan"), int(m.sum()))
    best = {}
    for k in range(NCTX):
        valid = [(cells[p, k][0], p) for p in range(len(DESTROY) * len(REPAIR))
                 if cells[p, k][1] >= min_n]
        best[k] = max(valid)[1] if valid else None
    print(f"{'':14}" + "".join(f"{'ctx' + str(k):>15}" for k in range(NCTX)))
    for p in range(len(DESTROY) * len(REPAIR)):
        label = f"{DESTROY[p // len(REPAIR)]}+{REPAIR[p % len(REPAIR)]}"
        line = f"{label:14}"
        for k in range(NCTX):
            mean, count = cells[p, k]
            text = "-" if count == 0 else f"{mean:.2f}{'*' if best[k] == p else ' '} ({count})"
            line += f"{text:>15}"
        print(line)

    # This is the decision-relevant comparison: does the preferred operator change?
    print("\npreferred operator pair by context (descriptive; minimum n per cell applies):")
    for k in range(NCTX):
        chosen = best[k]
        if chosen is None:
            print(f"  ctx{k}: insufficient samples")
        else:
            label = f"{DESTROY[chosen // len(REPAIR)]}+{REPAIR[chosen % len(REPAIR)]}"
            print(f"  ctx{k}: {label}, mean reward={cells[chosen, k][0]:.3f}, "
                  f"n={cells[chosen, k][1]}")
    global_counts = np.bincount(data["pair"], minlength=len(DESTROY) * len(REPAIR))
    valid_global = [p for p, count in enumerate(global_counts) if count >= min_n]
    if valid_global:
        global_best = max(valid_global, key=lambda p: data["reward"][data["pair"] == p].mean())
        print(f"  global best: {DESTROY[global_best // len(REPAIR)]}+"
              f"{REPAIR[global_best % len(REPAIR)]} (same-run descriptive estimate)")
        winners = {p for p in best.values() if p is not None}
        print(f"  distinct context winners: {len(winners)}; "
              "different winners do not by themselves prove learnable gains")
    else:
        print("  global best: insufficient samples")

    print("\ncandidate improvements vs the previous incumbent (before acceptance):")
    vehicle_drop = (data["veh_cand"] >= 0) & (data["veh_cand"] < data["veh_cur"])
    same_vehicles = data["veh_cand"] == data["veh_cur"]
    distance_drop = same_vehicles & (data["dist_cand"] < data["dist_cur"] - 1e-7)
    improved = vehicle_drop | distance_drop
    unchanged_cost = same_vehicles & (np.abs(data["dist_cand"] - data["dist_cur"]) <= 1e-7)
    print(f"  vehicle reductions {vehicle_drop.sum()}/{n}; "
          f"same-fleet distance reductions {distance_drop.sum()}/{n}; "
          f"unchanged objective value {unchanged_cost.sum()}/{n}")
    print("  (ALNS ACCEPT does not necessarily mean a better candidate.)")
    print("\ntrue candidate improvement rate by operator pair and context (successes / trials):")
    print(f"{'':14}" + "".join(f"{'ctx' + str(k):>15}" for k in range(NCTX)))
    for p in range(len(DESTROY) * len(REPAIR)):
        label = f"{DESTROY[p // len(REPAIR)]}+{REPAIR[p % len(REPAIR)]}"
        line = f"{label:14}"
        for k in range(NCTX):
            mask = (data["pair"] == p) & (data["ctx"] == k)
            trials = int(mask.sum())
            successes = int((improved & mask).sum())
            line += f"{f'{successes}/{trials}' if trials else '-':>15}"
        print(line)

    print("\nroute_elimination calls that reduced the vehicle count (by context):")
    parts = []
    for k in range(NCTX):
        m = (data["destroy"] == 2) & (data["ctx"] == k) & (data["veh_cand"] >= 0)
        parts.append(f"ctx{k} {int((data['veh_cand'][m] < data['veh_cur'][m]).sum())}/{int(m.sum())}")
    print("  " + "   ".join(parts))

    frequent = np.bincount(data["ctx"], minlength=NCTX) >= min_n
    if frequent.sum() < 2:
        print(f"\ncontext effect: not testable, fewer than 2 contexts have >= {min_n} iterations "
              "(the contexts have collapsed; recalibrate the thresholds first)\n")
        return
    keep = frequent[data["ctx"]]
    stat, p_value = heterogeneity(data["ctx"][keep], data["strata"][keep], data["reward"][keep],
                                  permutations, rng)
    print(f"\nassociation of reward with context (NOT an operator-by-context advantage test) "
          f"(contexts with >= {min_n} iterations): statistic={stat:.2f}, "
          f"p={p_value:.4f} ({permutations} permutations)")
    print("(screening only: iterations are autocorrelated; compare preferred pairs "
          "on unseen runs before claiming improved operator selection)\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze operator-selection traces")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--selectors", nargs="+", default=["random"])
    parser.add_argument("--scores", nargs=4, type=float, default=list(SCORES))
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--min-n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    found = False
    for name in args.selectors:
        rows = load(args.folder, [name])
        if not rows:
            print(f"No trace rows for selector '{name}' in {args.folder}", file=sys.stderr)
            continue
        found = True
        report(name, to_arrays(rows, tuple(args.scores)), args.min_n, args.permutations, rng)
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
