"""Reproducible Solomon VRPTW ALNS experiment runner."""
import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from diagnostics import write_trace
from vrptw import parse_solomon, solve


def load_text(source: Path, instance: str) -> str:
    if not source.exists():
        raise FileNotFoundError(
            f"Missing {source}. Download the Solomon-100 ZIP from SINTEF (README)."
        )
    if source.suffix.lower() != ".zip":
        return source.read_text(encoding="utf-8")
    with ZipFile(source) as zf:
        matches = [name for name in zf.namelist()
                   if not name.endswith("/") and Path(name).stem.lower() == instance.lower()]
        if len(matches) != 1:
            raise ValueError(f"Expected one {instance}.txt in {source}; found {len(matches)}")
        return zf.read(matches[0]).decode("utf-8-sig", errors="replace")


def main():
    parser = argparse.ArgumentParser(description="Baseline ALNS for Solomon VRPTW")
    parser.add_argument("--source", type=Path, default=Path("data/solomon-100.zip"))
    parser.add_argument("--instance", default="R101")
    parser.add_argument("--customers", type=int, default=25)
    parser.add_argument("--selector", choices=["roulette", "ucb", "random", "contextual", "contextual_shared", "validation", "protected_ucb", "always_protected_ucb", "controlled_ucb", "protected_random", "objective_reward_ucb", "objective_reward_protected_ucb", "reward_ablation", "time_tapered_ucb", "two_stage_25", "all"], default="all")
    parser.add_argument("--initializer", choices=["greedy", "solomon_i1", "best_of_two"], default="greedy")
    parser.add_argument("--iterations", type=int, default=300,
                        help="iteration limit, or acceptance decay horizon in time mode")
    parser.add_argument("--time-seconds", type=float, default=None,
                        help="stop after this many seconds (ALNS MaxRuntime, overrides iteration stop)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("results/baseline.csv"))
    parser.add_argument("--log-dir", type=Path, default=None,
                        help="write one per-iteration trace CSV per run (see analyze_trace.py)")
    parser.add_argument("--anytime", action="store_true",
                        help="record cheap fleet snapshots and route-elimination counters in time mode")
    parser.add_argument("--routes-out", type=Path, default=None,
                        help="export best routes per run as JSONL for independent audit")
    args = parser.parse_args()
    if args.runs < 1 or args.iterations < 1:
        parser.error("--runs and --iterations must be >= 1")
    if args.time_seconds is not None and (not isfinite(args.time_seconds) or args.time_seconds <= 0):
        parser.error("--time-seconds must be finite and > 0")
    if args.anytime and args.time_seconds is None:
        parser.error("--anytime requires --time-seconds")
    source_text = load_text(args.source, args.instance)
    problem = parse_solomon(source_text, args.instance, args.customers)
    source_sha256 = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    schemes = ["roulette", "ucb", "random", "contextual", "contextual_shared"] if args.selector == "all" else [args.selector]
    if args.selector == "validation":
        schemes = ["random", "ucb", "protected_ucb", "always_protected_ucb"]
    elif args.selector == "reward_ablation":
        schemes = ["ucb", "always_protected_ucb",
                   "objective_reward_ucb", "objective_reward_protected_ucb"]
    rows = []
    route_rows = []
    for run in range(args.runs):
        # Rotate the order within each seed to reduce order-related system-load bias.
        if args.selector in ("validation", "reward_ablation"):
            shift = run % len(schemes)
            order = schemes[shift:] + schemes[:shift]
        else:
            order = schemes
        for scheme in order:
            trace = [] if args.log_dir else None
            routes = [] if args.routes_out is not None else None
            anytime = {} if args.anytime else None
            run_kwargs = {"time_seconds": args.time_seconds} if args.time_seconds is not None else {}
            if args.anytime:
                run_kwargs["anytime"] = anytime
            if args.initializer != "greedy":
                run_kwargs["initializer"] = args.initializer
            row = solve(problem, scheme, args.seed + run, args.iterations,
                        trace=trace, routes_out=routes, **run_kwargs)
            if routes is not None:
                route_row = {"source_sha256": source_sha256,
                             "instance": row["instance"], "customers": row["customers"],
                             "selector": row["selector"], "seed": row["seed"],
                             "initializer": row.get("initializer", args.initializer),
                             "iterations": row["iterations"], "vehicles": row["vehicles"],
                             "distance": row["distance"], "routes": routes}
                if args.time_seconds is not None:
                    route_row["time_budget_seconds"] = row["time_budget_seconds"]
                    route_row["acceptance_horizon_iterations"] = row["acceptance_horizon_iterations"]
                route_rows.append(route_row)
            rows.append(row)
            if trace is not None:
                write_trace(
                    args.log_dir / f"trace_{row['instance']}_{row['customers']}_{args.initializer}_{scheme}_{row['seed']}.csv",
                    trace, instance=row["instance"], customers=row["customers"],
                    selector=scheme, seed=row["seed"])
            print(f"{row['instance']} {scheme:9} run={run+1} "
                  f"vehicles={row['vehicles']} distance={row['distance']:.2f} "
                  f"wall={row['wall_seconds']:.2f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {args.out}")
    if args.routes_out is not None:
        args.routes_out.parent.mkdir(parents=True, exist_ok=True)
        with args.routes_out.open("w", encoding="utf-8") as f:
            for record in route_rows:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Saved routes: {args.routes_out}")


if __name__ == "__main__":
    main()
