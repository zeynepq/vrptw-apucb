# AP-UCB for the VRPTW

Research artifact for an adaptive large neighbourhood search (ALNS) study of operator selection in the vehicle routing problem with time windows (VRPTW). The objective is lexicographic: minimize fleet size first, then total travel distance. AP-UCB reserves every third selection for route elimination under its implemented protection rule. The controlled follow-up compares adaptive and random non-RE selections under an identical protected RE schedule.

## Repository layout

| Directory | Contents |
|---|---|
| `main_experiment/` | Frozen main implementation, runner, protocol and tests |
| `controlled_ablation/` | Follow-up implementation, logged runner and tests |
| `analysis/` | Independent route audits, statistical analysis and original figure generator |
| `results/` | Unmodified original result ZIPs |
| `docs/` | Provenance, validation and recomputed results |

The two implementations are intentionally separate to preserve the frozen source files. Do not combine their Python import paths. Run each solver or test suite from its own directory.

## Setup

The main experiment used Python 3.10.11, ALNS 7.0.0 and macOS (Darwin 25.6.0, arm64). Python 3.10 is recommended. From the repository root:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the original `solomon-100.zip` used in the experiments (Solomon VRPTW, 100 customers). This ZIP is not redistributed in this draft because its redistribution permission has not been established. Place a copy at each of `main_experiment/data/solomon-100.zip` and `controlled_ablation/data/solomon-100.zip`. The expected SHA-256 of the exact source ZIP is:

```
8a0a72cbe6b7f8f9988ace4ebde0378ec34943acaaac47f2c408915e41887747
```

The archive must contain `In/c101.txt`, etc. Alternative ZIP repackagings may contain the same instances but will not satisfy the archive checksum. The tiny synthetic test instance is supplied. See `docs/REPRODUCIBILITY.md` for release prerequisites.

## Reproduce reported results from archived runs

From the repository root, after placing the original data ZIP:

```sh
python analysis/verify_solomon.py main_experiment/data/solomon-100.zip results/vrptw_final_22_best2_time20.zip
python analysis/verify_ablation.py main_experiment/data/solomon-100.zip results/followup_controlled_exploration_full.zip
python analysis/reproduce_results.py main_experiment/data/solomon-100.zip
python analysis/generate_manuscript_figures.py
```

The two route audits use independent parsing and distance/time-window calculations rather than the solver. The ablation audit also validates every operator selection. They validate final archived solutions and recorded traces, not the feasibility of every intermediate state. The figure generator produces the original architecture draft and Figures 2–4; the final manuscript architecture may differ. Figure output is written to `analysis/generated_figures/`.

## Rerun experiments

Main evaluation: 22 instances, 10 matched seeds (341126–341135), three selectors (`ucb`, `random`, `always_protected_ucb`), 20 seconds of ALNS improvement per run; 19 instances are primary. Construction is outside the time budget. The acceptance horizon is 1000 iterations, not an iteration cap.

```sh
(cd main_experiment && bash run_final_22_best2_time20.sh)
```

Follow-up: 56 instances, 10 matched seeds (441126–441135), two selectors (`controlled_ucb`, `protected_random`), 600 iterations. The pilot is a small integration run, not part of the reported full results.

```sh
(cd controlled_ablation && bash run_controlled_ablation_logged.sh pilot)
(cd controlled_ablation && bash run_controlled_ablation_logged.sh full)
```

The runners create outputs within their respective experiment directories, separate from the original archives in the root `results/` directory. Time-limited reruns can differ across hardware and software environments. Do not overwrite or mix archived original results and new results.

## Tests

```sh
(cd main_experiment && python -m pytest -q)
(cd controlled_ablation && python -m pytest -q)
python -m unittest discover -s analysis -p 'test_*.py'
```

The ablation integration smoke test requires the actual ALNS 7.0.0 dependency and the original Solomon archive. See the validation report for what was executed in the packaging environment.

## Citation and license

Pre-publication draft for author review. Add the accepted article citation, authors, release DOI (if applicable), and an author-approved software license before public release. No license is granted by this draft. The third-party Solomon dataset is not covered by a future software license.
