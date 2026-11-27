# Packaging validation

Executed in the packaging environment (Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8):

- Original ZIP CRC checks: passed.
- Main experiment manifest: 9/9 hashes matched using supplied original dataset.
- Main independent route audit: 660/660 passed, 570 primary and 90 secondary records.
- Ablation independent route audit: 1,120/1,120 passed; 672,000 trace rows passed quota, sequence and repair-pair checks.
- Statistical recalculation: executed; key fleet endpoints and RE candidate counts matched supplied manuscript values. See `recomputed_results.txt`. Full manuscript table-by-table comparison remains pending.
- Original figure generator: executed successfully; built-in checks for Figures 2–4 passed.
- Main test suite: 72 passed (mocked ALNS tests included).
- Ablation test suite: 77 passed, 1 failed because ALNS 7.0.0 is unavailable in the packaging environment. Actual solver integration remains unverified here. Installation attempt failed. Repeat with the original dataset and ALNS 7.0.0 on the author machine.
- Independent audit self-tests: 2 passed.

No 20-second or 600-iteration full experiment reruns were performed. No files were uploaded to GitHub.

## Author-machine validation (2026-11-27)

Environment: macOS arm64, Python 3.10.11,
ALNS 7.0.0, NumPy 2.2.6, SciPy 1.15.3,
Matplotlib 3.10.9 and pytest 9.2.0.

- Main experiment: 72 tests passed.
- Controlled ablation: 78 tests and 2 subtests passed.
- Independent audit: 2 tests passed.
- Real ALNS integration smoke test: passed.
- Archived statistical results: successfully reproduced.
- Ablation audit: 1,120 feasible final solutions
  and 672,000 operator-selection records verified.

Total: 152 tests passed, with no failures.

The dependency versions of this validated environment
are recorded in requirements-lock.txt.

No full experiment reruns were performed.
